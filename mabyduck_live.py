"""A small client for Mabyduck live experiments.

You launch a live experiment, push slates as you produce them, and collect the answers with
`poll()`. When you call `push()`, the client reads the slate's files into memory and hands the
slate to a few background threads, which upload slates in no particular order. `push()` usually
returns at once. It first adds the size of this slate's files to the size of the upload backlog
from earlier slates. While the total is over about 200 MB, `push()` waits for earlier uploads to
finish. Meanwhile another thread reads the answer feed and holds the answers in memory until you
take them.

    import time
    from pathlib import Path

    import mabyduck_live as mabyduck

    mbd = mabyduck.Client()  # Reads MABYDUCK_API_KEY and MABYDUCK_PROJECT.
    with mbd.launch_live_experiment(
        'pairwise_audio',
        name='My live experiment',
        question='Which audio clip do you prefer?',
        rater_pool=POOL_ID,  # The id of a rater pool in your project.
        raters=8,
        shift_minutes=10,
        concurrent_raters=4,  # With 4 raters at a time, 8 shifts of 10 minutes take 20 minutes.
        config={'pairwiseAudio': {'showReference': True}},
    ) as experiment:
        slate = mabyduck.Slate(Path('model_a.wav'), Path('model_b.wav'),
                               reference=Path('reference.wav'), meta={'pair': 7})
        upload = experiment.push(slate)  # Returns at once, with a future for the upload.
        upload.result()  # Optional: waits for the upload, and raises if it failed.
        deadline = time.monotonic() + 3600  # Unrated slates stay pending, so stop after an hour.
        while experiment.pending and time.monotonic() < deadline:
            for answer in experiment.poll():
                print(answer['meta']['extra']['pair'], answer['ratings'])
            time.sleep(5)

To have the client recruit raters as slates pile up, pass `autoscale` with a cap on paid
places:

    experiment = mbd.launch_live_experiment(
        'pairwise_audio', name='My live experiment', question='Which audio clip do you prefer?',
        rater_pool=POOL_ID, shift_minutes=10, config={'pairwiseAudio': {'showReference': True}},
        autoscale=mabyduck.Autoscale(max_raters=200),
    )

For each stimulus or reference, pass an https:// or s3:// URL or a file path (a `str` or
`Path`). For a path, the client uploads the file to the API, which accepts images, audio and
video of up to 20 MB per file. `poll()` returns rated slates in the format of the API's slates
endpoints. In each rated slate, Mabyduck lists a rating for every stimulus and sets each
rating's `condition` to the stimulus's file name minus its extension. Your pushed meta comes
back under `meta['extra']`. Since Mabyduck labels the ratings by file name, give the stimuli on
a slate different names, for example `model_a.wav` for the output of model A.

Raters take the newest waiting slate first, so your latest slates get rated soonest. If you
push faster than the raters rate, older slates pile up behind the newer ones. When the last
shift ends, the rest of the queue goes unrated.

To end an experiment:

1. Stop pushing, and keep calling `poll()` to collect the remaining answers.
2. Call `close()`, or leave the `with` block, to stop the background threads.

After this, Mabyduck goes on recruiting raters for the untaken places, which you have already
paid for. To prevent that, abort the experiment in the app at `experiment.url`. Mabyduck then
stops recruiting and refunds the untaken places. If you abort before calling `close()`, the
client stops autoscaling at its next check, within a minute. The raters on shift keep rating
queued slates until their shifts end. While they rate, `poll()` returns their answers. The
client stops reading the feed about 1.5 shift lengths after it finds the abort. `poll()` then
returns the remaining answers and raises `Error` on the next call. After `close()`, you can read
any later answers with `Client.live_experiment(experiment.id, since=experiment.cursor)`.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import os
import random
import statistics
import threading
import time
import uuid
from collections import deque
from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

__version__ = '0.3.0'
__all__ = ['Autoscale', 'Client', 'Error', 'LiveExperiment', 'Slate']

logger = logging.getLogger(__name__)

# The client reads a string stimulus as a URL when its scheme is one of these. It treats any
# other string as a file path and uploads the file.
URL_SCHEMES = ('https', 'http', 's3')
# The client stores an id under this key in each pushed slate's meta, to match answers to slates.
META_KEY = '_mabyduck'
# The client retries these server errors, since the same request may succeed when sent again.
RETRY_STATUSES = {500, 502, 503, 504}
# The client waits out this many rate-limited responses in a row, then gives up on the request.
MAX_RATE_LIMITED = 30
# The client waits up to this many seconds for a new experiment to launch. A launch usually
# takes a few seconds.
LAUNCH_WAIT = 120.0
# The client runs this many upload threads, so at most this many slates upload at once.
PUSH_WORKERS = 4
# To keep memory bounded, push() waits while the base64-encoded files (4/3 of the files' size)
# of the upload backlog and the new slate come to more than this many bytes.
MAX_BACKLOG_BYTES = 256 * 2**20
# Minimum seconds between feed requests, so the feed thread makes at most 30 of the API's 100
# requests a minute.
FEED_INTERVAL = 2.0
# Seconds between the feed thread's checks of the experiment's status. When the feed thread finds
# the experiment in error, poll() raises. When it finds the experiment aborted, poll() raises
# once the experiment's raters finish their shifts.
STATUS_INTERVAL = 60.0
# When a rater spends a long time on slates, their shift can run over by up to half its length,
# so the client allows a shift to last up to this multiple of its length.
MAX_SHIFT_FACTOR = 1.5

# Autoscaling settings, described under `Autoscale`.
# Seconds between staffing checks. The client sends two requests per check, or four when it adds
# places.
SCALE_INTERVAL = 60.0
# At launch, the client opens this many places for an autoscaled experiment, so Mabyduck starts
# recruiting before the first check.
LAUNCH_PLACES = 2
# For an autoscaled experiment, the client lets at most this many raters work at once, within
# the API's limit.
MAX_CONCURRENT_RATERS = 100
# The client adds at most this many places per check, to limit the cost of a bad estimate.
MAX_ADD = 10
# The client counts each active rater as holding this many slates, since the rating page claims
# a rater's next slate while they work on the current one.
SLATES_PER_RATER = 2
# Mean seconds per slate in past Mabyduck sessions, by experiment type.
SECONDS_PER_SLATE = {
    'pairwise_image': 12.0, 'acr_image': 7.0, 'binary_image': 7.0,
    'pairwise_audio': 30.0, 'acr_audio': 16.0, 'binary_audio': 16.0, 'rank_audio': 46.0,
    'mushra': 79.0,
    'pairwise_video': 21.0, 'acr_video': 22.0, 'binary_video': 20.0, 'multi_acr_video': 30.0,
    'multi_acr_embed': 147.0,
}
# The client assumes this many seconds per slate for other experiment types.
DEFAULT_SECONDS_PER_SLATE = 20.0
# The client estimates rater-time per slate as the mean of the last GAP_SAMPLE measured times,
# with `Autoscale.seconds_per_slate` counted as PRIOR_WEIGHT extra measurements.
GAP_SAMPLE = 200
PRIOR_WEIGHT = 5
# The client counts a rater as holding slates for this many seconds after their latest answer,
# or for three slates' time if that is longer.
ACTIVE_SECONDS = 120.0
# An answer can arrive in the feed up to this many seconds after the rater gives it. The client
# counts the gap between a rater's consecutive answers as rating time only if slates were waiting
# throughout, from this many seconds before the earlier answer arrived until the later one did.
FEED_DELAY = 10.0
# The client replaces a rater ahead of time when their shift is due to end before a replacement
# can arrive. To estimate the arrival time, it takes the median of the last FILL_SAMPLE measured
# waits between adding a place and its rater starting, once it has MIN_FILLS of them. It clamps
# the estimate between LEAD_SECONDS and half a shift, so only raters in the second half of
# their shift can count as leaving.
LEAD_SECONDS = 120.0
FILL_SAMPLE = 20
MIN_FILLS = 3
# Mabyduck starts a shift's clock when it creates the session, before the rater reads the
# instructions and rates a first slate. The API reports that start time only after the shift
# finishes, so for a running shift the client assumes a start this many seconds before its
# first answer.
SHIFT_START_SECONDS = 60.0
# If raters are on shift and slates are waiting, but no answer arrives for this many seconds
# (or three slates' time, if longer), the client assumes something is broken and holds off
# adding raters. It also holds off while the answer feed goes this long without a response.
STALL_SECONDS = 180.0
# The client holds off adding places when slates have waited this many seconds and no answer has
# arrived yet. At that point Mabyduck may still be waiting for approval to recruit, or the pool
# may lack qualifying raters. If the client adds places during that wait, they open later, all
# at once.
NO_ANSWER_SECONDS = 600.0
# PUSH_RATE_WEIGHT is experimental and off by default. With a positive weight, the client adds a
# push-rate term to its target number of raters, so it recruits for a steady stream of pushes
# before a backlog builds up:
#     PUSH_RATE_WEIGHT x slates queued per second over the last PUSH_WINDOW s x seconds per slate
PUSH_RATE_WEIGHT = 0.0
PUSH_WINDOW = 300.0
# The client keeps at most this many untaken places, or sets no limit with None. Extra open
# places barely speed up recruiting. In a recruiting lull, they only fill late.
MAX_UNTAKEN: int | None = 10
# The client sets this when the main thread finishes, before Python waits for queued uploads. If
# the program ends without calling close(), the client stops adding places at that moment.
_EXITING = threading.Event()
threading._register_atexit(_EXITING.set)


class Error(Exception):
    """Raised when an API request fails, a launch does not go through or the answer feed stops.

    Attributes:
        status: The HTTP status of a failed request, or None for other failures, such as a
            dropped connection, a failed launch or an experiment without a live job.
    """

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class Slate:
    """A set of stimuli for raters to rate together, with an optional reference, config and
    metadata.

    Args:
        *stimuli: Each is a file path (a `str` or `Path`) or an https:// or s3:// URL. Raters
            get them in this order. For each path, the client uploads the file to the API,
            which accepts images, audio and video of up to 20 MB per file. Mabyduck labels each
            stimulus's ratings with its file name minus the extension, so give the stimuli on a
            slate different names. Raters get uploaded files under random names, but they can
            read a URL's path.
        reference: A path to a file or a URL, as for a stimulus. Raters get the reference while
            `showReference` is on in the experiment's config, as in
            `config={'pairwiseAudio': {'showReference': True}}`. Mabyduck turns it on by default
            for `'pairwise_image'`, `'pairwise_video'` and `'mushra'`. For `'pairwise_audio'`,
            `'rank_audio'` and the ACR types, it is off by default.
        config: Settings for this slate in place of the experiment's settings, such as
            `{'question': ..., 'description': ...}`. You can also pass the URL of a config file
            with these settings.
        meta: Plain JSON data, without NaN, dates or numpy numbers. You get it back with the
            answer, under `meta['extra']`. Raters' browsers receive it too, so put opaque ids
            here and keep model or condition names out.

    Raises:
        ValueError: Two stimuli have the same file name, minus the extension.
    """

    def __init__(self, *stimuli: str | os.PathLike, reference: str | os.PathLike | None = None,
                 config: dict | str | None = None, meta: dict | None = None):
        names = [_name(stimulus) for stimulus in stimuli]
        if len(set(names)) != len(names):
            raise ValueError('The stimuli on a slate need different file names, since each '
                             f'name, without its extension, labels its ratings: {names}')
        self.stimuli = stimuli
        self.reference = reference
        self.config = config
        self.meta = meta or {}


@dataclass(frozen=True)
class Autoscale:
    """Settings for recruiting raters as slates pile up, in place of a fixed number of `raters`
    at launch.

    Once a minute, the client sets a target number of raters, enough to rate every waiting slate
    within `drain_minutes`:

        target raters = waiting slates x seconds per slate / (drain_minutes x 60)

    If the experiment has fewer raters than that, the client adds places to make up the
    difference. It adds at most 10 per check, so it spreads the places for a sudden burst of
    slates over a few minutes. The client counts only waiting slates. So if your loop stops
    pushing whenever P slates are unanswered, the client recruits at most about
    P x seconds per slate / (drain_minutes x 60) raters. For image pairs at the defaults, that
    comes to a rater per 25 waiting slates. While 50 or fewer slates wait, the client keeps at
    most about 2 raters on shift and adds places to replace them as their shifts end. To get
    more raters, let the queue grow or lower `drain_minutes`.

    Mabyduck charges for places as the client adds them. Before each purchase, the client
    fetches the current price per place from the costs endpoint and adds places at that price. The
    client logs each purchase with its price, and each check with its arithmetic, at INFO
    level. Python hides INFO logs by default, so call `logging.basicConfig(level=logging.INFO)`
    to read them. Extra raters stay until their shift ends. Since a new rater takes a few
    minutes to arrive, use shifts of about 10 minutes, even though you pay for less idle time
    with shorter shifts. The client measures each new rater's wait from the purchase of a place
    to the start of their shift. When a rater's shift is due to end before a replacement can
    arrive, the client adds a place for the replacement ahead of time.

    The client measures seconds per slate as the time between a rater's consecutive answers. It
    keeps a measurement only if slates were waiting for the rater throughout, so the
    measurements include the rater's time loading media and pausing but leave out any wait for
    work. At each check, the client averages the last 200 measurements together with
    `seconds_per_slate`, giving `seconds_per_slate` the weight of 5 measurements. As
    measurements accumulate, the client shifts its estimate from `seconds_per_slate` toward
    their mean. With 5 measurements, the two count equally.

    The client counts untaken places among the experiment's raters, so while Mabyduck recruits
    slowly, the client pays only once for each place. It also keeps at most 10 untaken places,
    since more barely speed up recruiting. Mabyduck keeps each added place on the experiment. If
    you stop pushing while Mabyduck recruits slowly, it still fills those places later, so you
    pay for raters' shifts on an empty queue. When you are done, abort the experiment in the app
    at `LiveExperiment.url` to get a refund for every untaken place.

    The client stops adding raters for good after any of these:

    - A purchase fails because the project is out of credits or over its spending limit.
    - The experiment needs more raters but already has `max_raters` places.
    - The feed thread stops on an error, which `poll()` raises.
    - The experiment is aborted or in error.
    - The API refuses to add places with HTTP 400, as it does after an abort or once the
      experiment hits a limit.
    - You call `LiveExperiment.close()`, or the program's main thread finishes.

    After a purchase fails in any other way, the client logs a warning and tries again at the
    next check.

    If you reattach with `Client.live_experiment`, autoscaling stays off.

    In these cases, where more raters are unlikely to help, the client holds off adding places
    and resumes on its own afterwards:

    - The answer feed has gone 3 minutes without a response.
    - The app reports the experiment as paused. A paused experiment with every place used shows
      as complete instead, so the client takes it for a running experiment and may add places
      once. Mabyduck opens those places when you resume the experiment.
    - Slates have waited 10 minutes without a first answer, for example while Mabyduck waits
      for approval to recruit.
    - Raters are on shift and slates are waiting, but no answer has arrived for 3 minutes (or
      three slates' time, if longer).

    The client logs a warning when a hold starts or its reason changes.

    Attributes:
        max_raters: The cap on the experiment's places in total, counting the places from
            launch. Each place is a paid shift, so you pay at most `max_raters` x the price of
            a place. The client sets the limit on concurrent raters itself, up to 100.
        drain_minutes: The target time, in minutes, for raters to work through the waiting
            slates. Defaults to 5. With a lower value, the client recruits more raters sooner
            and keeps the queue shorter. With a higher value, you pay for less idle time.
        seconds_per_slate: The starting estimate of rater-time per slate. As measurements
            accumulate, the client shifts its estimate away from this value, as described
            above. Optional. By default, `Client.launch_live_experiment` fills in the mean from
            past Mabyduck sessions of the experiment's type, such as 12 s for
            `'pairwise_image'` and 30 s for `'pairwise_audio'`, or 20 s for a type with no past
            sessions.
    """

    max_raters: int
    drain_minutes: float = 5.0
    seconds_per_slate: float | None = None

    def __post_init__(self):
        if self.max_raters < 1:
            raise ValueError('max_raters must be at least 1.')
        if self.drain_minutes <= 0 or (self.seconds_per_slate is not None
                                       and self.seconds_per_slate <= 0):
            raise ValueError('drain_minutes and seconds_per_slate must be positive.')


class Client:
    """A connection to a Mabyduck project.

    Args:
        api_key: The API key. Defaults to `MABYDUCK_API_KEY`.
        project: The project id. Defaults to `MABYDUCK_PROJECT`.
        base_url: The API's address. Defaults to `MABYDUCK_API_URL`, then the public API.

    Raises:
        ValueError: The API key or project is missing from both the arguments and the
            environment.
    """

    def __init__(self, api_key: str | None = None, project: str | None = None,
                 base_url: str | None = None):
        self.api_key = api_key or os.environ.get('MABYDUCK_API_KEY')
        if not self.api_key:
            raise ValueError('Pass api_key, or set MABYDUCK_API_KEY.')
        self.project = project or os.environ.get('MABYDUCK_PROJECT')
        if not self.project:
            raise ValueError('Pass project, or set MABYDUCK_PROJECT.')
        self.base_url = base_url or os.environ.get('MABYDUCK_API_URL', 'https://api.mabyduck.com')
        # Every thread shares this session, so requests reuse connections.
        self._http = requests.Session()
        self._http.headers['Authorization'] = f'Api-Key {self.api_key}'

    def launch_live_experiment(self, type: str, *, name: str, question: str, rater_pool: str,
                               shift_minutes: float, raters: int | None = None,
                               concurrent_raters: int | None = None, title: str | None = None,
                               introduction: str | None = None, language: str | None = None,
                               config: dict | None = None, hourly_rate_gbp: float | None = None,
                               exclude_jobs: Iterable[str] | None = None,
                               cooldown_days: int | None = None,
                               autoscale: Autoscale | None = None) -> LiveExperiment:
        """Creates and launches a live experiment, starting recruiting and billing.

        The client sends the experiment and its job to the API in a single request. Mabyduck
        creates both, then launches the job a moment later. The client then waits up to 2
        minutes for the launch to go through. A launch usually takes a few seconds.

        Args:
            type: The experiment type, such as `'pairwise_audio'`.
            name: The experiment's name in the app.
            question: Raters answer this question about every slate.
            rater_pool: Mabyduck recruits raters from the pool with this id.
                `request('GET', '/rater-pools/', params={'scope': 'available'})` lists this
                project's available pools with their ids.
            shift_minutes: The length in minutes of each rater's paid shift, at most 30.
            raters: Mabyduck recruits this many raters in total, one per place, across all
                shifts. With `autoscale`, leave it unset: the client then opens 2 places at
                launch and adds the rest as needed.
            concurrent_raters: The limit on simultaneous raters. Further raters start as
                earlier shifts end, so the experiment runs for about
                `raters / concurrent_raters * shift_minutes` minutes. Defaults to Mabyduck's
                maximum: usually 150, or as low as 10 while the project runs many jobs at once.
                Mabyduck enforces the limit only on Prolific pools, so on other pools every
                rater can start at once. With `autoscale`, leave it unset, since the client
                then sets the limit itself.
            title: Mabyduck shows this title to raters.
            introduction: Mabyduck shows these instructions to raters before they start.
            language: The language of the rating interface and the Prolific study description,
                as a code such as `'fr'` or `'de'`. Defaults to English. Mabyduck shows
                `question`, `title` and `introduction` as given, so write them in this language
                yourself.
            config: The experiment's interface settings, such as
                `{'pairwiseAudio': {'showReference': True}}`.
            hourly_rate_gbp: Raters' pay per hour, in GBP. Defaults to the platform's rate.
            exclude_jobs: Ids of earlier jobs in this project, such as an earlier experiment's
                `LiveExperiment.job_id`. Mabyduck keeps out their raters, for example to stop
                the raters of one round's clips from judging the next round. Mabyduck rejects
                the launch unless every id matches a job in this project. It applies
                exclusions only when it recruits from a Prolific pool, and only to the raters
                of listed jobs on Prolific. It also leaves this experiment's own raters out of
                the exclusions. With a filter set on the Prolific pool, Mabyduck rejects the
                launch if you pass exclusions.
            cooldown_days: A look-back window in days, up to 3650. Mabyduck finds every job in
                this project with raters in that window and keeps out all of their raters. Use
                it in place of a job list to keep out every recent rater. Mabyduck applies it
                together with `exclude_jobs` and keeps out a rater if either option excludes
                them. Pass 0 or None to turn the cooldown off. The pool limits of
                `exclude_jobs` apply here too.
            autoscale: Settings for adding raters as slates pile up, described under
                `Autoscale`.

        Returns:
            The launched experiment.

        Raises:
            ValueError: `raters` is missing without `autoscale`, `autoscale` is combined with
                `concurrent_raters`, or `raters` is more than `autoscale.max_raters`.
            Error: The API rejected the experiment, for example over an unknown job id in
                `exclude_jobs` or an exclusion on a Prolific pool with a filter set. The client
                also raises this when the experiment does not launch within 2 minutes, for
                example because the project is out of credits or over its spending limit. If
                the job is still pending at that point, or the client fails to read its status,
                Mabyduck may still launch the job later and bill it. If the create request
                fails without a clear answer, through a dropped connection, a timeout or a
                server error, Mabyduck may have created the experiment anyway, in which case it
                goes on to launch and bill the experiment. In each of these cases, the error
                message warns about the later launch. Check the app before launching again.
        """
        experiment = {'type': type, 'name': name, 'question': question, 'title': title,
                      'introduction': introduction, 'language': language, 'config': config}
        strategy = {'type': 'live', 'shift_minutes': shift_minutes}
        if autoscale is not None:
            if concurrent_raters is not None:
                raise ValueError('Autoscaling decides how many raters work at once; leave '
                                 'concurrent_raters unset.')
            if raters is None:
                raters = min(LAUNCH_PLACES, autoscale.max_raters)
            if raters > autoscale.max_raters:
                raise ValueError('raters is more than autoscale.max_raters.')
            if autoscale.seconds_per_slate is None:
                seconds = SECONDS_PER_SLATE.get(type, DEFAULT_SECONDS_PER_SLATE)
                autoscale = replace(autoscale, seconds_per_slate=seconds)
            # Prolific fixes its limit on concurrent raters at launch, so the client sets the limit
            # to max_raters, capped at MAX_CONCURRENT_RATERS. Mabyduck lowers its default limit
            # for busy projects but keeps an explicit limit as sent.
            concurrent_raters = min(autoscale.max_raters, MAX_CONCURRENT_RATERS)
        elif raters is None:
            raise ValueError('Set raters, or use autoscale.')
        if concurrent_raters is not None:
            strategy['concurrent_raters'] = concurrent_raters
        job = {'rater_pool_id': rater_pool, 'num_sessions': raters, 'launch': True,
               'strategy': strategy, 'hourly_rate_gbp': hourly_rate_gbp,
               'exclude_jobs': list(exclude_jobs) if exclude_jobs is not None else None,
               'cooldown_days': cooldown_days}
        # The API refuses an explicit null for several of these fields, so the client drops unset
        # fields.
        body = {'experiment': {k: v for k, v in experiment.items() if v is not None},
                'job': {k: v for k, v in job.items() if v is not None}}
        # The client retries this only on a rate limit, since the rate limiter turns the request
        # away before the API gets it. After a lost response, Mabyduck may already have created
        # the experiment. For a resent request, it launches and bills a second experiment.
        try:
            data = self.request('POST', '/workflows/create/', body=body, retries=0)
            experiment_id, job_id = data['experiment']['id'], data['job']['id']
        except Error as e:
            if e.status is not None and e.status not in RETRY_STATUSES:
                raise  # The API answered with a refusal.
            raise Error(f'{e}. The experiment {name!r} may have been created anyway; if so, it '
                        'launches and is billed within a few minutes. Look for it by name in the '
                        'app before launching again, and abort it there or reattach to it with '
                        'live_experiment().', e.status) from e
        self._wait_for_launch(experiment_id, job_id)
        return LiveExperiment(self, experiment_id, job_id, autoscale=autoscale,
                              shift_minutes=shift_minutes)

    def live_experiment(self, experiment_id: str, *, since: str | None = None) -> LiveExperiment:
        """Reattaches to an earlier live experiment, for example after a restart.

        The client reattaches without autoscaling, so the experiment has only its paid places.
        Once the raters in those places finish their shifts, slates from later pushes stay
        unrated. To keep autoscaling after a restart, launch a new experiment for new slates and
        keep reading answers from the old one.

        Args:
            experiment_id: The experiment's id.
            since: An earlier value of `LiveExperiment.cursor`. The client skips answers up to
                it.

        Returns:
            The experiment, reading answers from `since` onwards.

        Raises:
            Error: The experiment has no live job, or the request failed.
        """
        experiment = self.request('GET', f'/experiments/{experiment_id}/')
        jobs = [job for job in experiment['jobs']
                if job['config'].get('strategy', {}).get('type') == 'live']
        if not jobs:
            raise Error(f'Experiment {experiment_id} has no live job.')
        return LiveExperiment(self, experiment_id, jobs[0]['id'], since=since,
                              shift_minutes=jobs[0]['config']['strategy']['shift_minutes'])

    def request(self, method: str, path: str, *, body: dict | None = None,
                params: dict | None = None, timeout: float = 60,
                retries: int | None = None) -> Any:
        """Calls the API under this project and retries each failure when a resend is safe.

        A rate limiter turns away rate-limited requests (HTTP 429) before the API gets them, so
        the client retries those for every method, up to 30 times in a row. Before each retry,
        the client waits for the delay in the response's `Retry-After` header, or for a short
        backoff when the header is missing. The client retries these other failures `retries`
        times, after a jittered backoff of up to about 12 s:

        - dropped connections and timeouts
        - server errors (HTTP 500, 502, 503 and 504)
        - successful responses with a body other than JSON

        By default, the client retries a GET up to 6 times and sends other methods once, since a
        POST can fail after the API has already acted on it, for example by adding places. The
        API then repeats the action for a resent POST.

        Args:
            method: The HTTP method.
            path: The path under `/projects/<project>`.
            body: A JSON body.
            params: Query parameters.
            timeout: Seconds to wait for a response.
            retries: The number of retries for a failure other than a rate limit. Defaults to 6
                for GET and 0 for other methods.

        Returns:
            The decoded JSON response (an object or a list), or None for an empty body.

        Raises:
            Error: The request failed, or kept failing after its retries.
        """
        if retries is None:
            retries = 6 if method.upper() == 'GET' else 0
        url = f'{self.base_url}/projects/{self.project}{path}'
        failures = 0  # Failures so far, excluding rate limits.
        limited = 0  # Rate-limited responses in a row.
        while True:
            try:
                r = self._http.request(method, url, json=body, params=params, timeout=timeout)
            except requests.RequestException as e:
                failure = Error(f'{method} {path}: {e}')
                failure.__cause__ = e
            else:
                if r.ok:
                    try:
                        return r.json() if r.content else None
                    except ValueError:
                        # A proxy's error or maintenance page can come back with a 2xx status.
                        failure = Error(f'{method} {path}: HTTP {r.status_code}, but the '
                                        f'response is not JSON: {r.text[:200]}')
                elif r.status_code == 429 and limited < MAX_RATE_LIMITED:
                    wait = _retry_after(r)
                    time.sleep(_backoff(limited) if wait is None else wait + random.random())
                    limited += 1
                    continue
                else:
                    failure = Error(f'{method} {path}: HTTP {r.status_code}: {r.text[:2000]}',
                                    r.status_code)
                    if r.status_code not in RETRY_STATUSES:
                        raise failure
            if failures >= retries:
                raise failure
            limited = 0
            time.sleep(_backoff(failures))
            failures += 1

    def _wait_for_launch(self, experiment_id: str, job_id: str) -> None:
        """Waits while a new experiment's job is pending, then raises if the job did not launch.

        The API launches the job a moment after creating it, once its empty dataset is ready. If
        the project is out of credits or over its spending limit, the API leaves the job as a
        draft.
        """
        path = f'/experiments/{experiment_id}/jobs/{job_id}/'
        deadline = time.monotonic() + LAUNCH_WAIT
        while True:
            try:
                status = self.request('GET', path)['status']
            except Error as e:
                raise Error(f'Experiment {experiment_id} was created, but checking whether it '
                            f'launched failed: {e}. If it is still pending, it may launch later, '
                            'and is then billed. Check it in the app before launching another, '
                            'and abort it there (free before it launches) or reattach to it with '
                            'live_experiment().', e.status) from e
            if status != 'pending':
                break
            if time.monotonic() > deadline:
                raise Error(f'Experiment {experiment_id} has not launched after '
                            f'{LAUNCH_WAIT:.0f} s, but it may still launch, and is then billed. '
                            'Check it in the app before launching another, and abort it there '
                            '(free before it launches) or reattach to it with live_experiment().')
            time.sleep(1)
        if status == 'draft':
            raise Error(f'Experiment {experiment_id} did not launch: the project may be out of '
                        'credits or over its spending limit. It is a draft in the app.')
        if status in ('error', 'aborted'):
            raise Error(f'Experiment {experiment_id} did not launch (its status is {status}). '
                        'See it in the app.')


class LiveExperiment:
    """A launched live experiment, for pushing slates and polling for answers.

    The client runs these background threads:

    - A feed thread starts with this object and reads answers into memory until `poll()` takes
      them.
    - With autoscaling, a scaling thread also starts with this object and adds raters as slates
      pile up.
    - Up to 4 upload threads start as you push slates and send the slates to the API.

    To stop them, call `close()` or leave the `with` block. Your threads can share an instance.

    Attributes:
        id: The experiment's id.
        job_id: The id of its live job.
        url: The experiment's page in the app, for watching and aborting it.
        cursor: The resume point, covering every answer up to the latest one from `poll()`.
            Pass it to `Client.live_experiment(since=...)` to continue after a restart.
    """

    def __init__(self, client: Client, experiment_id: str, job_id: str, *,
                 since: str | None = None, autoscale: Autoscale | None = None,
                 shift_minutes: float | None = None):
        """Starts the thread for reading answers and, with `autoscale`, the thread for adding
        raters. The upload threads start later, as you push slates.

        `Client.launch_live_experiment` and `Client.live_experiment` create this object for
        you, so you rarely need to call this yourself.

        Args:
            client: The client for API requests.
            experiment_id: The experiment's id.
            job_id: The id of its live job.
            since: An earlier value of `cursor`. The client skips answers up to it.
            autoscale: The `Autoscale` settings for adding raters as slates pile up. Fill in
                their `seconds_per_slate` before passing them.
            shift_minutes: The length in minutes of each rater's shift. The client uses this
                value until the first autoscaling check, then reads the length from the
                experiment at every check.

        Raises:
            ValueError: `autoscale.seconds_per_slate` is unset.
        """
        if autoscale is not None and autoscale.seconds_per_slate is None:
            raise ValueError('Set autoscale.seconds_per_slate; launch_live_experiment fills it '
                             'in from the experiment type.')
        self.client = client
        self.id = experiment_id
        self.job_id = job_id
        app_url = client.base_url.replace('//api.', '//app.', 1)
        self.url = f'{app_url}/projects/{client.project}/experiments/{experiment_id}/'
        self.cursor = since
        self._path = f'/experiments/{experiment_id}/jobs/{job_id}'
        self._lock = threading.Lock()
        self._uploaded = threading.Condition(self._lock)  # Notified as each upload ends.
        self._closed = threading.Event()
        # Keys of pushed slates. The client removes a key when its upload fails, the caller
        # cancels its future or poll() returns its answer.
        self._pending: set[str] = set()
        self._delivered: set[str] = set()  # Slates with an answer from the feed.
        self._unpolled: set[str] = set()  # Answered slates, until poll() returns their answers.
        self._backlog = 0  # Size of the upload backlog, in bytes of encoded files.
        self._answers: list[dict] = []
        self._fetched = since
        self._error: Error | None = None
        self._buying = threading.Lock()  # Held during a purchase, so close() can wait for it.
        self._local = threading.local()  # Marks the upload threads, which run done-callbacks.
        self._uploads = ThreadPoolExecutor(PUSH_WORKERS, thread_name_prefix='mabyduck-push',
                                           initializer=setattr,
                                           initargs=(self._local, 'uploader', True))

        # Autoscaling state.
        self._clock = time.time
        self._autoscale = autoscale
        self._shift_seconds = (shift_minutes or 0) * 60
        self._queued: set[str] = set()  # Pushed slates in the server's queue, still unanswered.
        self._launched = self._clock()
        self._queue_times: deque[float] = deque()  # Arrival times of recent slates in the queue.
        self._shifts: dict[str, _Shift] = {}
        self._place_times: list[float] = []  # Addition time of each place, oldest first.
        self._last_add: float | None = self._clock()  # The time of the latest request for places.
        self._gaps: deque[float] = deque(maxlen=GAP_SAMPLE)
        self._short = True  # True while raters may hold every queued slate.
        self._last_short = self._clock()  # The latest time with a queue that short.
        self._last_answer: float | None = None
        self._feed_ok = self._clock()  # The time of the answer feed's latest response.
        self._staffing: dict = {}
        self._stopped: str | None = None
        self._held: str | None = None  # The latest check's reason for holding off, or None.

        self._reader = threading.Thread(target=self._read, daemon=True, name='mabyduck-feed')
        self._reader.start()
        self._scaler: threading.Thread | None = None
        if autoscale is not None:
            self._scaler = threading.Thread(target=self._scale_forever, daemon=True,
                                            name='mabyduck-autoscale')
            self._scaler.start()

    @property
    def pending(self) -> int:
        """The number of pending slates. The client starts counting a slate when `push()` queues
        it in this process and stops once its upload fails, the caller cancels its future or
        `poll()` returns its answer."""
        with self._lock:
            return len(self._pending)

    @property
    def staffing(self) -> dict:
        """The results of the latest autoscaling check, as a dict.

        The dict stays empty until the first check, about a minute after launch. It holds:

        - `time`: seconds since the epoch.
        - `waiting`: queued slates without a rater holding them.
        - `seconds_per_slate`: the current estimate of rater-time per slate.
        - `needed`: the target number of raters, at most 100.
        - `have`: raters on shift or recruited, minus those about to leave.
        - `places`: the experiment's places so far.
        - `added`: the number of places from this check's purchase. It is 0 when the purchase
          fails or its response is lost. If a purchase with a lost response went through, a
          later check's `places` includes its places.
        - `lead_seconds`: the lead time for replacing a rater before their shift ends.
        - `held`: this check's reason for holding off adding places, or None.
        - `stopped`: the reason for stopping autoscaling for good, or None.
        - `push_rate`: slates queued per second lately.
        - `untaken`: places still without a rater.

        If autoscaling stops before a full check, the client updates only `time` and `stopped`.
        """
        with self._lock:
            return dict(self._staffing)

    def push(self, slates: Slate | Iterable[Slate]) -> Future | list[Future]:
        """Queues slates for rating, without waiting for them to upload.

        The client reads each slate's files, meta and config right away, so once this returns
        you may change them or delete the files. A background thread then sends each slate to
        the API in a request of its own. With up to 4 uploads running at once, slates arrive at
        the API in no particular order. Since the API accepts about 100 requests a minute and
        the feed thread uses up to 30 of them, the extra slates wait their turn to upload when
        you push more than about 60 a minute.

        To keep memory bounded, `push()` adds the size of this slate's base64-encoded files to
        the size of the upload backlog. While the total is over 256 MiB (about 200 MB of files),
        `push()` waits for earlier uploads to finish. It returns at once, however large the
        slate, when the backlog is empty. A call from a done-callback in an upload thread also
        returns at once.

        Args:
            slates: A slate, or several (a list, for example), queued in order.

        Returns:
            For a single slate, a future, completed with None once the slate is in the queue.
            For several, a list of such futures in the same order. You may ignore them. If the
            client fails to queue a slate, for example because the API rejected one of its
            files, it logs the failure and stores the `Error` in the slate's future, for
            `result()` to raise. If the client gave up on a slate after its retries, the slate
            may still have arrived in the queue, in which case its answer still comes in. To
            withdraw a slate, cancel its future before its upload starts.

        Raises:
            TypeError: A slate's meta or config holds a non-JSON value, such as a numpy integer
                or a date.
            ValueError: A slate's meta or config holds NaN or infinity.
            OSError: The client failed to read a file, for example because of a mistyped path.
            RuntimeError: The experiment is closed.
            When `push()` raises partway through a list, it has already queued the earlier
            slates for upload.
        """
        if isinstance(slates, Slate):
            return self._push(slates)
        return [self._push(slate) for slate in slates]

    def _push(self, slate: Slate) -> Future:
        """Queues a single slate, as described under `push`."""
        if self._closed.is_set():
            raise RuntimeError('The experiment is closed.')
        # The client copies meta and config through JSON here, so that:
        # - json.dumps raises any encoding error in the caller's thread
        # - the pushed slate keeps the values from the moment of the push, even if the caller
        #   edits them later
        copied = json.loads(json.dumps({'meta': slate.meta, 'config': slate.config},
                                       allow_nan=False))
        key = uuid.uuid4().hex
        item = {'stimuli': [_upload(s) for s in slate.stimuli],
                'meta': {**copied['meta'], META_KEY: key}}
        if slate.reference is not None:
            item['reference'] = _upload(slate.reference)
        if copied['config'] is not None:
            item['config'] = copied['config']
        files = [*item['stimuli'], item.get('reference')]
        size = sum(len(file['data']) for file in files if isinstance(file, dict))
        # Upload threads run done-callbacks. A push from a done-callback skips the wait below, so
        # its upload thread stays free for the remaining uploads.
        uploader = getattr(self._local, 'uploader', False)
        with self._uploaded:
            # With an empty backlog, the client queues any slate at once, however large.
            self._uploaded.wait_for(lambda: uploader or self._closed.is_set() or not self._backlog
                                    or self._backlog + size <= MAX_BACKLOG_BYTES)
            if self._closed.is_set():
                raise RuntimeError('The experiment is closed.')
            future = self._uploads.submit(self._send, key, item, size)
            # The client registers the slate before the upload thread can check for it, since
            # the answer can arrive before the upload request returns.
            self._pending.add(key)
            self._backlog += size

        def withdraw(future: Future) -> None:
            # When the caller cancels the future before its upload starts, the pool drops the
            # call to `_send`, so this callback removes the slate from the counts instead.
            if future.cancelled():
                with self._uploaded:
                    self._pending.discard(key)
                    self._backlog -= size
                    self._uploaded.notify_all()

        # The client adds the callback after releasing the lock, since add_done_callback runs
        # the callback at once on a finished future.
        future.add_done_callback(withdraw)
        return future

    def poll(self) -> list[dict]:
        """Returns any new answers since the last call, without waiting.

        Each answer is a rated slate in the format of the API's slates endpoints. The answers
        come in rating order, one per rated slate. Rarely, the client queues a slate twice by
        retrying its upload. This object then returns the slate's answer once. After you
        reattach with `Client.live_experiment`, the new object can also return the second
        copy's answer. To recognize repeats, put an id of your own in each slate's meta.

        Raises:
            Error: The answer feed stopped for good, for example because someone revoked the
                API key or the experiment went into error. After an abort with a place still
                untaken, the client keeps reading for 1.5 shift lengths from when it finds the
                abort, to leave time for shifts to run over by up to half their length. Then it
                stops the feed. `poll()` returns any earlier answers first, then raises on the
                next call.
        """
        with self._lock:
            answers, self._answers = self._answers, []
            self._pending -= self._unpolled
            self._unpolled.clear()
            self.cursor = self._fetched
            if not answers and self._error is not None:
                raise Error(str(self._error), self._error.status) from self._error
        return answers

    def close(self) -> None:
        """Stops adding raters, waits for pushed slates to finish uploading, and stops reading
        answers.

        If you interrupt it, with Ctrl-C for example, the client cancels the queued uploads and
        lets the running ones finish.

        Afterwards, `poll()` keeps returning the answers from before the close. To read later
        answers, pass `cursor` to `Client.live_experiment`. You still pay for the places from
        earlier purchases. Raters on shift keep rating until their shifts end. To get a refund
        for untaken places, abort the experiment in the app at `url`.
        """
        with self._uploaded:
            self._closed.set()
            self._uploaded.notify_all()  # Wakes any blocked push() call, which then raises.
        try:
            # Waits for a purchase in progress. _add_places checks _closed under this lock and
            # returns 0 once it is set.
            with self._buying:
                pass
            # In a done-callback, close() runs on an upload thread. There it shuts the pool down
            # without waiting, since shutdown(wait=True) waits for every upload thread, the
            # calling one included.
            self._uploads.shutdown(wait=not getattr(self._local, 'uploader', False))
        except BaseException:  # On Ctrl-C, for example, the client cancels the queued uploads.
            self._uploads.shutdown(wait=False, cancel_futures=True)
            raise
        # The feed thread exits once its current request returns.

    def __enter__(self) -> LiveExperiment:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def _send(self, key: str, item: dict, size: int) -> None:
        """Uploads a slate, in an upload thread."""
        try:
            # The client retries this, since `_ingest` skips the second answer when the slate
            # ends up in the queue twice. Although the API answers within seconds, a slow upload
            # to its storage can take a minute, so the client waits up to 90 s for a response
            # before it resends the slate.
            self.client.request('POST', self._path + '/queue/', body={'slates': [item]},
                                timeout=90, retries=6)
        except Exception as e:
            logger.exception('A slate failed to upload: %s', item['meta'])
            with self._lock:
                if key not in self._delivered:
                    self._pending.discard(key)
            # The original error's traceback holds the slate's files. Since a future keeps its
            # error for as long as the caller keeps the future, the client raises a fresh error
            # below.
            failure = Error(str(e), getattr(e, 'status', None))
        else:
            failure = None
            with self._lock:
                self._queue_times.append(self._clock())
                if key in self._pending and key not in self._delivered:
                    self._queued.add(key)
                    self._update_short(self._clock())
        finally:
            with self._uploaded:
                self._backlog -= size
                self._uploaded.notify_all()
        if failure is not None:
            item.clear()  # The future's traceback can refer to the slate, so this frees its files.
            raise failure

    def _read(self) -> None:
        """Reads the answer feed until the experiment is closed or the feed stops for good."""
        checked = time.monotonic()  # The time of the latest status check.
        drain_until = None  # After an abort, the latest possible end of the last shift.
        while not self._closed.is_set():
            started = time.monotonic()
            try:
                if drain_until is None and started - checked >= STATUS_INTERVAL:
                    checked = started
                    job = self.client.request('GET', self._path + '/')
                    if job['status'] == 'error':
                        self._end_feed(Error("The experiment's status is error."))
                        return
                    if job['status'] == 'aborted':
                        # Raters on shift keep rating queued slates until their shifts end.
                        shift = job['config']['strategy']['shift_minutes'] * 60
                        drain_until = started + shift * MAX_SHIFT_FACTOR
                # The server holds this request for up to 20 s when nothing is new.
                data = self.client.request('GET', self._path + '/live-slates/',
                                           params={'since': self._fetched}, timeout=90)
                with self._lock:
                    now = self._clock()
                    self._ingest(data['results'], now)
                    self._fetched = data['cursor'] or self._fetched
                    self._feed_ok = now
                # The client checks this after the read, so its last read starts after the last
                # shift ended.
                if drain_until is not None and started >= drain_until:
                    self._end_feed(Error("The experiment was aborted, and its raters' shifts "
                                         'have ended.'))
                    return
            except Exception as e:
                if not _transient(e):
                    self._end_feed(e)
                    return
                # `request` has already retried with backoff, so this warning is rare.
                logger.warning('Answer feed request failed; retrying: %s', e)
            self._closed.wait(max(0.0, FEED_INTERVAL - (time.monotonic() - started)))

    def _end_feed(self, error: Exception) -> None:
        """Stops the answer feed for good. `poll()` raises the error after returning the earlier
        answers."""
        if isinstance(error, Error):
            logger.error('The answer feed stopped: %s', error)
        else:
            logger.error('The answer feed stopped', exc_info=error)
            wrapped = Error(f'The answer feed stopped: {error!r}')
            wrapped.__cause__ = error
            error = wrapped
        with self._lock:
            self._error = error

    def _ingest(self, answers: list[dict], now: float) -> None:
        """Takes in answers from the feed. Call with the lock held."""
        for answer in answers:
            if self._autoscale is not None:
                # The client measures the rater's time before taking the slate out of the queue,
                # since the queue held the slate throughout that time.
                self._measure(answer, now)
            self._last_answer = now
            extra = answer['meta'].get('extra', {})
            key = extra.pop(META_KEY, None)
            if key is not None:
                if key in self._delivered:
                    # The first upload went through before the client retried it, so the slate
                    # is in the queue twice.
                    logger.info('Skipped a second answer to one slate: %s', extra)
                    continue
                self._delivered.add(key)
                self._unpolled.add(key)
            self._queued.discard(key)
            self._answers.append(answer)
        self._update_short(now)

    def _measure(self, answer: dict, now: float) -> None:
        """Records the rater-time for an answer. Call with the lock held.

        The rater-time runs from the rater's previous answer to this one. The client keeps it
        only if slates were waiting throughout, so that the rater spent all of it on rating. The
        client pools every rater's times, so their mean equals total rating time / slates rated.
        """
        session = answer.get('session_id')
        try:
            rated = _timestamp(answer.get('date_updated'))
        except (TypeError, ValueError):
            return  # The client skips an answer with an unreadable time.
        if session is None or rated is None:
            return
        shift = self._shifts.get(session)
        if shift is None:
            self._shifts[session] = _Shift(first_seen=now, last_seen=now, last_rated=rated)
            return
        gap = rated - shift.last_rated
        last_short = now if self._short else self._last_short
        # Both answers in a gap come from the same shift, so the client drops any gap longer than
        # a shift plus ACTIVE_SECONDS. A gap from a rater's break then adds at most that long to
        # the measured times.
        longest = self._shift_seconds + ACTIVE_SECONDS
        if 0 < gap <= longest and last_short < shift.last_seen - FEED_DELAY:
            self._gaps.append(gap)
        shift.last_seen = now
        shift.last_rated = max(shift.last_rated, rated)

    def _seconds_per_slate(self) -> float:
        """Returns rater-time per slate. It averages the measured times together with the
        starting value from `Autoscale.seconds_per_slate`, giving the starting value the weight
        of PRIOR_WEIGHT measurements. Without autoscaling, it returns the plain mean of the
        measured times, or 0 without any. Call with the lock held."""
        if self._autoscale is None:
            return sum(self._gaps) / len(self._gaps) if self._gaps else 0.0
        prior = self._autoscale.seconds_per_slate
        return (PRIOR_WEIGHT * prior + sum(self._gaps)) / (PRIOR_WEIGHT + len(self._gaps))

    def _active(self, now: float) -> int:
        """Counts the raters with a recent answer, who may hold slates. Call with the lock held."""
        window = max(ACTIVE_SECONDS, 3 * self._seconds_per_slate())
        return sum(now - shift.last_seen <= window for shift in self._shifts.values())

    def _update_short(self, now: float) -> None:
        """Notes if raters might have run out of work. Call with the lock held.

        When the queue holds at most SLATES_PER_RATER slates for each active rater, the raters
        may have taken every queued slate, so a rater may be waiting for one. The client calls
        this whenever a slate enters the queue or an answer arrives, since the queue changes
        only then. Between calls, `_short` can lag behind, because the count of active raters
        falls as raters' latest answers age past the active window.
        """
        short = len(self._queued) <= SLATES_PER_RATER * self._active(now)
        if short or self._short:
            self._last_short = now
        self._short = short

    def _note_places(self, places: int, now: float) -> None:
        """Records an addition time for each new place. Call with the lock held.

        The client dates new places to this process's latest request for places, or to the
        launch at the first check. When places appear without a request since the last check,
        for example after a top-up in the app, the client dates them to the current time.
        """
        added = self._last_add if self._last_add is not None else now
        self._place_times += [added] * (places - len(self._place_times))
        self._last_add = None

    def _lead_seconds(self) -> float:
        """Returns the lead time for replacing a rater before their shift ends. Call with the
        lock held.

        The client sorts the shifts by start time and pairs them in order with the places,
        oldest first. If a rater takes a place and never answers, the client pairs each later
        shift with the place before its own, so it measures longer waits and sets a longer
        lead. The client caps the lead at half a shift.
        """
        starts = sorted(shift.first_seen - SHIFT_START_SECONDS for shift in self._shifts.values())
        waits = [start - added for start, added in zip(starts, self._place_times)]
        waits = waits[-FILL_SAMPLE:]
        lead = statistics.median(waits) if len(waits) >= MIN_FILLS else LEAD_SECONDS
        return min(max(lead, LEAD_SECONDS), self._shift_seconds / 2)

    def _hold(self, status: str, now: float, waiting: int, on_shift: int,
              seconds: float) -> str | None:
        """Returns this check's reason for holding off adding places, or None. Call with the
        lock held."""
        if now - self._feed_ok > STALL_SECONDS:
            return f'the answer feed has not responded for {STALL_SECONDS / 60:.0f} minutes'
        if status == 'paused':
            return 'the experiment is paused'
        if self._last_answer is None and waiting and now - self._last_short > NO_ANSWER_SECONDS:
            return (f'slates have waited {NO_ANSWER_SECONDS / 60:.0f} minutes and no answer has '
                    'arrived; the experiment may be waiting for approval, or no rater qualifies')
        # The client counts quiet time from the last answer, or from the start of the wait if
        # that came later, since raters answer only slates in the queue.
        quiet = now - max(self._last_answer or 0.0, self._last_short)
        stall_after = max(STALL_SECONDS, 3 * seconds)
        if on_shift and waiting and quiet > stall_after:
            return ('raters are on shift and slates are waiting, but no answer has arrived for '
                    f'{stall_after / 60:.0f} minutes')
        return None

    def _scale_forever(self) -> None:
        while (self._stopped is None and not self._closed.wait(SCALE_INTERVAL)
               and not _EXITING.is_set()):
            try:
                self._scale()
            except Exception:
                logger.exception('Autoscaling check failed; trying again in a minute')

    def _scale(self) -> None:
        """Adds places when the experiment has fewer raters, on shift or recruited, than the
        target for the waiting slates."""
        settings = self._autoscale
        if self._stopped is not None:
            return
        with self._lock:
            feed_error = self._error
        if feed_error is not None:
            # Once the feed stops, the client receives no answers and keeps counting every
            # queued slate as waiting. Its target number of raters then grows at every check, so
            # the client stops autoscaling here.
            self._stop(f'the answer feed stopped on an error ({feed_error})', self._clock())
            return
        job = self.client.request('GET', self._path + '/')
        if job['status'] in ('aborted', 'error'):
            self._stop(f"the experiment's status is {job['status']}", self._clock())
            return
        sessions = self.client.request('GET', f'/experiments/{self.id}/sessions/')
        if isinstance(sessions, dict):  # In case the endpoint starts paginating.
            sessions = sessions['results']
        # The endpoint lists only finished shifts, from every job in the experiment.
        finished = {s['id'] for s in sessions if s['job_id'] == self.job_id}
        places = job['num_sessions']

        with self._lock:
            now = self._clock()
            self._shift_seconds = job['config']['strategy']['shift_minutes'] * 60
            self._note_places(places, now)
            lead = self._lead_seconds()
            seconds = self._seconds_per_slate()
            active = self._active(now)
            # Raters rate only slates in the server's queue. Each active rater may hold up to
            # SLATES_PER_RATER of them.
            waiting = max(0, len(self._queued) - SLATES_PER_RATER * active)
            # Time left on each unfinished shift. The client counts a rater as leaving only while
            # their shift has time left. Once a shift runs past its end, the rater finishes
            # shortly or Mabyduck offers the place again.
            left = [shift.end(self._shift_seconds) - now
                    for session, shift in self._shifts.items() if session not in finished]
            leaving = sum(0 < t <= lead for t in left)
            on_shift = sum(t > 0 for t in left)
            # Untaken places: unfinished places without a shift in the feed yet.
            untaken = max(0, places - len(finished) - len(left))
            held = self._hold(job['status'], now, waiting, on_shift, seconds)
            while self._queue_times and self._queue_times[0] < now - PUSH_WINDOW:
                self._queue_times.popleft()
            push_rate = len(self._queue_times) / max(1.0, min(PUSH_WINDOW, now - self._launched))

        needed = math.ceil(PUSH_RATE_WEIGHT * push_rate * seconds
                           + waiting * seconds / (settings.drain_minutes * 60))
        needed = min(needed, MAX_CONCURRENT_RATERS)
        # Each unfinished place stands for a rater on shift or a future rater.
        have = max(0, places - len(finished) - leaving)
        if needed > have and places >= settings.max_raters:
            self._stop(f'the experiment has max_raters ({settings.max_raters}) places', now)
        if self._stopped is not None or held:
            add = 0
        else:
            add = max(0, min(needed - have, MAX_ADD, settings.max_raters - places))
            if MAX_UNTAKEN is not None:
                add = min(add, max(0, MAX_UNTAKEN - untaken))
        if held and held != self._held:
            logger.warning('Autoscaling paused: %s.', held)
        self._held = held

        logger.info('Autoscaling: %d slates waiting × %.1f s each over %g min needs %d raters; '
                    'have %d (%d places, %d finished, %d leaving within %.1f min); adding %d.',
                    waiting, seconds, settings.drain_minutes, needed, have, places,
                    len(finished), leaving, lead / 60, add)
        buy = add and not self._closed.is_set() and not _EXITING.is_set()
        added = self._add_places(add, now) if buy else 0

        with self._lock:
            self._staffing = {'time': now, 'waiting': waiting, 'seconds_per_slate': seconds,
                              'needed': needed, 'have': have, 'places': places, 'added': added,
                              'lead_seconds': lead, 'held': held, 'stopped': self._stopped,
                              'push_rate': push_rate, 'untaken': untaken}

    def _stop(self, reason: str, now: float) -> None:
        """Stops adding raters for good, recording the reason in `staffing` and the log. Later
        calls keep the first reason."""
        with self._lock:
            if self._stopped is not None:
                return
            self._stopped = reason
            self._staffing = {**self._staffing, 'time': now, 'stopped': reason}
        logger.warning('Autoscaling stopped: %s.', reason)

    def _add_places(self, count: int, now: float) -> int:
        """Fetches a fresh price token from the costs endpoint, then adds places for more raters
        at that price.

        Args:
            count: The number of places to add.
            now: The time of this check.

        Returns:
            The number of new places: `count` after a successful purchase, or 0 after a failed
            or unsent one.
        """
        try:
            costs = self.client.request('GET', self._path + '/costs/')
            with self._buying:
                # close() ran, or the program started ending, while the client fetched the price.
                if self._closed.is_set() or _EXITING.is_set():
                    return 0
                with self._lock:
                    self._last_add = self._clock()
                # The client retries this only on a rate limit, since the rate limiter turns the
                # request away before the API gets it. For a resent request after a lost
                # response, the API can add the places a second time, at a second charge.
                self.client.request('POST', self._path + '/add-sessions/', retries=0,
                                    body={'num_sessions': count, 'token': costs['token']})
        except Error as e:
            if e.status == 402:
                self._stop('the project is out of credits or over its spending limit, buying '
                           f'{count} places ({e})', now)
            elif e.status == 400:
                # The API refuses for good after an abort, or once the experiment hits a limit.
                self._stop(f'the API refused to add places ({e})', now)
            else:
                logger.warning('Autoscaling could not add %d places: %s', count, e)
            return 0
        logger.info('Autoscaling added %d places at %s %s each.', count,
                    costs.get('cost_per_additional_session'), costs.get('currency'))
        return count


@dataclass
class _Shift:
    """The client's record of a rater's shift, built from the answer feed. Times are seconds
    since the epoch."""

    first_seen: float  # Arrival time of the shift's first answer in this process.
    last_seen: float  # Arrival time of the shift's latest answer.
    last_rated: float  # Server time of the latest answer.

    def end(self, shift_seconds: float) -> float:
        """Returns the assumed end of the shift, counting from `SHIFT_START_SECONDS` before its
        first answer."""
        return self.first_seen - SHIFT_START_SECONDS + shift_seconds


def _transient(error: Exception) -> bool:
    """Returns True if a failed request may succeed when sent again later."""
    return isinstance(error, Error) and (
        error.status is None or error.status == 429 or error.status in RETRY_STATUSES)


def _backoff(attempt: int) -> float:
    """Returns the seconds to wait before the next try: about 1, 2, 4, then 8, with jitter."""
    return min(2**attempt, 8) * random.uniform(0.5, 1.5)


def _retry_after(response: requests.Response) -> float | None:
    """Returns the wait in seconds from a response's `Retry-After` header, or None without one."""
    try:
        return max(0.0, float(response.headers['Retry-After']))
    except (KeyError, ValueError):
        return None


def _is_url(stimulus: str | os.PathLike) -> bool:
    """Returns True if a stimulus is a URL, and False for a path to a file."""
    return isinstance(stimulus, str) and urlparse(stimulus).scheme in URL_SCHEMES


def _name(stimulus: str | os.PathLike) -> str:
    """Returns the label for a stimulus's ratings: its file name minus the extension."""
    return Path(urlparse(stimulus).path if _is_url(stimulus) else stimulus).stem


def _upload(stimulus: str | os.PathLike) -> dict | str:
    """Returns a URL as it is, or a file's name and base64-encoded contents for upload."""
    if _is_url(stimulus):
        return stimulus
    path = Path(stimulus)
    return {'data': base64.b64encode(path.read_bytes()).decode(), 'filename': path.name}


def _timestamp(value: str | None) -> float | None:
    """Converts the API's ISO 8601 time to seconds since the epoch, or None for an empty one."""
    if not value:
        return None
    return datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp()
