"""A small client for Mabyduck live experiments.

Launch a live experiment, push slates as you produce them, and collect answers with `poll()`.
`push()` hands each slate to a few background threads, which upload slates in no particular
order, and returns at once unless earlier slates still waiting to upload would, with this one,
hold more than about 200 MB of files. Another thread reads the answer feed and keeps answers in
memory until you take them.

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
        concurrent_raters=4,  # 4 raters at a time, so 8 shifts of 10 minutes cover 20 minutes.
        config={'pairwiseAudio': {'showReference': True}},
    ) as experiment:
        slate = mabyduck.Slate(Path('model_a.wav'), Path('model_b.wav'),
                               reference=Path('reference.wav'), meta={'pair': 7})
        upload = experiment.push(slate)  # Returns at once, with a future for the upload.
        upload.result()  # Optional: waits for the upload, and raises if it failed.
        deadline = time.monotonic() + 3600  # Slates no rater takes stay pending.
        while experiment.pending and time.monotonic() < deadline:
            for answer in experiment.poll():
                print(answer['meta']['extra']['pair'], answer['ratings'])
            time.sleep(5)

Or let the experiment recruit raters as slates pile up, and set only how many places it may
buy:

    experiment = mbd.launch_live_experiment(
        'pairwise_audio', name='My live experiment', question='Which audio clip do you prefer?',
        rater_pool=POOL_ID, shift_minutes=10, config={'pairwiseAudio': {'showReference': True}},
        autoscale=mabyduck.Autoscale(max_raters=200),
    )

A stimulus or reference is a file path (a `str` or `Path`), which is uploaded for you, or an
https:// or s3:// URL. Uploaded files must be images, audio or video of at most 20 MB each.
`poll()` returns rated slates in the format of the API's slates endpoints: one rating per
stimulus, whose `condition` is the stimulus's file name without its extension, and the meta you
pushed under `meta['extra']`. Name each file after the system that made it (`model_a.wav`),
since the stimuli on a slate need different names.

Raters take the newest waiting slate first, so your latest slates are rated soonest. While you
push faster than raters rate, older slates wait, and any still waiting when the raters run out
are never rated.

To end an experiment, stop pushing, keep calling `poll()` for the answers still to come, and
then call `close()`, or leave the `with` block, to stop the background threads. Places no rater
has taken yet still fill, and their raters are paid. To stop that, abort the experiment in the
app at `experiment.url`: aborting stops recruiting, refunds places no rater has taken, and stops
autoscaling. Raters already on shift keep rating queued slates until their shifts end, and
`poll()` returns their answers until you call `close()`; after that,
`Client.live_experiment(experiment.id, since=experiment.cursor)` reads the rest.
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

# Schemes that make a string stimulus a URL; any other string is a path to a file to upload.
URL_SCHEMES = ('https', 'http', 's3')
# In each pushed slate's meta, the id that matches an answer to its slate.
META_KEY = '_mabyduck'
# Server errors that are retried, since the same request may succeed when sent again.
RETRY_STATUSES = {500, 502, 503, 504}
# How many rate-limited responses in a row a request waits out before it gives up.
MAX_RATE_LIMITED = 30
# Seconds a new experiment may take to launch; it usually takes a few.
LAUNCH_WAIT = 120.0
# How many slates upload at once.
PUSH_WORKERS = 4
# Bytes of base64-encoded files (4/3 of their size) that may wait to upload; past this, push()
# waits, so memory stays bounded.
MAX_BACKLOG_BYTES = 256 * 2**20
# Minimum seconds between feed requests, so reading answers uses at most 30 of the API's 100
# requests a minute.
FEED_INTERVAL = 2.0
# Seconds between the answer feed's checks of the experiment's status, so poll() raises once the
# experiment is in error, or once it is aborted and its raters' shifts have ended.
STATUS_INTERVAL = 60.0
# The longest a shift can run, as a multiple of its length: slow slates extend it by up to half.
MAX_SHIFT_FACTOR = 1.5

# Autoscaling; see `Autoscale`.
# Seconds between staffing checks. Each check makes two requests, four when it buys.
SCALE_INTERVAL = 60.0
# Places an autoscaled experiment opens at launch, so the first slates don't wait for the first
# check to start recruiting.
LAUNCH_PLACES = 2
# The most raters an autoscaled experiment lets work at once, within the API's limit.
MAX_CONCURRENT_RATERS = 100
# The most places one check adds, which bounds what a bad estimate can buy.
MAX_ADD = 10
# Slates each rater holds: the rating page claims the next one while they rate the current one.
SLATES_PER_RATER = 2
# Mean seconds per slate in past Mabyduck sessions, by experiment type.
SECONDS_PER_SLATE = {
    'pairwise_image': 12.0, 'acr_image': 7.0, 'binary_image': 7.0,
    'pairwise_audio': 30.0, 'acr_audio': 16.0, 'binary_audio': 16.0, 'rank_audio': 46.0,
    'mushra': 79.0,
    'pairwise_video': 21.0, 'acr_video': 22.0, 'binary_video': 20.0, 'multi_acr_video': 30.0,
    'multi_acr_embed': 147.0,
}
# Seconds per slate assumed for any other experiment type.
DEFAULT_SECONDS_PER_SLATE = 20.0
# Rater-time per slate is the mean of the last GAP_SAMPLE measured times together with
# `Autoscale.seconds_per_slate`, which counts as PRIOR_WEIGHT of them.
GAP_SAMPLE = 200
PRIOR_WEIGHT = 5
# A rater who answered this recently, or within three slates' time, is taken to hold slates.
ACTIVE_SECONDS = 120.0
# How late an answer can reach the feed, so a rater's time counts as rating only if slates
# were waiting from just before their previous answer.
FEED_DELAY = 10.0
# Raters whose shift ends within the time a new rater takes to arrive are replaced ahead of
# time. That time is the median of the last FILL_SAMPLE measured waits from a place being added
# to its rater starting, once MIN_FILLS are measured. It is kept between LEAD_SECONDS and half a
# shift, so that not every rater counts as leaving.
LEAD_SECONDS = 120.0
FILL_SAMPLE = 20
MIN_FILLS = 3
# A shift's clock starts when its session is created, before the rater reads the instructions
# and rates a first slate, and the API reports that time only once the shift has finished. So
# each shift still running is taken to have started this long before its first answer.
SHIFT_START_SECONDS = 60.0
# Raters on shift and slates waiting for them, but no answer for this long (or three slates'
# time, if longer): something is broken, so adding raters would not help. Buying also pauses
# while the answer feed has not responded for this long.
STALL_SECONDS = 180.0
# No answer yet, and slates waiting this long: recruiting may be waiting for approval, or no
# rater may qualify, so more places would only open later, all at once.
NO_ANSWER_SECONDS = 600.0
# Experimental, off by default: weight on a push-rate term added to the raters needed, the
# weight × slates queued per second over the last PUSH_WINDOW seconds × seconds per slate, so
# steady pushing is staffed without a backlog building up first.
PUSH_RATE_WEIGHT = 0.0
PUSH_WINDOW = 300.0
# The most places that may be bought but not yet taken by a rater, or None for no limit. More
# open places barely speed up recruiting, and in a recruiting lull they would only fill late.
MAX_UNTAKEN: int | None = 10
# Set when the main thread finishes, before Python waits for queued uploads, so that a program
# that ends without close() stops buying places then.
_EXITING = threading.Event()
threading._register_atexit(_EXITING.set)


class Error(Exception):
    """An API request failed.

    Attributes:
        status: The HTTP status, or None when no usable response arrived.
    """

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class Slate:
    """The stimuli for one rating, with an optional reference, config and metadata.

    Args:
        *stimuli: Each a path to a file (a `str` or `Path`), which is uploaded, or an https://
            or s3:// URL. Raters see them in this order. Files must be images, audio or video
            of at most 20 MB each. A stimulus's file name without its extension labels its
            ratings, so the stimuli on a slate need different names. Uploaded files reach
            raters under random names; a URL's path is visible to them.
        reference: A path to a file or a URL, as for a stimulus. Raters see it only if the
            experiment's config turns on `showReference`, as in
            `config={'pairwiseAudio': {'showReference': True}}`; `'pairwise_audio'` and the ACR
            types leave it off by default.
        config: Settings that override the experiment's for this slate, such as
            `{'question': ..., 'description': ...}`, or the URL of a config file holding them.
        meta: Plain JSON data (no NaN, dates or numpy numbers) that comes back with the answer,
            under `meta['extra']`. Raters' browsers receive it too, so use opaque ids here,
            never model or condition names.

    Raises:
        ValueError: Two stimuli have the same name.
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
    """Lets a live experiment recruit raters as slates pile up, instead of a fixed number of
    `raters` set at launch.

    Once a minute, the experiment works out how many raters it needs to rate every slate now
    waiting within `drain_minutes`:

        raters needed = waiting slates × seconds per slate ÷ (drain_minutes × 60)

    and if it has fewer, it adds places for the difference, up to 10 a check, so a sudden burst
    is staffed over a few minutes. Only waiting slates count, so a loop that stops pushing once
    P slates are unanswered gets at most about P × seconds per slate ÷ (drain_minutes × 60)
    raters. For image pairs, at the defaults, that is one rater per 25 waiting slates, so while
    50 or fewer slates wait it keeps at most about 2 raters on shift, and buys places to replace
    them as their shifts end. Let the queue grow, or lower `drain_minutes`, to get more.

    Places are charged as they are added, at the same price per place as at launch. Each
    purchase is logged with its price, and each check with its arithmetic, at INFO level, which
    Python hides by default; call `logging.basicConfig(level=logging.INFO)` to see them. Raters
    are never sent away: extra raters leave when their shift ends. Shorter shifts waste less that
    way, but each new rater takes a few minutes to arrive, so use shifts of about 10 minutes.
    Raters whose shift ends sooner than a new rater takes to arrive are replaced ahead of time,
    using the arrival times measured so far.

    Seconds per slate is measured from the answers: the time between a rater's consecutive
    answers, counted only while slates were waiting for them. It covers everything a rater
    spends per slate, such as loading media and pauses, but not time spent waiting for work.
    Each check averages the last 200 measured times together with `seconds_per_slate`, counted
    as 5 measurements, so measured times take over gradually: once 5 are measured, they weigh as
    much as `seconds_per_slate`.

    The count of raters the experiment has includes places it added that no rater has taken
    yet, so slow recruiting never makes it buy the same places twice, and it keeps at most 10
    places that no rater has taken, since more barely speed up recruiting. Places can't be removed
    while the experiment runs, so if you stop pushing while recruiting is slow, those places
    still fill later, and each of their raters is paid for a shift with nothing to rate. When
    you are done, abort the experiment in the app at `LiveExperiment.url`: aborting refunds
    every place no rater has taken.

    Autoscaling stops adding raters for good, and `Client.live_experiment` doesn't resume it,
    once:
    - the project is out of credits or over its spending limit;
    - the experiment needs more raters but already has `max_raters` places;
    - the answer feed has stopped on an error, which `poll()` raises;
    - the experiment is aborted or in error, or the API refuses to add places;
    - you call `LiveExperiment.close()`, or the program's main thread finishes.

    It holds off buying, and resumes on its own, while more raters wouldn't help:
    - the answer feed has not responded for 3 minutes;
    - the app reports the experiment as paused (once every place is used, a paused experiment
      shows as complete, so one purchase can still go through; its places open on resume);
    - no answer has arrived yet and slates have waited 10 minutes, for example while
      recruiting waits for approval;
    - raters are on shift and slates are waiting, but no answer has arrived for 3 minutes (or
      three slates' time, if longer).
    Each hold is logged as a warning.

    Attributes:
        max_raters: The most places the experiment may have in total, counting those opened at
            launch. Every place is a paid shift, so autoscaling spends at most `max_raters`
            times the price of one place. How many raters work at once is up to autoscaling,
            up to 100.
        drain_minutes: How soon raters should get through the slates waiting. Lower recruits
            more raters sooner and keeps the queue shorter; higher pays for less idle time.
        seconds_per_slate: The rater-time per slate to start from; measured times take over
            from it gradually, as described above. Optional: it defaults to the mean in past
            Mabyduck sessions of the experiment's type, such as 12 s for `'pairwise_image'` and
            30 s for `'pairwise_audio'`, or 20 s for a type without one.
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
    """A connection to one Mabyduck project.

    Args:
        api_key: The API key. Defaults to `MABYDUCK_API_KEY`.
        project: The project id. Defaults to `MABYDUCK_PROJECT`.
        base_url: The API's address. Defaults to `MABYDUCK_API_URL`, then the public API.

    Raises:
        ValueError: The API key or project is neither passed nor set in the environment.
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
        # One session for every thread, so requests reuse connections.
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
        """Creates a live experiment and launches it, which starts recruiting and billing.

        Waits until the launch has gone through, which usually takes a few seconds.

        Args:
            type: The experiment type, such as `'pairwise_audio'`.
            name: The experiment's name in the app.
            question: The question raters answer for every slate.
            rater_pool: The id of the rater pool to recruit from.
                `request('GET', '/rater-pools/', params={'scope': 'available'})` lists the
                pools this project can use, with their ids.
            shift_minutes: How long each rater's paid shift lasts, at most 30.
            raters: How many rater places to recruit in total, across all shifts. Leave it
                unset with `autoscale`, which opens 2 at launch and adds the rest.
            concurrent_raters: How many raters work at the same time. The others start as
                shifts end, so the experiment runs for about
                `raters / concurrent_raters * shift_minutes` minutes. Defaults to as many as
                Mabyduck allows, usually 150, or as few as 10 while the project runs many jobs
                at once. Only Prolific pools limit raters this way: other pools ignore this and
                let every rater start at once. Leave it unset with `autoscale`, which decides
                how many raters work at once.
            title: The title raters see.
            introduction: Instructions shown before raters start.
            language: The language of the rating interface and the Prolific study description,
                as a code such as `'fr'` or `'de'`. Defaults to English. Write `question`,
                `title` and `introduction` in this language yourself; they are shown as given.
            config: The experiment's interface settings, such as
                `{'pairwiseAudio': {'showReference': True}}`.
            hourly_rate_gbp: What raters are paid per hour. Defaults to the platform's rate.
            exclude_jobs: Keeps out raters who worked on these earlier jobs, for example so that
                raters who judged one round's clips don't judge the next. Each is the id of a
                job in this project, such as an earlier experiment's `LiveExperiment.job_id`.
                An id that doesn't name a job in this project makes the launch fail. Only
                Prolific pools exclude raters: other pools ignore this, and a Prolific pool with
                a filter set makes the launch fail. A job that never ran on Prolific excludes
                nobody, and an experiment never excludes its own raters.
            cooldown_days: Keeps out raters of every job in this project that had raters in the
                last this-many days, up to 3650. Use it instead of listing jobs when any recent
                rater should stay out. Combines with `exclude_jobs`: a rater excluded by either
                is kept out. 0 or None excludes nobody. Same pool limits as `exclude_jobs`.
            autoscale: Adds raters as slates pile up; see `Autoscale`.

        Returns:
            The launched experiment.

        Raises:
            ValueError: `raters` is missing without `autoscale`, `autoscale` is combined with
                `concurrent_raters`, or `raters` is more than `autoscale.max_raters`.
            Error: The API rejected the experiment, for example over an unknown job id in
                `exclude_jobs` or an exclusion on a Prolific pool with a filter set; or the
                experiment did not launch, for example because the project is out of credits
                or over its spending limit. If the request to create it fails without a clear
                answer from the API, such as a dropped connection, a timeout or a server error,
                the experiment may still have been created, and then it launches and is billed;
                the message says so. Check the app before launching again.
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
            # Prolific's limit on raters at once is fixed at launch, so it is set as high as the
            # budget could use. Setting it also keeps throttling of busy projects from lowering it.
            concurrent_raters = min(autoscale.max_raters, MAX_CONCURRENT_RATERS)
        elif raters is None:
            raise ValueError('Set raters, or use autoscale.')
        if concurrent_raters is not None:
            strategy['concurrent_raters'] = concurrent_raters
        job = {'rater_pool_id': rater_pool, 'num_sessions': raters, 'launch': True,
               'strategy': strategy, 'hourly_rate_gbp': hourly_rate_gbp,
               'exclude_jobs': list(exclude_jobs) if exclude_jobs is not None else None,
               'cooldown_days': cooldown_days}
        # The API refuses an explicit null for several of these fields, so unset ones are left out.
        body = {'experiment': {k: v for k, v in experiment.items() if v is not None},
                'job': {k: v for k, v in job.items() if v is not None}}
        # Retried only on a rate limit, which the API never sees: a retry after a lost response
        # could launch, and pay for, a second experiment.
        try:
            data = self.request('POST', '/workflows/create/', body=body, retries=0)
            experiment_id, job_id = data['experiment']['id'], data['job']['id']
        except Error as e:
            if e.status is not None and e.status not in RETRY_STATUSES:
                raise  # The API answered, and refused.
            raise Error(f'{e}. The experiment {name!r} may have been created anyway; if so, it '
                        'launches and is billed within a few minutes. Look for it by name in the '
                        'app before launching again, and abort it there or reattach to it with '
                        'live_experiment().', e.status) from e
        self._wait_for_launch(experiment_id, job_id)
        return LiveExperiment(self, experiment_id, job_id, autoscale=autoscale,
                              shift_minutes=shift_minutes)

    def live_experiment(self, experiment_id: str, *, since: str | None = None) -> LiveExperiment:
        """Reattaches to a live experiment launched earlier, for example after a restart.

        Autoscaling doesn't resume: no places are added beyond those already bought, so slates
        pushed after those shifts end wait unrated. To keep autoscaling after a restart, launch a
        new experiment for new slates and keep reading answers from this one.

        Args:
            experiment_id: The experiment's id.
            since: A cursor saved from `LiveExperiment.cursor`. Answers up to it are skipped.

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
        """Calls the API under this project, retrying failures that are safe to retry.

        Rate-limited requests (HTTP 429) are turned away before the API sees them, so they are
        retried for every method, up to 30 times in a row, each after as long as the response's
        `Retry-After` header asks, or a short backoff without one. Dropped connections, timeouts,
        server errors (HTTP 500, 502, 503 and 504) and successful responses that aren't JSON are
        retried `retries` times, after a jittered backoff of up to about 12 s. GETs retry 6 times
        by default and other methods not at all, since a POST that failed after the API acted on
        it, adding places say, would act again if sent again.

        Args:
            method: The HTTP method.
            path: The path under `/projects/<project>`.
            body: A JSON body.
            params: Query parameters.
            timeout: Seconds to wait for a response.
            retries: How many times to retry a failure other than a rate limit. Defaults to 6
                for GET and 0 for other methods.

        Returns:
            The decoded JSON response (an object or a list), or None for an empty body.

        Raises:
            Error: The request failed, or kept failing after its retries.
        """
        if retries is None:
            retries = 6 if method.upper() == 'GET' else 0
        url = f'{self.base_url}/projects/{self.project}{path}'
        failures = 0  # Failures so far, not counting rate limits.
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
        """Waits while a new experiment's job is pending, and raises if it did not launch.

        The API launches the job a moment after creating it, once its empty dataset is ready,
        and leaves it a draft if the project lacks the credits or the spending limit.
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
    """A launched live experiment: push slates to it and poll for answers.

    Creating one starts a thread that reads the answer feed, a few threads that upload pushed
    slates, and, with autoscaling, a thread that adds raters. `close()`, or leaving a `with`
    block, stops them. One instance can be shared across threads.

    Attributes:
        id: The experiment's id.
        job_id: The id of its live job.
        url: The experiment's page in the app, where it can be watched and aborted.
        cursor: The resume point: everything up to the last answer `poll()` returned. Pass it
            to `Client.live_experiment(since=...)` to continue after a restart.
    """

    def __init__(self, client: Client, experiment_id: str, job_id: str, *,
                 since: str | None = None, autoscale: Autoscale | None = None,
                 shift_minutes: float | None = None):
        """Starts reading answers and uploading slates, and adding raters with `autoscale`.

        `Client.launch_live_experiment` and `Client.live_experiment` create experiments; you
        shouldn't need to call this yourself.

        Args:
            client: The client to make requests with.
            experiment_id: The experiment's id.
            job_id: The id of its live job.
            since: A cursor saved from `cursor`. Answers up to it are skipped.
            autoscale: Adds raters as slates pile up; see `Autoscale`. Its `seconds_per_slate`
                must be set.
            shift_minutes: How long each rater's shift lasts. Autoscaling reads it from the
                experiment at every check, and uses this until the first.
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
        # Pushed slates with no failed upload and no answer returned by poll().
        self._pending: set[str] = set()
        self._delivered: set[str] = set()  # Slates whose answer has been taken in.
        self._unpolled: set[str] = set()  # Slates whose answer poll() has not returned yet.
        self._backlog = 0  # Bytes of encoded files pushed but not yet uploaded.
        self._answers: list[dict] = []
        self._fetched = since
        self._error: Error | None = None
        self._buying = threading.Lock()  # Held while places are bought, so close() can wait.
        self._local = threading.local()  # Marks the upload threads, which run done-callbacks.
        self._uploads = ThreadPoolExecutor(PUSH_WORKERS, thread_name_prefix='mabyduck-push',
                                           initializer=setattr,
                                           initargs=(self._local, 'uploader', True))

        # Autoscaling state.
        self._clock = time.time
        self._autoscale = autoscale
        self._shift_seconds = (shift_minutes or 0) * 60
        self._queued: set[str] = set()  # Pushed slates that reached the queue, unanswered.
        self._launched = self._clock()
        self._queue_times: deque[float] = deque()  # When recent slates reached the queue.
        self._shifts: dict[str, _Shift] = {}
        self._place_times: list[float] = []  # When each place was added, in order.
        self._last_add: float | None = self._clock()  # When places were last asked for.
        self._gaps: deque[float] = deque(maxlen=GAP_SAMPLE)
        self._short = True  # Whether every queued slate may be held by a rater.
        self._last_short = self._clock()  # When the queue was last that short.
        self._last_answer: float | None = None
        self._feed_ok = self._clock()  # When the answer feed last responded.
        self._staffing: dict = {}
        self._stopped: str | None = None
        self._held: str | None = None  # Why the latest check held off buying.

        self._reader = threading.Thread(target=self._read, daemon=True, name='mabyduck-feed')
        self._reader.start()
        self._scaler: threading.Thread | None = None
        if autoscale is not None:
            self._scaler = threading.Thread(target=self._scale_forever, daemon=True,
                                            name='mabyduck-autoscale')
            self._scaler.start()

    @property
    def pending(self) -> int:
        """How many slates pushed from this process have neither a failed upload nor an answer
        returned by `poll()`."""
        with self._lock:
            return len(self._pending)

    @property
    def staffing(self) -> dict:
        """The latest autoscaling check, empty until the first one, about a minute after launch.

        Keys: `time` (seconds since the epoch), `waiting` (queued slates no rater holds),
        `seconds_per_slate`, `needed` (raters needed, at most 100), `have` (raters on shift
        or recruited, less those about to leave), `places` (places so far), `added` (places
        this check bought; 0 if the purchase failed, or if its response was lost, in which case
        a later check's `places` shows any it bought), `lead_seconds` (how long before a
        shift's end its rater is replaced), `held` (why this check held off buying, or None),
        `stopped` (why autoscaling stopped adding raters for good, or None), `push_rate`
        (slates queued per second lately) and `untaken` (places no rater has taken). If autoscaling
        stops before a full check, only `time` and `stopped` are updated.
        """
        with self._lock:
            return dict(self._staffing)

    def push(self, slates: Slate | Iterable[Slate]) -> Future | list[Future]:
        """Queues slates for rating without waiting for them to upload.

        Each slate's files, meta and config are read right away, so you may change them, or
        delete the files, once this returns. One of a few background threads then sends each
        slate in a request of its own, so slates upload in no particular order. Uploads run up
        to 4 at a time. The API takes about 100 requests a minute and reading answers uses up to
        30, so slates pushed faster than about 60 a minute wait their turn; none is dropped for
        that. This waits only while earlier slates are still waiting to upload and, with this
        one, hold more than 256 MiB of base64-encoded files (about 200 MB of files), so pushing
        faster than uploads finish can't exhaust memory. A slate pushed while no other is
        waiting to upload never waits, however large. A push from a done-callback that an upload
        thread runs never waits.

        Args:
            slates: A slate, or several (a list, say), queued in order.

        Returns:
            For one slate, a future that completes with None once the slate is queued; for
            several, a list of such futures in the same order. You may ignore them. If a slate
            could not be queued, for example over a file the API rejects, the failure is logged
            and its future holds the `Error`, which `result()` raises. A slate given up on after
            its retries may still have reached the queue, and then its answer still arrives.
            Cancelling a future before its upload starts withdraws its slate.

        Raises:
            TypeError: A slate's meta or config holds something JSON can't encode, such as a
                numpy integer or a date.
            ValueError: A slate's meta or config holds NaN or infinity.
            OSError: A file can't be read, for example because its path is mistyped.
            RuntimeError: The experiment is closed.
            When one slate of several raises, the slates before it are already queued.
        """
        if isinstance(slates, Slate):
            return self._push(slates)
        return [self._push(slate) for slate in slates]

    def _push(self, slate: Slate) -> Future:
        """Queues one slate; see `push`."""
        if self._closed.is_set():
            raise RuntimeError('The experiment is closed.')
        # Fails here, rather than in an upload thread, and copies meta and config so that
        # changing them after this returns doesn't change the slate.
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
        # A done-callback runs in an upload thread, and waiting there could stall every upload.
        uploader = getattr(self._local, 'uploader', False)
        with self._uploaded:
            # Lets any slate through when nothing is waiting, however large it is.
            self._uploaded.wait_for(lambda: uploader or self._closed.is_set() or not self._backlog
                                    or self._backlog + size <= MAX_BACKLOG_BYTES)
            if self._closed.is_set():
                raise RuntimeError('The experiment is closed.')
            future = self._uploads.submit(self._send, key, item, size)
            # Registered before the upload thread can look, since the answer can arrive before
            # the upload returns.
            self._pending.add(key)
            self._backlog += size

        def withdraw(future: Future) -> None:
            if future.cancelled():  # Cancelled before its upload started, so `_send` never runs.
                with self._uploaded:
                    self._pending.discard(key)
                    self._backlog -= size
                    self._uploaded.notify_all()

        # Outside the lock, since a callback on a future that is already done runs right here.
        future.add_done_callback(withdraw)
        return future

    def poll(self) -> list[dict]:
        """Returns every answer that has arrived since the last call, without waiting.

        Each answer is a rated slate in the format of the API's slates endpoints. Answers come in
        the order they were rated, one for each slate rated. Rarely, a retried upload queues a
        slate twice: this object returns its answer once, but after reattaching with
        `Client.live_experiment` the second copy's answer can come back, so put an id of your own
        in the slate's meta if a repeat would matter.

        Raises:
            Error: The answer feed stopped for good, for example because the API key was
                revoked, the experiment is in error, or it was aborted while a place was still
                untaken and its raters' shifts have since ended. Answers that arrived before it
                are returned first.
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

        Interrupting it, with Ctrl-C say, withdraws the slates whose upload has not started;
        uploads already under way still finish.

        `poll()` still returns answers that arrived before, and `cursor` lets
        `Client.live_experiment` read the rest. Places already added stay paid for, and raters
        on shift keep rating until their shifts end; abort the experiment in the app at `url`
        to refund places no rater has taken.
        """
        with self._uploaded:
            self._closed.set()
            self._uploaded.notify_all()  # Wakes pushes waiting for uploads, which then raise.
        try:
            with self._buying:  # Waits for a purchase already sent, so none follows close().
                pass
            # An upload thread, running a done-callback, can't wait for itself.
            self._uploads.shutdown(wait=not getattr(self._local, 'uploader', False))
        except BaseException:  # Ctrl-C, say: withdraws the slates whose upload has not started.
            self._uploads.shutdown(wait=False, cancel_futures=True)
            raise
        # The feed thread exits once its current request returns.

    def __enter__(self) -> LiveExperiment:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def _send(self, key: str, item: dict, size: int) -> None:
        """Uploads one slate. Runs in an upload thread."""
        try:
            # Retried: if a retry queues the slate twice, its second answer is skipped. The API
            # answers within seconds, but a slow upload to its storage can take a minute, and
            # giving up sooner would send the slate again needlessly.
            self.client.request('POST', self._path + '/queue/', body={'slates': [item]},
                                timeout=90, retries=6)
        except Exception as e:
            logger.exception('A slate failed to upload: %s', item['meta'])
            with self._lock:
                if key not in self._delivered:
                    self._pending.discard(key)
            # Raised afresh below, since the original's traceback would keep the slate's files in
            # memory for as long as the future is kept.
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
            item.clear()  # The future's traceback can reach the slate, so free its files.
            raise failure

    def _read(self) -> None:
        """Reads the answer feed until the experiment is closed or the feed stops for good."""
        checked = time.monotonic()  # When the experiment's status was last checked.
        drain_until = None  # After an abort, when the last shift can have ended.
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
                # Checked after the read, so the last read starts after the last shift ended.
                if drain_until is not None and started >= drain_until:
                    self._end_feed(Error("The experiment was aborted, and its raters' shifts "
                                         'have ended.'))
                    return
            except Exception as e:
                if not _transient(e):
                    self._end_feed(e)
                    return
                # `request` has already retried with backoff, so this logs rarely.
                logger.warning('Answer feed request failed; retrying: %s', e)
            self._closed.wait(max(0.0, FEED_INTERVAL - (time.monotonic() - started)))

    def _end_feed(self, error: Exception) -> None:
        """Stops the answer feed for good; `poll()` raises the error once earlier answers are
        taken."""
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
                # Measured before the answer leaves the queue, since its rater's time ran until
                # now.
                self._measure(answer, now)
            self._last_answer = now
            extra = answer['meta'].get('extra', {})
            key = extra.pop(META_KEY, None)
            if key is not None:
                if key in self._delivered:
                    # A retried upload that had already gone through queued the slate twice.
                    logger.info('Skipped a second answer to one slate: %s', extra)
                    continue
                self._delivered.add(key)
                self._unpolled.add(key)
            self._queued.discard(key)
            self._answers.append(answer)
        self._update_short(now)

    def _measure(self, answer: dict, now: float) -> None:
        """Records the rater-time an answer took. Call with the lock held.

        That time runs from the rater's previous answer to this one. It is kept only if slates
        were waiting throughout, so that none of it was spent waiting for work. All raters'
        times are pooled, so their mean is the total time raters spent ÷ the slates they rated.
        """
        session = answer.get('session_id')
        try:
            rated = _timestamp(answer.get('date_updated'))
        except (TypeError, ValueError):
            return  # An unreadable time: this answer measures nothing.
        if session is None or rated is None:
            return
        shift = self._shifts.get(session)
        if shift is None:
            self._shifts[session] = _Shift(first_seen=now, last_seen=now, last_rated=rated)
            return
        gap = rated - shift.last_rated
        last_short = now if self._short else self._last_short
        # Within a shift by definition, so one rater who steps away can't swamp the mean.
        longest = self._shift_seconds + ACTIVE_SECONDS
        if 0 < gap <= longest and last_short < shift.last_seen - FEED_DELAY:
            self._gaps.append(gap)
        shift.last_seen = now
        shift.last_rated = max(shift.last_rated, rated)

    def _seconds_per_slate(self) -> float:
        """Rater-time per slate: the measured times averaged with the starting value, which
        counts as PRIOR_WEIGHT of them. Call with the lock held."""
        if self._autoscale is None:
            return sum(self._gaps) / len(self._gaps) if self._gaps else 0.0
        prior = self._autoscale.seconds_per_slate
        return (PRIOR_WEIGHT * prior + sum(self._gaps)) / (PRIOR_WEIGHT + len(self._gaps))

    def _active(self, now: float) -> int:
        """Raters who answered recently, and so may hold slates. Call with the lock held."""
        window = max(ACTIVE_SECONDS, 3 * self._seconds_per_slate())
        return sum(now - shift.last_seen <= window for shift in self._shifts.values())

    def _update_short(self, now: float) -> None:
        """Notes whether raters might have run out of work. Call with the lock held.

        Until the queue holds more slates than raters could be holding, a rater may be waiting
        for one. The queue only changes when a slate arrives or an answer does, so its state
        holds from one call to the next.
        """
        short = len(self._queued) <= SLATES_PER_RATER * self._active(now)
        if short or self._short:
            self._last_short = now
        self._short = short

    def _note_places(self, places: int, now: float) -> None:
        """Records when places the job gained were added. Call with the lock held.

        New places are dated to this process's last request for places (the launch, at first),
        and any others, such as a top-up in the app, to now.
        """
        added = self._last_add if self._last_add is not None else now
        self._place_times += [added] * (places - len(self._place_times))
        self._last_add = None

    def _lead_seconds(self) -> float:
        """How long before a shift's end its rater is replaced. Call with the lock held.

        The k-th shift to start is taken to fill the k-th place added. A rater who takes a place
        but never answers shifts that pairing and makes the lead longer, at most half a shift.
        """
        starts = sorted(shift.first_seen - SHIFT_START_SECONDS for shift in self._shifts.values())
        waits = [start - added for start, added in zip(starts, self._place_times)]
        waits = waits[-FILL_SAMPLE:]
        lead = statistics.median(waits) if len(waits) >= MIN_FILLS else LEAD_SECONDS
        return min(max(lead, LEAD_SECONDS), self._shift_seconds / 2)

    def _hold(self, status: str, now: float, waiting: int, on_shift: int,
              seconds: float) -> str | None:
        """Says why this check should hold off buying, or returns None. Call with the lock
        held."""
        if now - self._feed_ok > STALL_SECONDS:
            return f'the answer feed has not responded for {STALL_SECONDS / 60:.0f} minutes'
        if status == 'paused':
            return 'the experiment is paused'
        if self._last_answer is None and waiting and now - self._last_short > NO_ANSWER_SECONDS:
            return (f'slates have waited {NO_ANSWER_SECONDS / 60:.0f} minutes and no answer has '
                    'arrived; the experiment may be waiting for approval, or no rater qualifies')
        # Counted from when slates began waiting, since raters can't answer before then.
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
        """Adds places if fewer raters are on shift or recruited than the waiting slates need."""
        settings = self._autoscale
        if self._stopped is not None:
            return
        with self._lock:
            feed_error = self._error
        if feed_error is not None:
            # Without the feed no answer arrives, so every slate stays counted as waiting and each
            # check would buy raters for a queue that only grows.
            self._stop(f'the answer feed stopped on an error ({feed_error})', self._clock())
            return
        job = self.client.request('GET', self._path + '/')
        if job['status'] in ('aborted', 'error'):
            self._stop(f"the experiment's status is {job['status']}", self._clock())
            return
        sessions = self.client.request('GET', f'/experiments/{self.id}/sessions/')
        if isinstance(sessions, dict):  # In case the endpoint starts paginating.
            sessions = sessions['results']
        # The endpoint lists finished shifts only, of every job in the experiment.
        finished = {s['id'] for s in sessions if s['job_id'] == self.job_id}
        places = job['num_sessions']

        with self._lock:
            now = self._clock()
            self._shift_seconds = job['config']['strategy']['shift_minutes'] * 60
            self._note_places(places, now)
            lead = self._lead_seconds()
            seconds = self._seconds_per_slate()
            active = self._active(now)
            # Only slates the server has queued can be rated, and each active rater may hold up
            # to SLATES_PER_RATER of them.
            waiting = max(0, len(self._queued) - SLATES_PER_RATER * active)
            # Time left on each unfinished shift. A shift past its end is not leaving, since it
            # will either finish shortly or have its place offered again.
            left = [shift.end(self._shift_seconds) - now
                    for session, shift in self._shifts.items() if session not in finished]
            leaving = sum(0 < t <= lead for t in left)
            on_shift = sum(t > 0 for t in left)
            # Places no rater has taken: every unfinished place whose shift hasn't been seen.
            untaken = max(0, places - len(finished) - len(left))
            held = self._hold(job['status'], now, waiting, on_shift, seconds)
            while self._queue_times and self._queue_times[0] < now - PUSH_WINDOW:
                self._queue_times.popleft()
            push_rate = len(self._queue_times) / max(1.0, min(PUSH_WINDOW, now - self._launched))

        needed = math.ceil(PUSH_RATE_WEIGHT * push_rate * seconds
                           + waiting * seconds / (settings.drain_minutes * 60))
        needed = min(needed, MAX_CONCURRENT_RATERS)
        # Every place not yet finished is a rater on shift or one still to come.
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
        """Stops adding raters for good, and records why in `staffing` and the log. The first
        reason wins."""
        with self._lock:
            if self._stopped is not None:
                return
            self._stopped = reason
            self._staffing = {**self._staffing, 'time': now, 'stopped': reason}
        logger.warning('Autoscaling stopped: %s.', reason)

    def _add_places(self, count: int, now: float) -> int:
        """Buys places for more raters, at the price a fresh costs token fixes.

        Args:
            count: How many places to buy.
            now: The time of this check.

        Returns:
            How many places were bought: `count`, or 0 if the purchase failed or was not sent.
        """
        try:
            costs = self.client.request('GET', self._path + '/costs/')
            with self._buying:
                # close() was called, or the program is ending, while the price was fetched.
                if self._closed.is_set() or _EXITING.is_set():
                    return 0
                with self._lock:
                    self._last_add = self._clock()
                # Retried only on a rate limit, which the API never sees: a retry after a lost
                # response could pay for the places twice.
                self.client.request('POST', self._path + '/add-sessions/', retries=0,
                                    body={'num_sessions': count, 'token': costs['token']})
        except Error as e:
            if e.status == 402:
                self._stop('the project is out of credits or over its spending limit, buying '
                           f'{count} places ({e})', now)
            elif e.status == 400:
                # The API refuses for good: the experiment was aborted, or a limit was reached.
                self._stop(f'the API refused to add places ({e})', now)
            else:
                logger.warning('Autoscaling could not add %d places: %s', count, e)
            return 0
        logger.info('Autoscaling added %d places at %s %s each.', count,
                    costs.get('cost_per_additional_session'), costs.get('currency'))
        return count


@dataclass
class _Shift:
    """What the answer feed shows of one rater's shift. Times are seconds since the epoch."""

    first_seen: float  # When this process received the shift's first answer.
    last_seen: float  # When it received the latest one.
    last_rated: float  # When the server recorded the latest one.

    def end(self, shift_seconds: float) -> float:
        """When the shift is taken to end, counting from `SHIFT_START_SECONDS` before its first
        answer."""
        return self.first_seen - SHIFT_START_SECONDS + shift_seconds


def _transient(error: Exception) -> bool:
    """Whether a failed request may succeed if sent again later."""
    return isinstance(error, Error) and (
        error.status is None or error.status == 429 or error.status in RETRY_STATUSES)


def _backoff(attempt: int) -> float:
    """Seconds to wait before the next try: about 1, 2, 4, then 8, with jitter."""
    return min(2**attempt, 8) * random.uniform(0.5, 1.5)


def _retry_after(response: requests.Response) -> float | None:
    """The seconds a response's `Retry-After` header asks to wait, or None if it gives none."""
    try:
        return max(0.0, float(response.headers['Retry-After']))
    except (KeyError, ValueError):
        return None


def _is_url(stimulus: str | os.PathLike) -> bool:
    """Whether a stimulus is a URL, rather than a path to a file."""
    return isinstance(stimulus, str) and urlparse(stimulus).scheme in URL_SCHEMES


def _name(stimulus: str | os.PathLike) -> str:
    """The name that labels a stimulus's ratings: its file name without the extension."""
    return Path(urlparse(stimulus).path if _is_url(stimulus) else stimulus).stem


def _upload(stimulus: str | os.PathLike) -> dict | str:
    """Returns a URL as it is, or a file's name and base64-encoded contents for upload."""
    if _is_url(stimulus):
        return stimulus
    path = Path(stimulus)
    return {'data': base64.b64encode(path.read_bytes()).decode(), 'filename': path.name}


def _timestamp(value: str | None) -> float | None:
    """Converts the API's ISO 8601 time to seconds since the epoch."""
    if not value:
        return None
    return datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp()
