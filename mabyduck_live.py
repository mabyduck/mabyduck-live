"""A client for Mabyduck live experiments.

With `autoscale`, the client adds paid sessions for raters as unrated slates pile up.
Start from example.py, a working script.

When you are done, abort the experiment in the app at `experiment.url`. Mabyduck then refunds
the untaken sessions. Until then, it keeps filling them with raters, even when no slates are left
to rate.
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
import warnings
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

# The client treats a string stimulus with one of these schemes as a URL, and any other string
# as a file path.
URL_SCHEMES = ('https', 'http', 's3')
# The client stores an id under this key in each pushed slate's meta, to match answers to slates.
META_KEY = '_mabyduck'
# The client retries these server errors.
RETRY_STATUSES = {500, 502, 503, 504}
# The client retries a rate-limited request up to this many times in a row, then gives up.
MAX_RATE_LIMITED = 30
# The client's launch timeout for a new experiment, in seconds.
LAUNCH_WAIT = 120.0
# The client runs this many upload threads.
PUSH_WORKERS = 4
# push() waits until the upload backlog plus the new slate fits in this many bytes of
# base64-encoded files.
MAX_BACKLOG_BYTES = 256 * 2**20
# Minimum seconds between feed requests. The feed thread sends up to 31 requests a minute,
# including its status check, within the API's limit of 100.
FEED_INTERVAL = 2.0
# Seconds between the feed thread's checks of the experiment's status.
STATUS_INTERVAL = 60.0
# The client waits this many shift lengths for a shift to end, since shifts can run over by up
# to half.
MAX_SHIFT_FACTOR = 1.5

# Autoscaling settings, described under `Autoscale`.
# Seconds between staffing checks.
SCALE_INTERVAL = 60.0
# The client opens this many sessions at an autoscaled launch, so Mabyduck recruits at once.
LAUNCH_SESSIONS = 2
# The client's limit on concurrent raters for an autoscaled experiment.
MAX_CONCURRENT_RATERS = 100
# The client's limit on new sessions per check.
MAX_ADD = 10
# The client counts each active rater as holding this many slates: the current one and the next.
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
# The client averages the last GAP_SAMPLE measured times per slate, counting
# `Autoscale.seconds_per_slate` as PRIOR_WEIGHT extra measurements.
GAP_SAMPLE = 200
PRIOR_WEIGHT = 5
# The client counts a rater as active for this many seconds after their latest answer, or for
# three slates' time if that is longer.
ACTIVE_SECONDS = 120.0
# The client assumes each answer arrives in the feed at most this many seconds after the rater
# gives it.
FEED_DELAY = 10.0
# To estimate the wait for a replacement rater, the client:
#   1. takes the median of the last FILL_SAMPLE measured waits, once it has MIN_FILLS of them
#   2. clamps the estimate between LEAD_SECONDS and half a shift
LEAD_SECONDS = 120.0
FILL_SAMPLE = 20
MIN_FILLS = 3
# The API reports a shift's start only after the shift ends, so the client assumes a start this
# many seconds before the shift's first answer.
SHIFT_START_SECONDS = 60.0
# The client holds off adding sessions when:
#   1. raters on shift leave waiting slates unanswered for this many seconds, or three slates'
#      time if longer
#   2. the feed gives no response for this many seconds
STALL_SECONDS = 180.0
# The client holds off adding sessions when slates have waited this many seconds without a first
# answer, for example while Mabyduck waits for approval to recruit.
NO_ANSWER_SECONDS = 600.0
# PUSH_RATE_WEIGHT is experimental and off by default. With a positive weight, the client adds
# this term to the target number of raters:
#     PUSH_RATE_WEIGHT x queue arrivals/s over the last PUSH_WINDOW s x seconds per slate
PUSH_RATE_WEIGHT = 0.0
PUSH_WINDOW = 300.0
# The client's limit on untaken sessions, or None for no limit.
MAX_UNTAKEN: int | None = 10
# Set when the main thread finishes, so the client stops adding sessions even without close().
_EXITING = threading.Event()
threading._register_atexit(_EXITING.set)


class Error(Exception):
    """Raised when an API request fails, a launch does not go through or the answer feed stops.

    Attributes:
        status: The HTTP status of a failed request. The client leaves it None when, for
            example, a connection drops, the experiment lacks a live job, or a launch ends as a
            draft or stays pending for 2 minutes.
    """

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class Slate:
    """A set of stimuli for rating together, with an optional reference, config and metadata.

    Args:
        *stimuli: File paths or https://, http:// or s3:// URLs. Raters get them in the given
            order. The client uploads each file to the API, which accepts images, audio and
            video of up to 20 MB per file. Mabyduck labels each stimulus's ratings with its file
            name minus the extension. Raters get uploaded files under random names, but they can
            read a URL's path.
        reference: A file path or URL, as for a stimulus. Raters get the reference while
            `showReference` is on in the experiment's config, as in
            `config={'pairwiseAudio': {'showReference': True}}`. Mabyduck turns it on by default
            for `'pairwise_image'`, `'pairwise_video'` and `'mushra'`.
        config: Settings for this slate in place of the experiment's, such as
            `{'question': ..., 'description': ...}`, or the URL of a config file.
        meta: Plain JSON data. You get it back with the answer, under `meta['extra']`. Keep
            model and condition names out of it, since raters' browsers receive it too.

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
    """Settings for recruiting raters as slates pile up, in place of a fixed number of
    `sessions` at launch.

    Once a minute, the client sets a target number of raters, enough to rate every waiting slate
    within `drain_minutes`:

        target raters = waiting slates x seconds per slate / (drain_minutes x 60)

    The client counts each unfinished session toward the target, including untaken ones, but
    leaves out shifts about to end. When the count falls short of the target, the client adds
    sessions for the difference. It caps:

    - the target at 100 raters
    - new sessions at 10 per check
    - untaken sessions at 10

    After a sudden backlog, the client adds sessions over several checks. For `'pairwise_audio'`
    at the defaults, the target comes to a rater per 10 waiting slates. Use shifts of about 10
    minutes, since a new rater takes a few minutes to arrive.

    In Mabyduck's tests on 4 November 2026, a script pushed 20 audio slates a minute for 30
    minutes, with 10-minute shifts. Each of those experiments ended with 31 to 33 sessions, at
    about EUR 4 a session. The client logs each check and each purchase, with its price, at INFO
    level.

    The client stops adding sessions once the experiment has `max_sessions` sessions, or once the
    project runs out of credits or hits its spending limit.

    Attributes:
        max_sessions: The client's limit on sessions over the whole run, including the 2 from
            launch. Each session is a paid shift for a rater, so you pay at most `max_sessions` x
            the price of a session. The client decides how many raters work at once, up to 100.
        drain_minutes: The target time, in minutes, for raters to work through the waiting
            slates. Defaults to 5. With a lower value, the client recruits more raters sooner.
            With a higher value, you pay for less idle time.
        seconds_per_slate: The starting estimate of rater-time per slate, which the client
            moves toward the measured times. Defaults to the type's past mean, such as 30 s for
            `'pairwise_audio'`, or 20 s for types without one.
    """

    max_sessions: int
    drain_minutes: float = 5.0
    seconds_per_slate: float | None = None

    def __post_init__(self):
        if self.max_sessions < 1:
            raise ValueError('max_sessions must be at least 1.')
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
        # The client shares this session across its threads, to reuse connections.
        self._http = requests.Session()
        self._http.headers['Authorization'] = f'Api-Key {self.api_key}'

    def launch_live_experiment(self, type: str, *, name: str, question: str, rater_pool: str,
                               shift_minutes: float, sessions: int | None = None,
                               concurrent_raters: int | None = None, title: str | None = None,
                               introduction: str | None = None, language: str | None = None,
                               config: dict | None = None, hourly_rate_gbp: float | None = None,
                               exclude_jobs: Iterable[str] | None = None,
                               cooldown_days: int | None = None,
                               autoscale: Autoscale | None = None,
                               raters: int | None = None) -> LiveExperiment:
        """Creates and launches a live experiment. Mabyduck then recruits raters and bills you.

        The client waits up to 2 minutes for the launch, which usually takes a few seconds.

        Args:
            type: The experiment type, such as `'pairwise_audio'`.
            name: The experiment's name in the app.
            question: Raters answer this question by default.
            rater_pool: Mabyduck recruits raters from the pool with this id. To list the
                project's pools, call
                `request('GET', '/rater-pools/', params={'scope': 'available'})`.
            shift_minutes: The length in minutes of each rater's paid shift, at most 30.
            sessions: The number of sessions, each a paid shift for a rater. With `autoscale`,
                the client opens 2 sessions at launch by default.
            concurrent_raters: The limit on concurrent raters, which Mabyduck enforces on
                Prolific pools only. Defaults to Mabyduck's maximum. With `autoscale`, leave it
                unset.
            title: Mabyduck shows this title to raters.
            introduction: Mabyduck shows these instructions to raters before they start.
            language: A code such as `'fr'` for the language of the rating interface and the
                Prolific study. Defaults to English. Write `question`, `title` and
                `introduction` in this language yourself.
            config: Interface settings, such as `{'pairwiseAudio': {'showReference': True}}`.
            hourly_rate_gbp: Raters' pay per hour, in GBP. Defaults to the platform's rate.
            exclude_jobs: Ids of earlier jobs in this project, such as `LiveExperiment.job_id`.
                On Prolific pools, Mabyduck excludes the raters of these jobs. It rejects the
                launch for an unknown id, or for any exclusion on a filtered Prolific pool.
            cooldown_days: A look-back window in days, up to 3650. Mabyduck also excludes the
                raters of this project's jobs in that window. Pass 0 or None to turn it off.
            autoscale: `Autoscale` settings for adding sessions as slates pile up.
            raters: The old name for `sessions`, which still works.

        Returns:
            The launched experiment.

        Raises:
            ValueError: You set neither `sessions` nor `autoscale`, set both `sessions` and
                `raters`, set both `autoscale` and `concurrent_raters`, or set `sessions` above
                `autoscale.max_sessions`.
            Error: The API rejected the experiment, or the experiment did not launch within 2
                minutes, for example because the project is out of credits or over its spending
                limit. When Mabyduck may still launch and bill the experiment, the client says
                so in the error message. Check the app before launching again.
        """
        if raters is not None:
            if sessions is not None:
                raise ValueError('Set sessions only; raters is its old name.')
            warnings.warn('The raters argument is now called sessions.', DeprecationWarning,
                          stacklevel=2)
            sessions = raters
        experiment = {'type': type, 'name': name, 'question': question, 'title': title,
                      'introduction': introduction, 'language': language, 'config': config}
        strategy = {'type': 'live', 'shift_minutes': shift_minutes}
        if autoscale is not None:
            if concurrent_raters is not None:
                raise ValueError('Autoscaling decides how many raters work at once; leave '
                                 'concurrent_raters unset.')
            if sessions is None:
                sessions = min(LAUNCH_SESSIONS, autoscale.max_sessions)
            if sessions > autoscale.max_sessions:
                raise ValueError('sessions is more than autoscale.max_sessions.')
            if autoscale.seconds_per_slate is None:
                seconds = SECONDS_PER_SLATE.get(type, DEFAULT_SECONDS_PER_SLATE)
                autoscale = replace(autoscale, seconds_per_slate=seconds)
            # Prolific fixes the limit on concurrent raters at launch, so the client sets it to
            # max_sessions, up to MAX_CONCURRENT_RATERS.
            concurrent_raters = min(autoscale.max_sessions, MAX_CONCURRENT_RATERS)
        elif sessions is None:
            raise ValueError('Set sessions, or use autoscale.')
        if concurrent_raters is not None:
            strategy['concurrent_raters'] = concurrent_raters
        job = {'rater_pool_id': rater_pool, 'num_sessions': sessions, 'launch': True,
               'strategy': strategy, 'hourly_rate_gbp': hourly_rate_gbp,
               'exclude_jobs': list(exclude_jobs) if exclude_jobs is not None else None,
               'cooldown_days': cooldown_days}
        # The API refuses an explicit null for several fields, so the client drops unset ones.
        body = {'experiment': {k: v for k, v in experiment.items() if v is not None},
                'job': {k: v for k, v in job.items() if v is not None}}
        # The client retries this request only on a rate limit, since Mabyduck launches and bills
        # a second experiment if the client resends it after a lost response.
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

        Because the client reattaches without autoscaling, new slates go unrated once the paid
        shifts end. To keep autoscaling after a restart, launch a new experiment for new slates
        and keep reading answers from the old one.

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

        The client resends rate-limited requests (HTTP 429) for every method, up to 30 times in
        a row before it raises `Error` with status 429. After dropped connections, timeouts and
        server errors, it resends up to `retries` times, with backoff. The API repeats the action
        of a resent POST, such as adding sessions, so by default the client sends a POST once.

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

        Mabyduck leaves the job as a draft if the project is out of credits or over its spending
        limit.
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

    The client reads answers and uploads slates in background threads until you call `close()`
    or leave the `with` block. With autoscaling, it also adds sessions. Your threads can share an
    instance.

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
        """`Client.launch_live_experiment` and `Client.live_experiment` create this object."""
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
        # Keys of pushed slates. The client removes a slate's key after a failed upload or
        # cancelled future, or once poll() returns its answer.
        self._pending: set[str] = set()
        self._answered: set[str] = set()  # Slates with an answer from the feed.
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
        self._session_times: list[float] = []  # Addition time of each session, oldest first.
        self._last_add: float | None = self._clock()  # Time of the latest request for sessions.
        self._gaps: deque[float] = deque(maxlen=GAP_SAMPLE)
        self._queue_low = True  # True while raters may hold every queued slate.
        self._last_queue_low = self._clock()  # The latest time the queue was low.
        self._last_answer: float | None = None
        self._last_feed_response = self._clock()  # The time of the answer feed's latest response.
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
        """Counts this process's pushed slates, dropping each when `poll()` returns its answer
        or its upload fails."""
        with self._lock:
            return len(self._pending)

    @property
    def staffing(self) -> dict:
        """The results of the latest autoscaling check, as a dict.

        The dict stays empty until the first check, about a minute after launch. Its keys
        include:

        - `waiting`: queued slates without a rater holding them.
        - `needed`: the target number of raters.
        - `sessions`: the sessions before this check.
        - `added`: new sessions from this check, or 0 after a failed purchase.
        - `held`: this check's reason for holding off adding sessions, or None.
        - `stopped`: the reason for stopping autoscaling for good, or None.
        """
        with self._lock:
            return dict(self._staffing)

    def push(self, slates: Slate | Iterable[Slate]) -> Future | list[Future]:
        """Queues slates for rating, without waiting for them to upload.

        The client reads each slate's files, meta and config right away, so once this returns
        you may change them or delete the files. The slates arrive in the queue in no
        particular order. When you push more than about 60 slates a minute, the API rate-limits
        the extra uploads, which the client retries. `push()` blocks while more than about 200 MB
        of files are waiting to upload.

        Args:
            slates: A slate, or several, such as a list.

        Returns:
            A future for a single slate, or a list of futures in the same order for several.
            You may ignore them. A future completes with None once its slate is in the queue.
            If the upload fails, the client logs the failure and stores the `Error` in the
            future for `result()` to raise. Even then, the slate may have arrived in the queue,
            in which case its answer comes in as usual.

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
        # The client round-trips meta and config through JSON, to raise encoding errors in the
        # caller's thread and to copy the values at the moment of the push.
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
        # The client skips the wait below when a done-callback on an upload thread calls push().
        uploader = getattr(self._local, 'uploader', False)
        with self._uploaded:
            # With an empty backlog, the client queues any slate at once, however large.
            self._uploaded.wait_for(lambda: uploader or self._closed.is_set() or not self._backlog
                                    or self._backlog + size <= MAX_BACKLOG_BYTES)
            if self._closed.is_set():
                raise RuntimeError('The experiment is closed.')
            future = self._uploads.submit(self._send, key, item, size)
            # Since a slate's answer can arrive before its upload request returns, the client
            # registers the slate while it holds the lock, which the upload and feed threads take
            # before they handle a slate.
            self._pending.add(key)
            self._backlog += size

        def withdraw(future: Future) -> None:
            # This callback removes the slate from the counts if its future gets cancelled before
            # the upload starts, since the pool then skips `_send`.
            if future.cancelled():
                with self._uploaded:
                    self._pending.discard(key)
                    self._backlog -= size
                    self._uploaded.notify_all()

        # add_done_callback runs the callback at once on a finished future, so the client adds
        # it outside the lock.
        future.add_done_callback(withdraw)
        return future

    def poll(self) -> list[dict]:
        """Returns any new answers since the last call, without waiting.

        The answers come in rating order, as rated slates in the format of the API's slates
        endpoints. After you reattach with `Client.live_experiment`, an answer rarely arrives
        twice.

        Raises:
            Error: The answer feed stopped for good, for example because someone revoked the
                API key or the experiment went into error. After an abort, the client keeps
                reading answers for 1.5 shift lengths, so the raters on shift can finish.
                `poll()` returns any earlier answers first, then raises on the next call.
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
        """Stops adding sessions, waits for pushed slates to finish uploading, and stops reading
        answers.

        Afterwards, `poll()` returns the answers from before the close. You can read later
        answers with `Client.live_experiment(id, since=cursor)`. Raters on shift keep rating
        until their shifts end. Once you abort the experiment in the app at `url`, Mabyduck stops
        filling untaken sessions and refunds them.
        """
        with self._uploaded:
            self._closed.set()
            self._uploaded.notify_all()  # Wakes any blocked push() call, which then raises.
        try:
            # Waits out any purchase in progress, since _add_sessions checks _closed under this
            # lock.
            with self._buying:
                pass
            # From a done-callback on an upload thread, close() shuts the pool down without
            # waiting, since shutdown(wait=True) waits for the calling thread as well.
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
            # The client retries this upload, since `_ingest` skips a slate's second answer.
            # A slow upload to storage can take a minute, hence the 90 s timeout.
            self.client.request('POST', self._path + '/queue/', body={'slates': [item]},
                                timeout=90, retries=6)
        except Exception as e:
            logger.exception('A slate failed to upload: %s', item['meta'])
            with self._lock:
                if key not in self._answered:
                    self._pending.discard(key)
            # The original error's traceback holds the slate's files, so the future gets a fresh
            # error.
            failure = Error(str(e), getattr(e, 'status', None))
        else:
            failure = None
            with self._lock:
                self._queue_times.append(self._clock())
                if key in self._pending and key not in self._answered:
                    self._queued.add(key)
                    self._update_queue_low(self._clock())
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
                        shift_seconds = job['config']['strategy']['shift_minutes'] * 60
                        drain_until = started + shift_seconds * MAX_SHIFT_FACTOR
                # The server holds this request for up to 20 s when nothing is new.
                data = self.client.request('GET', self._path + '/live-slates/',
                                           params={'since': self._fetched}, timeout=90)
                with self._lock:
                    now = self._clock()
                    self._ingest(data['results'], now)
                    self._fetched = data['cursor'] or self._fetched
                    self._last_feed_response = now
                # The client checks this after the read, so that its final read starts after the
                # last shift has ended.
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
                # The client measures before it removes the slate from the queue, since the slate
                # stayed queued while the rater worked on it.
                self._measure(answer, now)
            self._last_answer = now
            extra = answer['meta'].get('extra', {})
            key = extra.pop(META_KEY, None)
            if key is not None:
                if key in self._answered:
                    # The first upload went through before the client retried it, so the slate
                    # is in the queue twice.
                    logger.info('Skipped a second answer to one slate: %s', extra)
                    continue
                self._answered.add(key)
                self._unpolled.add(key)
            self._queued.discard(key)
            self._answers.append(answer)
        self._update_queue_low(now)

    def _measure(self, answer: dict, now: float) -> None:
        """Records the time from the rater's previous answer to this one, if slates were waiting
        throughout. Call with the lock held."""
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
        last_low = now if self._queue_low else self._last_queue_low
        # The client measures gaps within a shift, so it drops a gap if it exceeds a shift plus
        # ACTIVE_SECONDS.
        longest = self._shift_seconds + ACTIVE_SECONDS
        if 0 < gap <= longest and last_low < shift.last_seen - FEED_DELAY:
            self._gaps.append(gap)
        shift.last_seen = now
        shift.last_rated = max(shift.last_rated, rated)

    def _seconds_per_slate(self) -> float:
        """Returns rater-time per slate by averaging the measured times with PRIOR_WEIGHT copies
        of `Autoscale.seconds_per_slate`. Call with the lock held."""
        if self._autoscale is None:
            return sum(self._gaps) / len(self._gaps) if self._gaps else 0.0
        prior = self._autoscale.seconds_per_slate
        return (PRIOR_WEIGHT * prior + sum(self._gaps)) / (PRIOR_WEIGHT + len(self._gaps))

    def _active(self, now: float) -> int:
        """Counts the raters with a recent answer, since each may still hold slates. Call with
        the lock held."""
        window = max(ACTIVE_SECONDS, 3 * self._seconds_per_slate())
        return sum(now - shift.last_seen <= window for shift in self._shifts.values())

    def _update_queue_low(self, now: float) -> None:
        """Notes if raters might have run out of work: with at most SLATES_PER_RATER queued
        slates per active rater, a rater may be waiting for a slate. Call with the lock held.

        The client calls this as slates enter the queue and answers arrive.
        """
        low = len(self._queued) <= SLATES_PER_RATER * self._active(now)
        if low or self._queue_low:
            self._last_queue_low = now
        self._queue_low = low

    def _note_sessions(self, num_sessions: int, now: float) -> None:
        """Records an addition time for each new session. Call with the lock held.

        The client dates new sessions to this process's latest request for sessions, treating the
        launch as the first request. When sessions appear without a request since the last check,
        for example after a top-up in the app, the client dates them to the current time.
        """
        added = self._last_add if self._last_add is not None else now
        self._session_times += [added] * (num_sessions - len(self._session_times))
        self._last_add = None

    def _lead_seconds(self) -> float:
        """Returns the lead time for replacing a rater before their shift ends. Call with the
        lock held.

        The client matches the shifts to the sessions in time order and takes the median wait
        across the pairs. When a rater takes a session and never answers, the later waits come out
        longer.
        """
        starts = sorted(shift.first_seen - SHIFT_START_SECONDS for shift in self._shifts.values())
        waits = [start - added for start, added in zip(starts, self._session_times)]
        waits = waits[-FILL_SAMPLE:]
        lead = statistics.median(waits) if len(waits) >= MIN_FILLS else LEAD_SECONDS
        return min(max(lead, LEAD_SECONDS), self._shift_seconds / 2)

    def _hold(self, status: str, now: float, waiting: int, on_shift: int,
              seconds: float) -> str | None:
        """Returns this check's reason for holding off adding sessions, or None. Call with the
        lock held."""
        if now - self._last_feed_response > STALL_SECONDS:
            return f'the answer feed has not responded for {STALL_SECONDS / 60:.0f} minutes'
        if status == 'paused':
            return 'the experiment is paused'
        if (self._last_answer is None and waiting
                and now - self._last_queue_low > NO_ANSWER_SECONDS):
            return (f'slates have waited {NO_ANSWER_SECONDS / 60:.0f} minutes and no answer has '
                    'arrived; the experiment may be waiting for approval, or no rater qualifies')
        # The client counts quiet time from the later of the last answer and the wait's start.
        quiet = now - max(self._last_answer or 0.0, self._last_queue_low)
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
        """Adds sessions when the unfinished sessions, less shifts about to end, fall short of
        the target for the waiting slates."""
        settings = self._autoscale
        if self._stopped is not None:
            return
        with self._lock:
            feed_error = self._error
        if feed_error is not None:
            # Without the feed, the client counts every queued slate as waiting, so it stops
            # autoscaling to keep the target from rising each check.
            self._stop(f'the answer feed stopped on an error ({feed_error})', self._clock())
            return
        job = self.client.request('GET', self._path + '/')
        if job['status'] in ('aborted', 'error'):
            self._stop(f"the experiment's status is {job['status']}", self._clock())
            return
        finished_sessions = self.client.request('GET', f'/experiments/{self.id}/sessions/')
        if isinstance(finished_sessions, dict):  # In case the endpoint starts paginating.
            finished_sessions = finished_sessions['results']
        # The endpoint lists only finished shifts, from every job in the experiment.
        finished = {s['id'] for s in finished_sessions if s['job_id'] == self.job_id}
        num_sessions = job['num_sessions']

        with self._lock:
            now = self._clock()
            self._shift_seconds = job['config']['strategy']['shift_minutes'] * 60
            self._note_sessions(num_sessions, now)
            lead = self._lead_seconds()
            seconds = self._seconds_per_slate()
            active = self._active(now)
            # Raters rate only slates in the server's queue. Each active rater may hold up to
            # SLATES_PER_RATER of them.
            waiting = max(0, len(self._queued) - SLATES_PER_RATER * active)
            # Seconds until each unfinished shift ends. The client expects a rater past their
            # shift to finish soon, or Mabyduck to offer the session again.
            left = [shift.end(self._shift_seconds) - now
                    for session, shift in self._shifts.items() if session not in finished]
            leaving = sum(0 < t <= lead for t in left)
            on_shift = sum(t > 0 for t in left)
            # Untaken sessions: unfinished sessions without a shift in the feed yet.
            untaken = max(0, num_sessions - len(finished) - len(left))
            held = self._hold(job['status'], now, waiting, on_shift, seconds)
            while self._queue_times and self._queue_times[0] < now - PUSH_WINDOW:
                self._queue_times.popleft()
            push_rate = len(self._queue_times) / max(1.0, min(PUSH_WINDOW, now - self._launched))

        needed = math.ceil(PUSH_RATE_WEIGHT * push_rate * seconds
                           + waiting * seconds / (settings.drain_minutes * 60))
        needed = min(needed, MAX_CONCURRENT_RATERS)
        # The client counts each unfinished session as a rater on shift or a future rater, except
        # for shifts about to end.
        covered = max(0, num_sessions - len(finished) - leaving)
        if needed > covered and num_sessions >= settings.max_sessions:
            self._stop(f'the experiment has max_sessions ({settings.max_sessions}) sessions', now)
        if self._stopped is not None or held:
            add = 0
        else:
            add = max(0, min(needed - covered, MAX_ADD, settings.max_sessions - num_sessions))
            if MAX_UNTAKEN is not None:
                add = min(add, max(0, MAX_UNTAKEN - untaken))
        if held and held != self._held:
            logger.warning('Autoscaling paused: %s.', held)
        self._held = held

        logger.info('Autoscaling: %d slates waiting × %.1f s each over %g min needs %d raters; '
                    '%d unfinished sessions count toward them (%d in all, %d finished, %d ending '
                    'within %.1f min); adding %d.', waiting, seconds, settings.drain_minutes,
                    needed, covered, num_sessions, len(finished), leaving, lead / 60, add)
        buy = add and not self._closed.is_set() and not _EXITING.is_set()
        added = self._add_sessions(add, now) if buy else 0

        with self._lock:
            self._staffing = {'time': now, 'waiting': waiting, 'seconds_per_slate': seconds,
                              'needed': needed, 'covered': covered, 'sessions': num_sessions,
                              'added': added,
                              'lead_seconds': lead, 'held': held, 'stopped': self._stopped,
                              'push_rate': push_rate, 'untaken': untaken}

    def _stop(self, reason: str, now: float) -> None:
        """Stops adding sessions for good and records the first reason in `staffing` and the
        log."""
        with self._lock:
            if self._stopped is not None:
                return
            self._stopped = reason
            self._staffing = {**self._staffing, 'time': now, 'stopped': reason}
        logger.warning('Autoscaling stopped: %s.', reason)

    def _add_sessions(self, count: int, now: float) -> int:
        """Fetches a price token from the costs endpoint, then adds sessions at that price.

        Args:
            count: The purchase size, in sessions.
            now: The time of this check.

        Returns:
            The number of new sessions: `count` after a successful purchase, or 0 after a failed
            or unsent one.
        """
        try:
            costs = self.client.request('GET', self._path + '/costs/')
            with self._buying:
                # close() ran, or the program began to exit, while the client fetched the price.
                if self._closed.is_set() or _EXITING.is_set():
                    return 0
                with self._lock:
                    self._last_add = self._clock()
                # The client retries this request only on a rate limit, since Mabyduck adds and
                # charges for the sessions twice if the client resends it after a lost response.
                self.client.request('POST', self._path + '/add-sessions/', retries=0,
                                    body={'num_sessions': count, 'token': costs['token']})
        except Error as e:
            if e.status == 402:
                self._stop('the project is out of credits or over its spending limit, buying '
                           f'{count} sessions ({e})', now)
            elif e.status == 400:
                # The API refuses for good after an abort, or once the experiment hits a limit.
                self._stop(f'the API refused to add sessions ({e})', now)
            else:
                logger.warning('Autoscaling could not add %d sessions: %s', count, e)
            return 0
        logger.info('Autoscaling added %d sessions at %s %s each.', count,
                    costs.get('cost_per_additional_session'), costs.get('currency'))
        return count


@dataclass
class _Shift:
    """The client's record of a rater's shift, built from the answer feed, with times in seconds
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
    """Returns the wait before the next try, in seconds: about 1, 2, 4, then 8, with jitter."""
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
