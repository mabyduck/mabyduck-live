"""A small client for Mabyduck live experiments.

Launch a live experiment, push slates as you produce them, and collect answers with `poll()`.
Neither waits: `push()` hands slates to a few background threads, which upload them in no
particular order, and another thread reads the answer feed and keeps answers in memory until
you take them.

    import mabyduck_live as mabyduck

    mbd = mabyduck.Client()  # reads MABYDUCK_API_KEY and MABYDUCK_PROJECT
    experiment = mbd.launch_live_experiment(
        'pairwise_image',
        name='My live experiment',
        question='Which image looks better?',
        rater_pool='b9orpkm',  # Mabyduck's crowd-sourced raters
        raters=8,
        shift_minutes=30,
        concurrent_raters=4,  # 4 raters at a time, so 8 shifts of 30 minutes cover an hour
    )
    experiment.push(mabyduck.Slate(Path('a.png'), Path('b.png'), meta={'pair': 7}))
    for answer in experiment.poll():
        print(answer['meta']['extra']['pair'], answer['ratings'])

Or let the experiment recruit raters as slates pile up, instead of sizing the pool yourself:

    experiment = mbd.launch_live_experiment(
        'pairwise_image', name='My live experiment', question='Which image looks better?',
        rater_pool='b9orpkm', raters=2, shift_minutes=5,
        autoscale=mabyduck.Autoscale(max_raters=200, max_concurrent_raters=20),
    )

A stimulus is a path to a file, which is uploaded for you, or a URL. Raters see the stimuli in
the order you give them. `poll()` returns rated slates in the same format as the API's slates
endpoints: one rating per stimulus, with the file's name as its `condition`, and the meta you
pushed under `meta['extra']`. A slate's reference and config must be URLs: the API can't take
them as uploads yet.
"""

from __future__ import annotations

import base64
import logging
import math
import os
import random
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import requests

__all__ = ['Autoscale', 'Client', 'Error', 'LiveExperiment', 'Slate']

logger = logging.getLogger(__name__)

# In each pushed slate's meta, the id that matches an answer to its slate.
META_KEY = '_mabyduck'

# Minimum seconds between feed requests, so reading answers uses at most 30 of the API's 100
# requests per minute.
FEED_INTERVAL = 2.0

RETRY_STATUSES = {429, 500, 502, 503, 504}

# How many slates upload at once.
PUSH_WORKERS = 4

# Autoscaling; see `Autoscale`.
# Seconds between staffing checks. Each check makes two or three requests, four when it buys.
SCALE_INTERVAL = 60.0
# How many recent measurements of rater-time per slate are averaged, and how many are needed
# before they replace `Autoscale.seconds_per_slate`.
GAP_SAMPLE = 200
MIN_GAPS = 20
# A rater who answered this recently, or within three slates' time, is taken to hold a slate.
ACTIVE_SECONDS = 120.0
# A new rater takes about this long to arrive after a place is added (a median of 1.5 to 2.5
# minutes on Prolific), so raters whose shift ends sooner are replaced ahead of time.
LEAD_SECONDS = 120.0
# Raters on shift and slates waiting, but no answer for this long: something is broken, so
# adding raters would not help.
STALL_SECONDS = 180.0
# The most places one check adds, which bounds what a bad estimate can buy.
MAX_ADD = 10
# How late an answer can reach the feed, so a rater's time counts as rating only if slates
# were waiting from just before their previous answer.
FEED_DELAY = 10.0
# A shift's clock starts when its session is created, before the rater reads the instructions,
# so its first answer reaches the feed later: a median of 13 s and at most about a minute in a
# run of 26 five-minute shifts, longer when raters arrive before the first slate. Each shift is
# taken to have started this long before its first answer, so that its end is never estimated
# late and its replacement is recruited in time.
SHIFT_START_SECONDS = 60.0


class Error(Exception):
    """An API request failed.

    Attributes:
        status: The HTTP status, or None when no response arrived.
    """

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class Slate:
    """The stimuli for one rating, with an optional reference, config and metadata.

    Args:
        *stimuli: Each a path to a file to upload, or a URL.
        reference: The URL of a reference shown with the stimuli.
        config: The URL of a config file with per-slate display settings.
        meta: JSON-serializable data that comes back with the answer, under `meta['extra']`.
    """

    def __init__(self, *stimuli: Path | str, reference: str | None = None,
                 config: str | None = None, meta: dict | None = None):
        self.stimuli = stimuli
        self.reference = reference
        self.config = config
        self.meta = meta or {}


@dataclass(frozen=True)
class Autoscale:
    """Lets a live experiment recruit raters as slates pile up, instead of a fixed pool.

    Once a minute, the experiment works out how many raters it needs to rate every slate now
    waiting within `drain_minutes`:

        raters needed = waiting slates × seconds per slate ÷ (drain_minutes × 60)

    and if it has fewer, it adds places for the difference. Places are charged as they are
    added, at the same price per place as at launch. Raters are never sent away: extra raters
    leave when their shift ends, so use short shifts (about 5 minutes) with autoscaling.

    Seconds per slate is measured from the answers: the time between a rater's consecutive
    answers, counted only while slates were waiting for them, averaged over the last 200. It
    covers everything a rater spends per slate, such as loading media and pauses, but not time
    spent waiting for work.

    The count of raters the experiment has includes places it added that no rater has taken
    yet, so slow recruiting never makes it buy the same places twice. It still adds places
    while slates keep piling up, up to `max_concurrent_raters` in all. Places can't be taken
    back, so if you stop pushing while recruiting is slow, those places still fill later, and
    each of their raters is paid for a shift with nothing to rate.

    Autoscaling counts only the slates pushed by the process that launched the experiment, and
    stops when that process exits; `Client.live_experiment` doesn't resume it. It stops adding
    raters for good once the project is out of credits or over its spending limit, the
    experiment has `max_raters` places, or the answer feed has stopped on an error that `poll()`
    raises, and pauses while answers have stopped arriving although raters are on shift (logged
    as a warning), since more raters wouldn't help.

    Attributes:
        max_raters: The most places the experiment may have in total, counting those opened at
            launch. Every place is a paid shift, so this caps what autoscaling can spend.
        max_concurrent_raters: The most raters working at once, at most 100.
        drain_minutes: How soon raters should get through the slates waiting. Lower recruits
            more raters sooner and keeps the queue shorter; higher pays for less idle time.
        seconds_per_slate: The rater-time per slate to assume until 20 answers have been
            measured. The default suits image comparisons; raise it for long audio or video.
        dry_run: Logs what would be added without adding anything.
    """

    max_raters: int
    max_concurrent_raters: int
    drain_minutes: float = 5.0
    seconds_per_slate: float = 12.0
    dry_run: bool = False

    def __post_init__(self):
        if self.max_raters < 1 or self.max_concurrent_raters < 1:
            raise ValueError('max_raters and max_concurrent_raters must be at least 1.')
        if self.drain_minutes <= 0 or self.seconds_per_slate <= 0:
            raise ValueError('drain_minutes and seconds_per_slate must be positive.')


class Client:
    """A connection to one Mabyduck project.

    Args:
        api_key: The API key. Defaults to `MABYDUCK_API_KEY`.
        project: The project id. Defaults to `MABYDUCK_PROJECT`.
        base_url: The API's address. Defaults to `MABYDUCK_API_URL`, then the public API.
    """

    def __init__(self, api_key: str | None = None, project: str | None = None,
                 base_url: str | None = None):
        self.api_key = api_key or os.environ['MABYDUCK_API_KEY']
        self.project = project or os.environ['MABYDUCK_PROJECT']
        self.base_url = base_url or os.environ.get('MABYDUCK_API_URL', 'https://api.mabyduck.com')

    def launch_live_experiment(self, type: str, *, name: str, question: str, rater_pool: str,
                               raters: int, shift_minutes: int,
                               concurrent_raters: int | None = None, title: str | None = None,
                               introduction: str | None = None, config: dict | None = None,
                               hourly_rate_gbp: float | None = None,
                               exclude_jobs: Iterable[str] | None = None,
                               cooldown_days: int | None = None,
                               autoscale: Autoscale | None = None) -> LiveExperiment:
        """Creates a live experiment and launches it, which starts recruiting and billing.

        Args:
            type: The experiment type, such as `'pairwise_image'`.
            name: The experiment's name in the app.
            question: The question raters answer for every slate.
            rater_pool: The id of the rater pool to recruit from.
            raters: How many rater places to recruit in total, across all shifts. With
                `autoscale`, how many to open at launch; a couple is enough, so that the first
                slates don't wait for recruiting to start.
            shift_minutes: How long each rater's paid shift lasts, at most 30.
            concurrent_raters: How many raters work at the same time. The others start as
                shifts end, so the experiment runs for about
                `raters / concurrent_raters * shift_minutes` minutes. Defaults to all at once.
                Leave it unset with `autoscale`, which sets it to
                `autoscale.max_concurrent_raters`.
            title: The title raters see.
            introduction: Instructions shown before raters start.
            config: The experiment's interface settings, such as
                `{'pairwiseImage': {'allowTie': False}}`.
            hourly_rate_gbp: What raters are paid per hour. Defaults to the platform's rate.
            exclude_jobs: Keeps out raters who worked on these earlier jobs, for example so that
                raters who judged one round's images don't judge the next. Each is the id of a
                job in this project, such as an earlier experiment's `LiveExperiment.job_id`.
                Raters are blocked through each job's Prolific study, so a job that never ran
                on Prolific excludes nobody. An id that doesn't name a job in this project
                makes the launch fail.
            cooldown_days: Keeps out raters of every job in this project that had raters in the
                last this-many days, up to 3650. Use it instead of listing jobs when any
                recent rater should stay out. Combines with `exclude_jobs`: a rater excluded by
                either is kept out. 0 or None excludes nobody.
            autoscale: Adds raters as slates pile up; see `Autoscale`.

        Both exclusions only work with Prolific rater pools, and only with pools that don't use
        a Prolific filter set; launching such a pool with either one fails. They never exclude
        this experiment's own raters.

        Returns:
            The launched experiment.

        Raises:
            ValueError: `autoscale` is combined with `concurrent_raters`, or `raters` is more
                than `autoscale.max_raters`.
            Error: The API rejected the experiment, for example over an unknown job id in
                `exclude_jobs`, or a rater pool that can't exclude raters.
        """
        experiment = {'type': type, 'name': name, 'question': question, 'title': title,
                      'introduction': introduction, 'config': config}
        strategy = {'type': 'live', 'shift_minutes': shift_minutes}
        if autoscale is not None:
            if concurrent_raters is not None:
                raise ValueError('Set autoscale.max_concurrent_raters, not concurrent_raters.')
            if raters > autoscale.max_raters:
                raise ValueError('raters is more than autoscale.max_raters.')
            # Also the cap on Prolific, which no throttling of busy projects lowers.
            concurrent_raters = autoscale.max_concurrent_raters
        if concurrent_raters is not None:
            strategy['concurrent_raters'] = concurrent_raters
        job = {'rater_pool_id': rater_pool, 'num_sessions': raters, 'launch': True,
               'strategy': strategy, 'hourly_rate_gbp': hourly_rate_gbp,
               'exclude_jobs': list(exclude_jobs) if exclude_jobs is not None else None,
               'cooldown_days': cooldown_days}
        body = {'experiment': {k: v for k, v in experiment.items() if v is not None},
                'job': {k: v for k, v in job.items() if v is not None}}
        # Never retried: a retry after a lost response could launch, and pay for, a second pool.
        data = self.request('POST', '/workflows/create/', body=body, retries=0)
        return LiveExperiment(self, data['experiment']['id'], data['job']['id'],
                              autoscale=autoscale, shift_minutes=shift_minutes)

    def live_experiment(self, experiment_id: str, *, since: str | None = None) -> LiveExperiment:
        """Reattaches to a live experiment launched earlier, without its autoscaling.

        Args:
            experiment_id: The experiment's id.
            since: A cursor saved from `LiveExperiment.cursor`. Answers before it are skipped.

        Returns:
            The experiment, reading answers from `since` onwards.
        """
        experiment = self.request('GET', f'/experiments/{experiment_id}/')
        jobs = [job['id'] for job in experiment['jobs']
                if job['config']['strategy']['type'] == 'live']
        return LiveExperiment(self, experiment_id, jobs[0], since=since)

    def request(self, method: str, path: str, *, body: dict | None = None,
                params: dict | None = None, timeout: float = 60, retries: int = 6) -> dict | None:
        """Calls the API under this project, retrying rate limits, server errors and dropped
        connections. Waits as long as the server's `Retry-After` asks, or else a short,
        jittered backoff of at most about 8 s.

        Args:
            method: The HTTP method.
            path: The path under `/projects/<project>`.
            body: A JSON body.
            params: Query parameters.
            timeout: Seconds to wait for a response.
            retries: How many times to retry.

        Returns:
            The decoded JSON response, or None for an empty one.

        Raises:
            Error: The request failed, or kept failing after its retries.
        """
        url = f'{self.base_url}/projects/{self.project}{path}'
        headers = {'Authorization': f'Api-Key {self.api_key}'}
        for attempt in range(retries + 1):
            delay = min(2**attempt, 8) * random.uniform(0.5, 1.5)
            try:
                r = requests.request(method, url, json=body, params=params, headers=headers,
                                     timeout=timeout)
            except requests.RequestException as e:
                if attempt == retries:
                    raise Error(f'{method} {path}: {e}') from e
            else:
                if r.ok:
                    return r.json() if r.content else None
                if r.status_code not in RETRY_STATUSES or attempt == retries:
                    raise Error(f'{method} {path}: HTTP {r.status_code}: {r.text[:2000]}',
                                r.status_code)
                # The API's rate limit says how long until it lets the next request through.
                if r.headers.get('Retry-After', '').isdigit():
                    delay = int(r.headers['Retry-After']) + random.random()
            time.sleep(delay)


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


class LiveExperiment:
    """A launched live experiment: push slates to it and poll for answers.

    Creating one starts a daemon thread that reads the answer feed, and a few threads that
    upload pushed slates. Python waits for pushed slates to finish uploading before it exits.
    One instance can be shared across threads.

    Attributes:
        id: The experiment's id.
        job_id: The id of its live job.
        cursor: The resume point: everything up to the last answer `poll()` returned. Pass it
            to `Client.live_experiment(since=...)` to continue after a restart.
    """

    def __init__(self, client: Client, experiment_id: str, job_id: str, *,
                 since: str | None = None, autoscale: Autoscale | None = None,
                 shift_minutes: float | None = None):
        self.client = client
        self.id = experiment_id
        self.job_id = job_id
        self.cursor = since
        self._path = f'/experiments/{experiment_id}/jobs/{job_id}'
        self._lock = threading.Lock()
        self._pending: set[str] = set()
        self._answers: list[dict] = []
        self._fetched = since
        self._error: Exception | None = None
        self._uploads = ThreadPoolExecutor(PUSH_WORKERS, thread_name_prefix='mabyduck-push')

        # Autoscaling state, kept up to date even without autoscaling.
        self._clock = time.time
        self._autoscale = autoscale
        self._shift_seconds = (shift_minutes or 0) * 60
        self._queued: set[str] = set()  # Pushed slates that reached the queue, unanswered.
        self._shifts: dict[str, _Shift] = {}
        self._gaps: deque[float] = deque(maxlen=GAP_SAMPLE)
        self._short = True  # Whether every queued slate may be held by a rater.
        self._last_short = self._clock()  # When the queue was last that short.
        self._last_answer: float | None = None
        self._staffing: dict = {}
        self._stopped: str | None = None
        self._stall_warned = False

        threading.Thread(target=self._read, daemon=True).start()
        if autoscale is not None:
            threading.Thread(target=self._scale_forever, daemon=True,
                             name='mabyduck-autoscale').start()

    @property
    def pending(self) -> int:
        """How many slates pushed from this process have no answer yet."""
        with self._lock:
            return len(self._pending)

    @property
    def staffing(self) -> dict:
        """The latest autoscaling check, empty until the first one, about a minute after launch.

        Keys: `time` (seconds since the epoch), `waiting` (slates waiting for a rater),
        `seconds_per_slate`, `needed` (raters needed, after the caps), `have` (raters on shift
        or recruited, less those about to leave), `places` (places so far), `added` (places
        this check added, or would have with `dry_run`), and `stopped` (why autoscaling stopped
        adding raters, or None).
        """
        with self._lock:
            return dict(self._staffing)

    def push(self, slates: Slate | Iterable[Slate]) -> None:
        """Queues slates for rating without waiting for them to upload.

        The files are read right away, then background threads send one request per slate, a
        few at a time, in no particular order. One slate per request keeps each request small,
        so the server never decodes more than one slate's files at a time. A slate that fails
        to upload is logged and dropped.

        Args:
            slates: One slate or any iterable of them.
        """
        if isinstance(slates, Slate):
            slates = [slates]
        for slate in slates:
            key = uuid.uuid4().hex
            item = {'stimuli': [_upload(s) for s in slate.stimuli],
                    'meta': {**slate.meta, META_KEY: key}}
            if slate.reference:
                item['reference'] = slate.reference
            if slate.config:
                item['config'] = slate.config
            # Registered before the request, since the answer can arrive before it returns.
            with self._lock:
                self._pending.add(key)
            self._uploads.submit(self._send, key, item)

    def _send(self, key: str, item: dict) -> None:
        try:
            # The server answers within seconds, but a slow upload to its storage can take a
            # minute; giving up sooner would retry, and duplicate, a slate that went through.
            self.client.request('POST', self._path + '/queue/', body={'slates': [item]},
                                timeout=90)
        except Exception:
            logger.exception('Dropped a slate that failed to upload: %s', item['meta'])
            with self._lock:
                self._pending.discard(key)
        else:
            with self._lock:
                if key in self._pending:
                    self._queued.add(key)
                    self._update_short(self._clock())

    def poll(self) -> list[dict]:
        """Returns every answer that has arrived since the last call, without waiting.

        Each answer is a rated slate in the format of the API's slates endpoints. Answers come in
        the order they were rated, each exactly once.

        Raises:
            Error: The feed reader stopped on an error it could not retry, such as a revoked
                API key. Answers that arrived before it are returned first.
        """
        with self._lock:
            answers, self._answers = self._answers, []
            self.cursor = self._fetched
            if not answers and self._error is not None:
                raise self._error
        return answers

    def _read(self) -> None:
        while True:
            started = time.monotonic()
            try:
                # The server holds this request for up to 20 s when nothing is new.
                data = self.client.request('GET', self._path + '/live-slates/',
                                           params={'since': self._fetched}, timeout=90)
                with self._lock:
                    self._ingest(data['results'], self._clock())
                    self._fetched = data['cursor'] or self._fetched
            except Exception as e:
                if isinstance(e, Error) and (e.status is None or e.status in RETRY_STATUSES):
                    continue  # Transient, and `request` already backed off: keep reading.
                with self._lock:
                    self._error = e
                return
            time.sleep(max(0.0, FEED_INTERVAL - (time.monotonic() - started)))

    def _ingest(self, answers: list[dict], now: float) -> None:
        """Takes in answers from the feed. Call with the lock held."""
        for answer in answers:
            # Measured before the answer leaves the queue, since its rater's time ran until now.
            self._measure(answer, now)
            extra = answer['meta'].get('extra', {})
            key = extra.pop(META_KEY, None)
            self._pending.discard(key)
            self._queued.discard(key)
            self._answers.append(answer)
            self._last_answer = now
        self._update_short(now)

    def _measure(self, answer: dict, now: float) -> None:
        """Records the rater-time an answer took. Call with the lock held.

        That time runs from the rater's previous answer to this one. It is kept only if slates
        were waiting throughout, so that none of it was spent waiting for work. All raters'
        times are pooled, so their mean is the total time raters spent ÷ the slates they rated.
        """
        session = answer.get('session_id')
        rated = _timestamp(answer.get('date_updated'))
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
        """Rater-time per slate: measured once there are enough answers. Call with the lock
        held."""
        if self._autoscale is None or len(self._gaps) >= MIN_GAPS:
            return sum(self._gaps) / len(self._gaps) if self._gaps else 0.0
        return self._autoscale.seconds_per_slate

    def _active(self, now: float) -> int:
        """Raters who answered recently, and so may hold a slate. Call with the lock held."""
        window = max(ACTIVE_SECONDS, 3 * self._seconds_per_slate())
        return sum(now - shift.last_seen <= window for shift in self._shifts.values())

    def _update_short(self, now: float) -> None:
        """Notes whether raters might have run out of work. Call with the lock held.

        Until the queue holds more slates than raters could be holding, a rater may be waiting
        for one. The queue only changes when a slate arrives or an answer does, so its state
        holds from one call to the next.
        """
        short = len(self._queued) <= self._active(now)
        if short or self._short:
            self._last_short = now
        self._short = short

    def _scale_forever(self) -> None:
        while self._stopped is None:
            time.sleep(SCALE_INTERVAL)
            try:
                self._scale()
            except Exception:
                logger.exception('Autoscaling check failed; trying again in a minute')

    def _scale(self) -> None:
        """Adds places if fewer raters are on shift or recruited than the waiting slates need."""
        settings = self._autoscale
        with self._lock:
            feed_error = self._error
        if feed_error is not None:
            # Without the feed no answer arrives, so every slate stays counted as waiting and each
            # check would buy raters for a queue that only grows.
            self._stopped = f'the answer feed stopped on an error ({feed_error})'
            logger.warning('Autoscaling stopped: %s.', self._stopped)
            return
        job = self.client.request('GET', self._path + '/')
        if job['status'] in ('aborted', 'closed', 'error'):
            self._stopped = f"the experiment's status is {job['status']}"
            logger.warning('Autoscaling stopped: %s.', self._stopped)
            return
        sessions = self.client.request('GET', f'/experiments/{self.id}/sessions/')
        if isinstance(sessions, dict):  # In case the endpoint starts paginating.
            sessions = sessions['results']
        # The endpoint lists finished shifts only.
        finished = {s['id'] for s in sessions if s['job_id'] == self.job_id}
        places = job['num_sessions']

        with self._lock:
            now = self._clock()
            seconds = self._seconds_per_slate()
            active = self._active(now)
            # Raters may be holding as many slates as there are active raters.
            waiting = max(0, len(self._pending) - active)
            # Shifts that end before a replacement could arrive. A shift past its end is left
            # in, since it will either finish shortly or have its place offered again.
            leaving = sum(
                0 < shift.end(self._shift_seconds) - now <= LEAD_SECONDS
                for session, shift in self._shifts.items() if session not in finished
            )
            on_shift = sum(
                shift.end(self._shift_seconds) > now
                for session, shift in self._shifts.items() if session not in finished
            )
            quiet = self._last_answer is not None and now - self._last_answer > STALL_SECONDS
            stalled = on_shift > 0 and waiting > 0 and quiet

        needed = math.ceil(waiting * seconds / (settings.drain_minutes * 60))
        needed = min(needed, settings.max_concurrent_raters)
        # Every place not yet finished is a rater on shift or one still to come.
        have = max(0, places - len(finished) - leaving)
        add = max(0, min(needed - have, MAX_ADD, settings.max_raters - places))
        if self._stopped is not None or stalled:
            add = 0

        if stalled and not self._stall_warned:
            logger.warning('Autoscaling paused: raters are on shift and %d slates are waiting, '
                           'but no answer has arrived for %d minutes.', waiting,
                           STALL_SECONDS // 60)
        self._stall_warned = stalled
        if needed > have and places >= settings.max_raters and self._stopped is None:
            self._stopped = f'the experiment has max_raters ({settings.max_raters}) places'
            logger.warning('Autoscaling stopped: %s.', self._stopped)

        logger.info('Autoscaling: %d slates waiting × %.1f s each over %g min needs %d raters; '
                    'have %d (%d places, %d finished, %d leaving soon); adding %d.',
                    waiting, seconds, settings.drain_minutes, needed, have, places,
                    len(finished), leaving, add)
        if add and not settings.dry_run:
            self._add_places(add)

        with self._lock:
            self._staffing = {'time': now, 'waiting': waiting, 'seconds_per_slate': seconds,
                              'needed': needed, 'have': have, 'places': places, 'added': add,
                              'stopped': self._stopped}

    def _add_places(self, count: int) -> None:
        """Buys places for more raters, at the price a fresh costs token fixes."""
        costs = self.client.request('GET', self._path + '/costs/')
        try:
            # Never retried: a retry after a lost response could pay for the places twice. If
            # the first attempt went through, the next check sees the places and adds none.
            self.client.request('POST', self._path + '/add-sessions/', retries=0,
                                body={'num_sessions': count, 'token': costs['token']})
        except Error as e:
            if e.status == 402:
                self._stopped = 'the project is out of credits or over its spending limit'
                logger.warning('Autoscaling stopped: %s.', self._stopped)
            else:
                logger.warning('Autoscaling could not add %d places: %s', count, e)


def _timestamp(value: str | None) -> float | None:
    """Converts the API's ISO 8601 time to seconds since the epoch."""
    if not value:
        return None
    return datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp()


def _upload(stimulus: Path | str) -> dict | str:
    """Returns a URL as it is, or a file's name and contents for upload."""
    if isinstance(stimulus, str):
        return stimulus
    path = Path(stimulus)
    return {'data': base64.b64encode(path.read_bytes()).decode(), 'filename': path.name}
