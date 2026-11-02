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

A stimulus is a path to a file, which is uploaded for you, or a URL. Raters see the stimuli in
the order you give them. `poll()` returns rated slates in the same format as the API's slates
endpoints: one rating per stimulus, with the file's name as its `condition`, and the meta you
pushed under `meta['extra']`. A slate's reference and config must be URLs: the API can't take
them as uploads yet.
"""

from __future__ import annotations

import base64
import logging
import os
import random
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable

import requests

__all__ = ['Client', 'Error', 'LiveExperiment', 'Slate']

logger = logging.getLogger(__name__)

# In each pushed slate's meta, the id that matches an answer to its slate.
META_KEY = '_mabyduck'

# Minimum seconds between feed requests, so reading answers uses at most 30 of the API's 100
# requests per minute.
FEED_INTERVAL = 2.0

RETRY_STATUSES = {429, 500, 502, 503, 504}

# How many slates upload at once.
PUSH_WORKERS = 4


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
                               cooldown_days: int | None = None) -> LiveExperiment:
        """Creates a live experiment and launches it, which starts recruiting and billing.

        Args:
            type: The experiment type, such as `'pairwise_image'`.
            name: The experiment's name in the app.
            question: The question raters answer for every slate.
            rater_pool: The id of the rater pool to recruit from.
            raters: How many rater places to recruit in total, across all shifts.
            shift_minutes: How long each rater's paid shift lasts, at most 30.
            concurrent_raters: How many raters work at the same time. The others start as
                shifts end, so the experiment runs for about
                `raters / concurrent_raters * shift_minutes` minutes. Defaults to all at once.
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

        Both exclusions only work with Prolific rater pools, and only with pools that don't use
        a Prolific filter set; launching such a pool with either one fails. They never exclude
        this experiment's own raters.

        Returns:
            The launched experiment.

        Raises:
            Error: The API rejected the experiment, for example over an unknown job id in
                `exclude_jobs`, or a rater pool that can't exclude raters.
        """
        experiment = {'type': type, 'name': name, 'question': question, 'title': title,
                      'introduction': introduction, 'config': config}
        strategy = {'type': 'live', 'shift_minutes': shift_minutes}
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
        return LiveExperiment(self, data['experiment']['id'], data['job']['id'])

    def live_experiment(self, experiment_id: str, *, since: str | None = None) -> LiveExperiment:
        """Reattaches to a live experiment launched earlier.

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
                 since: str | None = None):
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
        threading.Thread(target=self._read, daemon=True).start()

    @property
    def pending(self) -> int:
        """How many slates pushed from this process have no answer yet."""
        with self._lock:
            return len(self._pending)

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
                    for answer in data['results']:
                        extra = answer['meta'].get('extra', {})
                        self._pending.discard(extra.pop(META_KEY, None))
                        self._answers.append(answer)
                    self._fetched = data['cursor'] or self._fetched
            except Exception as e:
                if isinstance(e, Error) and (e.status is None or e.status in RETRY_STATUSES):
                    continue  # Transient, and `request` already backed off: keep reading.
                with self._lock:
                    self._error = e
                return
            time.sleep(max(0.0, FEED_INTERVAL - (time.monotonic() - started)))


def _upload(stimulus: Path | str) -> dict | str:
    """Returns a URL as it is, or a file's name and contents for upload."""
    if isinstance(stimulus, str):
        return stimulus
    path = Path(stimulus)
    return {'data': base64.b64encode(path.read_bytes()).decode(), 'filename': path.name}
