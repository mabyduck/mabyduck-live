"""Slates, and a launched live experiment for pushing them and polling for answers."""

from __future__ import annotations

import base64
import json
import logging
import os
import threading
import time
import uuid
from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlparse

from .autoscale import Autoscale, Autoscaler
from .errors import RETRY_STATUSES, Error

if TYPE_CHECKING:
    from .client import Client

logger = logging.getLogger(__name__)

# The client treats a string stimulus with one of these schemes as a URL, and any other string
# as a file path.
URL_SCHEMES = ('https', 'http', 's3')
# The client stores an id under this key in each pushed slate's meta, to match answers to slates.
META_KEY = '_mabyduck'
# The client stores `Slate.id` under this key in the slate's meta, and returns it as the
# answer's id.
ID_KEY = '_mabyduck_id'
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
# The client waits this many session lengths for a session to end, since sessions can run over
# by up to half.
MAX_SESSION_FACTOR = 1.5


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
            `config={'showReference': True}`. Mabyduck turns it on by default
            for `'pairwise_image'`, `'pairwise_video'` and `'mushra'`.
        id: Your own id for the slate, as a string or a number. You get it back as the
            answer's `'id'`.
        config: Settings for this slate in place of the experiment's, such as
            `{'question': ..., 'description': ...}`, or the URL of a config file.
        meta: Plain JSON data. You get it back with the answer, under `meta['extra']`. Keep
            model and condition names out of it, since raters' browsers receive it too.
        group: A rater group number, from 0 to 2**31 - 1. After a rater gets their first
            slate with a group, Mabyduck gives them only slates of that group or slates without
            a group, for the rest of the experiment.

    Raises:
        ValueError: Two stimuli have the same file name, minus the extension, or `group` is
            not an integer from 0 to 2**31 - 1.
    """

    def __init__(self, *stimuli: str | os.PathLike, id: str | int | None = None,
                 reference: str | os.PathLike | None = None, config: dict | str | None = None,
                 meta: dict | None = None, group: int | None = None):
        names = [_name(stimulus) for stimulus in stimuli]
        if len(set(names)) != len(names):
            raise ValueError('The stimuli on a slate need different file names, since each '
                             f'name, without its extension, labels its ratings: {names}')
        # The client checks the group here, since the API would refuse it only in the
        # background upload.
        if group is not None and not (isinstance(group, int) and 0 <= group < 2**31):
            raise ValueError(f'group must be an integer from 0 to 2**31 - 1, not {group!r}.')
        self.stimuli = stimuli
        self.id = id
        self.reference = reference
        self.config = config
        self.meta = meta or {}
        self.group = group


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
                 session_minutes: float, since: str | None = None,
                 autoscale: Autoscale | None = None):
        """`Client.launch_live_experiment` and `Client.live_experiment` create this object."""
        self.client = client
        self.id = experiment_id
        self.job_id = job_id
        app_url = client.base_url.replace('//api.', '//app.', 1)
        self.url = f'{app_url}/projects/{client.project_id}/experiments/{experiment_id}/'
        self.cursor = since
        self._path = f'/experiments/{experiment_id}/jobs/{job_id}'
        self._session_seconds = session_minutes * 60
        self._lock = threading.Lock()
        self._uploaded = threading.Condition(self._lock)  # Notified as each upload ends.
        self._closed = threading.Event()
        # Keys of pushed slates. The client removes a slate's key after a failed upload, or once
        # poll() returns its answer.
        self._pending: set[str] = set()
        self._answered: set[str] = set()  # Slates with an answer from the feed.
        self._unpolled: set[str] = set()  # Answered slates, until poll() returns their answers.
        self._backlog = 0  # Size of the upload backlog, in bytes of encoded files.
        self._answers: list[dict] = []
        self._fetched = since
        self._error: Error | None = None

        self._autoscaler: Autoscaler | None = None
        if autoscale is not None:
            self._autoscaler = Autoscaler(client, experiment_id, job_id, autoscale,
                                          self._session_seconds)
        self._uploads = ThreadPoolExecutor(PUSH_WORKERS, thread_name_prefix='mabyduck-push')
        self._reader = threading.Thread(target=self._read, daemon=True, name='mabyduck-feed')
        self._reader.start()

    @property
    def pending(self) -> int:
        """Counts this process's pushed slates, dropping each when `poll()` returns its answer
        or its upload fails."""
        with self._lock:
            return len(self._pending)

    @property
    def staffing(self) -> dict:
        """The results of the latest autoscaling check, as a dict.

        The dict stays empty until the first check, about a minute after launch. Its keys are:

        - `time`: the time of the check, in seconds since the epoch.
        - `waiting`: queued slates without a rater holding them.
        - `seconds_per_slate`: the estimate of rater-time per slate.
        - `needed`: the target number of raters.
        - `covered`: the unfinished sessions counted toward the target.
        - `sessions`: the sessions before this check.
        - `untaken`: the sessions without a rater before this check.
        - `added`: new sessions from this check, or 0 after a failed purchase.
        - `lead_seconds`: the lead time for replacing a rater before their session ends.
        - `held`: this check's reason for holding off adding sessions, or None.
        - `stopped`: the reason for stopping autoscaling for good, or None.
        """
        return self._autoscaler.staffing if self._autoscaler is not None else {}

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
            TypeError: A slate's meta, config or id holds a non-JSON value, such as a numpy
                integer or a date.
            ValueError: A slate's meta or config holds NaN or infinity.
            OSError: The client failed to read a file, for example because of a mistyped path.
            RuntimeError: The experiment is closed.
            When `push()` raises partway through a list, it has already queued the earlier
            slates for upload.
        """
        if isinstance(slates, Slate):
            return self._push(slates)
        return [self._push(slate) for slate in slates]

    def poll(self) -> list[dict]:
        """Returns any new answers since the last call, without waiting.

        The answers come in rating order, as rated slates in the format of the API's slates
        endpoints. An answer's `'id'` is the `id` you gave its slate. For a slate without one,
        it is Mabyduck's own number for the rated slate. After you reattach with
        `Client.live_experiment`, an answer rarely arrives twice.

        Raises:
            Error: The answer feed stopped for good, for example because someone revoked the
                API key or the experiment went into error. After an abort, the client keeps
                reading answers for 1.5 session lengths, so raters mid-session can finish.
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
        answers with `Client.live_experiment(id, since=cursor)`. Raters mid-session keep rating
        until their sessions end. Mabyduck keeps filling untaken sessions until you call
        `abort()`, which also works after a close.
        """
        with self._uploaded:
            self._closed.set()
            self._uploaded.notify_all()  # Wakes any blocked push() call, which then raises.
        try:
            if self._autoscaler is not None:
                self._autoscaler.close()
            self._uploads.shutdown()
        except BaseException:  # On Ctrl-C, for example, the client cancels the queued uploads.
            self._uploads.shutdown(wait=False, cancel_futures=True)
            raise
        # The feed thread exits once its current request returns.

    def abort(self) -> None:
        """Aborts the experiment for good and stops adding sessions.

        Mabyduck stops filling untaken sessions and refunds them. Raters mid-session keep rating
        queued slates until their sessions end. `poll()` returns their answers for another 1.5
        session lengths, then raises `Error`.

        Raises:
            Error: The abort request failed, so the experiment may still be running. Call
                `abort()` again, or abort the experiment in the app at `url`.
        """
        if self._autoscaler is not None:
            self._autoscaler.stop('abort() was called')
        # The client resends a failed abort, since Mabyduck refunds an aborted experiment once.
        self.client.request('POST', self._path + '/abort/', retries=6)

    def __enter__(self) -> LiveExperiment:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def _push(self, slate: Slate) -> Future:
        """Queues a single slate, as described under `push`."""
        if self._closed.is_set():
            raise RuntimeError('The experiment is closed.')
        # The client round-trips meta, config and id through JSON, to raise encoding errors in
        # the caller's thread and to copy the values at the moment of the push.
        copied = json.loads(json.dumps({'meta': slate.meta, 'config': slate.config,
                                        'id': slate.id}, allow_nan=False))
        key = uuid.uuid4().hex
        item = {'stimuli': [_upload(s) for s in slate.stimuli],
                'meta': {**copied['meta'], META_KEY: key}}
        if copied['id'] is not None:
            item['meta'][ID_KEY] = copied['id']
        if slate.reference is not None:
            item['reference'] = _upload(slate.reference)
        if copied['config'] is not None:
            item['config'] = copied['config']
        if slate.group is not None:
            item['group'] = slate.group
        files = [*item['stimuli'], item.get('reference')]
        size = sum(len(file['data']) for file in files if isinstance(file, dict))
        with self._uploaded:
            # With an empty backlog, the client queues any slate at once, however large.
            self._uploaded.wait_for(lambda: self._closed.is_set() or not self._backlog
                                    or self._backlog + size <= MAX_BACKLOG_BYTES)
            if self._closed.is_set():
                raise RuntimeError('The experiment is closed.')
            future = self._uploads.submit(self._send, key, item, size)
            # Since a slate's answer can arrive before its upload request returns, the client
            # registers the slate while it holds the lock, which the upload and feed threads take
            # before they handle a slate.
            self._pending.add(key)
            self._backlog += size
        return future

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
                if self._autoscaler is not None and key not in self._answered:
                    self._autoscaler.slate_queued(key)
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
        drain_until = None  # After an abort, the latest possible end of the last session.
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
                        # Raters mid-session keep rating queued slates until their sessions end.
                        drain_until = started + self._session_seconds * MAX_SESSION_FACTOR
                # The server holds this request for up to 20 s when nothing is new.
                data = self.client.request('GET', self._path + '/live-slates/',
                                           params={'since': self._fetched}, timeout=90)
                with self._lock:
                    self._ingest(data['results'])
                    self._fetched = data['cursor'] or self._fetched
                # The client checks this after the read, so that its final read starts after the
                # last session has ended.
                if drain_until is not None and started >= drain_until:
                    self._end_feed(Error("The experiment was aborted, and its raters' sessions "
                                         'have ended.'))
                    return
            except Exception as e:
                if not _transient(e):
                    self._end_feed(e)
                    return
                # `request` has already retried with backoff, so this warning is rare.
                logger.warning('Answer feed request failed; retrying: %s', e)
            self._closed.wait(max(0.0, FEED_INTERVAL - (time.monotonic() - started)))

    def _ingest(self, answers: list[dict]) -> None:
        """Takes in a feed response's answers. Call with the lock held."""
        keys = []
        for answer in answers:
            extra = answer['meta'].get('extra', {})
            keys.append(extra.pop(META_KEY, None))
            if ID_KEY in extra:
                answer['id'] = extra.pop(ID_KEY)
        if self._autoscaler is not None:
            self._autoscaler.feed_responded(answers, keys)
        for key, answer in zip(keys, answers):
            if key is not None:
                if key in self._answered:
                    # The first upload went through before the client retried it, so the slate
                    # is in the queue twice.
                    logger.info('Skipped a second answer to one slate: %s',
                                answer['meta']['extra'])
                    continue
                self._answered.add(key)
                self._unpolled.add(key)
            self._answers.append(answer)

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
        if self._autoscaler is not None:
            # Without the feed, the autoscaler counts every queued slate as waiting, so it stops
            # to keep the target from rising each check.
            self._autoscaler.stop(f'the answer feed stopped on an error ({error})')


def _transient(error: Exception) -> bool:
    """Returns True if a failed request may succeed when sent again later."""
    return isinstance(error, Error) and (
        error.status is None or error.status == 429 or error.status in RETRY_STATUSES)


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
