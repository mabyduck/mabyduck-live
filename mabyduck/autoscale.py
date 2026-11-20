"""Autoscaling: the client adds paid sessions to a live experiment as unrated slates pile up.

`Autoscale` holds your settings. `Autoscaler` runs the staffing checks in a background thread,
with the constants below.
"""

from __future__ import annotations

import logging
import math
import statistics
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from .errors import Error

if TYPE_CHECKING:
    from .client import Client

logger = logging.getLogger(__name__)

# Seconds between staffing checks.
SCALE_INTERVAL = 60.0
# The client opens this many sessions at an autoscaled launch, so Mabyduck recruits at once.
LAUNCH_SESSIONS = 2
# The client's limit on concurrent raters for an autoscaled experiment.
MAX_CONCURRENT_RATERS = 100
# The client's limit on new sessions per check.
MAX_ADD = 10
# The client's limit on untaken sessions.
MAX_UNTAKEN = 10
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
#   2. clamps the estimate between LEAD_SECONDS and half a session
LEAD_SECONDS = 120.0
FILL_SAMPLE = 20
MIN_FILLS = 3
# The API reports a session's start only after the session ends, so the client assumes a start
# this many seconds before the session's first answer.
SESSION_START_SECONDS = 60.0
# The client holds off adding sessions when:
#   1. raters mid-session leave waiting slates unanswered for this many seconds, or three slates'
#      time if longer
#   2. the feed gives no response for this many seconds
STALL_SECONDS = 180.0
# The client holds off adding sessions when slates have waited this many seconds without a first
# answer, for example while Mabyduck waits for approval to recruit.
NO_ANSWER_SECONDS = 600.0

# Set when the main thread finishes, so the client stops adding sessions even without close().
# Python then waits for the queued uploads, and a staffing check could otherwise run meanwhile.
_EXITING = threading.Event()
threading._register_atexit(_EXITING.set)


@dataclass(frozen=True)
class Autoscale:
    """Settings for recruiting raters as slates pile up, in place of a fixed number of
    `sessions` at launch.

    Once a minute, the client sets a target number of raters, enough to rate every waiting slate
    within `drain_minutes`:

        target raters = waiting slates x seconds per slate / (drain_minutes x 60)

    The client counts each unfinished session toward the target, including untaken ones, but
    leaves out sessions about to end. When the count falls short of the target, the client adds
    sessions for the difference. It caps:

    - the target at 100 raters
    - new sessions at 10 per check
    - untaken sessions at 10

    After a sudden backlog, the client adds sessions over several checks. For `'pairwise_audio'`
    at the defaults, the target comes to a rater per 10 waiting slates. Use sessions of about 10
    minutes, since a new rater takes a few minutes to arrive.

    In Mabyduck's tests on 4 November 2026, a script pushed 20 audio slates a minute for 30
    minutes, with 10-minute sessions. Each of those experiments ended with 31 to 33 sessions, at
    about EUR 4 a session. The client logs each check and each purchase, with its price, at INFO
    level.

    The client stops adding sessions once the experiment has `max_sessions` sessions, or once the
    project runs out of credits or hits its spending limit.

    Attributes:
        max_sessions: The client's limit on sessions over the whole run, including the 2 from
            launch. You pay for each session, so you pay at most `max_sessions` x the price of a
            session. The client decides how many raters work at once, up to 100.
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


class Autoscaler:
    """Adds sessions to a live experiment, following the rule described under `Autoscale`.

    `LiveExperiment` creates the autoscaler, then tells it about each slate entering the
    server's queue and each response from the answer feed. A background thread runs `check()`
    once a minute until `stop()` or `close()`.

    Args:
        client: The connection to the project.
        experiment_id: The experiment's id.
        job_id: The id of its live job.
        settings: The `Autoscale` settings, with `seconds_per_slate` set.
        session_seconds: The length of a session, in seconds.
    """

    def __init__(self, client: Client, experiment_id: str, job_id: str, settings: Autoscale,
                 session_seconds: float):
        self.settings = settings
        self._client = client
        self._experiment_id = experiment_id
        self._job_id = job_id
        self._path = f'/experiments/{experiment_id}/jobs/{job_id}'
        self._session_seconds = session_seconds
        self._clock = time.time
        self._lock = threading.Lock()
        self._done = threading.Event()  # Set by stop() and close(), to end the checks.
        self._buying = threading.Lock()  # Held during a purchase, so close() can wait for it.
        self._stopped: str | None = None  # The reason for stopping for good, or None.
        self._held: str | None = None  # The latest check's reason for holding off, or None.
        self._staffing: dict = {}

        now = self._clock()
        self._queued: set[str] = set()  # Keys of slates in the server's queue, still unanswered.
        self._queue_low = True  # True while raters may hold every queued slate.
        self._last_queue_low = now  # The latest time the queue was low.
        self._last_answer: float | None = None
        self._last_feed_response = now  # The time of the answer feed's latest response.
        self._gaps: deque[float] = deque(maxlen=GAP_SAMPLE)  # Measured seconds per slate.
        self._sessions: dict[str, _Session] = {}  # Sessions in the feed, by session id.
        self._session_times: list[float] = []  # Addition time of each session, oldest first.
        self._last_add: float | None = now  # Time of the latest request for sessions.

        self._thread = threading.Thread(target=self._run, daemon=True, name='mabyduck-autoscale')
        self._thread.start()

    @property
    def staffing(self) -> dict:
        """The results of the latest check, as described under `LiveExperiment.staffing`."""
        with self._lock:
            return dict(self._staffing)

    def slate_queued(self, key: str) -> None:
        """Records a slate entering the server's queue, once its upload has gone through."""
        with self._lock:
            self._queued.add(key)
            self._update_queue_low(self._clock())

    def feed_responded(self, answers: list[dict], keys: list[str | None]) -> None:
        """Takes in a response from the answer feed.

        Args:
            answers: The response's answers, which may be empty.
            keys: The key of each answer's slate, or None for a slate from another process.
        """
        with self._lock:
            now = self._clock()
            # The autoscaler measures before it takes the slates out of the queue, since each
            # slate stayed queued while its rater worked on it.
            for answer in answers:
                self._measure(answer, now)
                self._last_answer = now
            self._queued.difference_update(keys)
            self._update_queue_low(now)
            self._last_feed_response = now

    def stop(self, reason: str) -> None:
        """Stops adding sessions for good and records the first reason in `staffing` and the
        log."""
        with self._lock:
            if self._stopped is not None:
                return
            self._stopped = reason
            self._staffing = {**self._staffing, 'time': self._clock(), 'stopped': reason}
        self._done.set()
        logger.warning('Autoscaling stopped: %s.', reason)

    def close(self) -> None:
        """Ends the checks, then waits for any purchase in progress to finish."""
        self._done.set()
        with self._buying:  # _add_sessions checks _done under this lock.
            pass

    def check(self) -> None:
        """Adds sessions when the unfinished sessions, other than those about to end, fall short
        of the target for the waiting slates."""
        if self._done.is_set():
            return
        settings = self.settings
        job = self._client.request('GET', self._path + '/')
        if job['status'] in ('aborted', 'error'):
            self.stop(f"the experiment's status is {job['status']}")
            return
        num_sessions = job['num_sessions']
        sessions = self._client.request('GET', f'/experiments/{self._experiment_id}/sessions/')
        if isinstance(sessions, dict):  # In case the endpoint starts paginating.
            sessions = sessions['results']
        # The endpoint lists only finished sessions, from every job in the experiment.
        finished = {s['id'] for s in sessions if s['job_id'] == self._job_id}

        with self._lock:
            now = self._clock()
            self._note_sessions(num_sessions, now)
            lead = self._lead_seconds()
            seconds = self._seconds_per_slate()
            # Raters rate only slates in the server's queue. Each active rater may hold up to
            # SLATES_PER_RATER of them.
            waiting = max(0, len(self._queued) - SLATES_PER_RATER * self._active(now))
            # Seconds until each unfinished session ends. The client expects a rater past the end
            # of their session to finish soon, or Mabyduck to offer the session again.
            left = [session.started + self._session_seconds - now
                    for session_id, session in self._sessions.items()
                    if session_id not in finished]
            leaving = sum(0 < t <= lead for t in left)
            running = sum(t > 0 for t in left)
            # Untaken sessions: unfinished sessions with no answer in the feed yet.
            untaken = max(0, num_sessions - len(finished) - len(left))
            held = self._hold(job['status'], now, waiting, running, seconds)

        needed = math.ceil(waiting * seconds / (settings.drain_minutes * 60))
        needed = min(needed, MAX_CONCURRENT_RATERS)
        # The client counts each unfinished session as a rater mid-session or a future rater,
        # except for sessions about to end.
        covered = max(0, num_sessions - len(finished) - leaving)
        if needed > covered and num_sessions >= settings.max_sessions:
            self.stop(f'the experiment has max_sessions ({settings.max_sessions}) sessions')
        if self._stopped is not None or held:
            add = 0
        else:
            add = max(0, min(needed - covered, MAX_ADD, settings.max_sessions - num_sessions,
                             MAX_UNTAKEN - untaken))
        if held and held != self._held:
            logger.warning('Autoscaling paused: %s.', held)
        self._held = held

        logger.info('Autoscaling: %d slates waiting × %.1f s each over %g min needs %d raters; '
                    '%d unfinished sessions count toward them (%d in all, %d finished, %d ending '
                    'within %.1f min); adding %d.', waiting, seconds, settings.drain_minutes,
                    needed, covered, num_sessions, len(finished), leaving, lead / 60, add)
        added = self._add_sessions(add) if add else 0

        with self._lock:
            self._staffing = {'time': now, 'waiting': waiting, 'seconds_per_slate': seconds,
                              'needed': needed, 'covered': covered, 'sessions': num_sessions,
                              'untaken': untaken, 'added': added, 'lead_seconds': lead,
                              'held': held, 'stopped': self._stopped}

    def _run(self) -> None:
        """Runs a check every SCALE_INTERVAL seconds, in the autoscaling thread."""
        while not self._done.wait(SCALE_INTERVAL) and not _EXITING.is_set():
            try:
                self.check()
            except Exception:
                logger.exception('Autoscaling check failed; trying again in a minute')

    def _add_sessions(self, count: int) -> int:
        """Fetches a price token from the costs endpoint, then adds sessions at that price.

        Args:
            count: The purchase size, in sessions.

        Returns:
            The number of new sessions: `count` after a successful purchase, or 0 after a failed
            or unsent one.
        """
        try:
            costs = self._client.request('GET', self._path + '/costs/')
            with self._buying:
                # stop() or close() ran, or the program began to exit, while the client fetched
                # the price.
                if self._done.is_set() or _EXITING.is_set():
                    return 0
                with self._lock:
                    self._last_add = self._clock()
                # The client retries this request only on a rate limit, since Mabyduck adds and
                # charges for the sessions twice if the client resends it after a lost response.
                self._client.request('POST', self._path + '/add-sessions/', retries=0,
                                     body={'num_sessions': count, 'token': costs['token']})
        except Error as e:
            if e.status == 402:
                self.stop('the project is out of credits or over its spending limit, buying '
                          f'{count} sessions ({e})')
            elif e.status == 400:
                # The API refuses for good after an abort, or once the experiment hits a limit.
                self.stop(f'the API refused to add sessions ({e})')
            else:
                logger.warning('Autoscaling could not add %d sessions: %s', count, e)
            return 0
        logger.info('Autoscaling added %d sessions at %s %s each.', count,
                    costs.get('cost_per_additional_session'), costs.get('currency'))
        return count

    # The methods below read and update the autoscaler's records. Call them with the lock held.

    def _hold(self, status: str, now: float, waiting: int, running: int,
              seconds: float) -> str | None:
        """Returns this check's reason for holding off adding sessions, or None."""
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
        if running and waiting and quiet > stall_after:
            return ('raters are mid-session and slates are waiting, but no answer has arrived for '
                    f'{stall_after / 60:.0f} minutes')
        return None

    def _measure(self, answer: dict, now: float) -> None:
        """Records the time from the rater's previous answer to this one, if slates were waiting
        throughout."""
        session_id = answer.get('session_id')
        rated = _timestamp(answer.get('date_updated'))
        if session_id is None or rated is None:
            return
        session = self._sessions.get(session_id)
        if session is None:
            self._sessions[session_id] = _Session(first_seen=now, last_seen=now, last_rated=rated)
            return
        gap = rated - session.last_rated
        last_low = now if self._queue_low else self._last_queue_low
        # The client measures gaps within a session, so it drops a gap if it exceeds a session's
        # length plus ACTIVE_SECONDS.
        longest = self._session_seconds + ACTIVE_SECONDS
        if 0 < gap <= longest and last_low < session.last_seen - FEED_DELAY:
            self._gaps.append(gap)
        session.last_seen = now
        session.last_rated = max(session.last_rated, rated)

    def _seconds_per_slate(self) -> float:
        """Returns rater-time per slate by averaging the measured times with PRIOR_WEIGHT copies
        of `Autoscale.seconds_per_slate`."""
        prior = self.settings.seconds_per_slate
        return (PRIOR_WEIGHT * prior + sum(self._gaps)) / (PRIOR_WEIGHT + len(self._gaps))

    def _active(self, now: float) -> int:
        """Counts the raters with a recent answer, since each may still hold slates."""
        window = max(ACTIVE_SECONDS, 3 * self._seconds_per_slate())
        return sum(now - session.last_seen <= window for session in self._sessions.values())

    def _update_queue_low(self, now: float) -> None:
        """Notes if raters might have run out of work: with at most SLATES_PER_RATER queued
        slates per active rater, a rater may be waiting for a slate.

        The autoscaler calls this as slates enter the queue and answers arrive.
        """
        low = len(self._queued) <= SLATES_PER_RATER * self._active(now)
        if low or self._queue_low:
            self._last_queue_low = now
        self._queue_low = low

    def _note_sessions(self, num_sessions: int, now: float) -> None:
        """Records an addition time for each new session.

        The client dates new sessions to this process's latest request for sessions, treating the
        launch as the first request. When sessions appear without a request since the last check,
        for example after a top-up in the app, the client dates them to the current time.
        """
        added = self._last_add if self._last_add is not None else now
        self._session_times += [added] * (num_sessions - len(self._session_times))
        self._last_add = None

    def _lead_seconds(self) -> float:
        """Returns the lead time for replacing a rater before their session ends.

        The client pairs the sessions' start times, from the feed, with the times it added
        sessions, in time order, and takes the median wait across the pairs. When a rater takes a
        session and never answers, the later waits come out longer.
        """
        starts = sorted(session.started for session in self._sessions.values())
        waits = [start - added for start, added in zip(starts, self._session_times)]
        waits = waits[-FILL_SAMPLE:]
        lead = statistics.median(waits) if len(waits) >= MIN_FILLS else LEAD_SECONDS
        return min(max(lead, LEAD_SECONDS), self._session_seconds / 2)


@dataclass
class _Session:
    """The client's record of a session, built from the answer feed, with times in seconds
    since the epoch."""

    first_seen: float  # Arrival time of the session's first answer in this process.
    last_seen: float  # Arrival time of the session's latest answer.
    last_rated: float  # Server time of the latest answer.

    @property
    def started(self) -> float:
        """The assumed start of the session, `SESSION_START_SECONDS` before its first answer."""
        return self.first_seen - SESSION_START_SECONDS


def _timestamp(value: str | None) -> float | None:
    """Converts the API's ISO 8601 time to seconds since the epoch, or returns None for a
    missing or unreadable one."""
    try:
        return datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp()
    except (AttributeError, TypeError, ValueError):
        return None
