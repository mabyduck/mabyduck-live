"""A fake Mabyduck API for the tests, and helpers to drive it."""

import threading
import time

import mabyduck as ml

T0 = 1_800_000_000.0  # An arbitrary start time, in seconds since the epoch.

# How long the fake feed holds a request when nothing is new, like the server.
FEED_HOLD = 20.0


class FakeAPI(ml.Client):
    """Answers the endpoints the client uses, and records what it was sent and asked to buy.

    The answer feed serves `feed`, a script of replies and exceptions to raise. With nothing
    scripted, it holds each request, as the server does, until `done` is set.
    """

    def __init__(self):
        super().__init__(api_key='key', project_id='p1')
        self.num_sessions = 2
        self.session_minutes = 5
        self.status = 'active'
        self.statuses: list[str] = []  # Served by the job endpoint, one a request, before status.
        self.finished: list[str] = []
        self.added: list[int] = []
        self.fail_add: int | str | None = None
        self.aborts = 0  # Abort requests received.
        self.created: dict | None = None
        self.pools: list[dict] = [{'id': 'top'}, {'id': 'second'}]  # By priority, highest first.
        self.pool_queries: list[dict] = []  # The query parameters of each pool list request.
        self.feed: list = []
        self.since: list = []  # The cursor each scripted feed request sent.
        self.done = threading.Event()
        self.queued: list[dict] = []  # Queue request bodies, as they arrive.
        self.gate = threading.Event()  # Queue requests wait for it before returning.
        self.gate.set()
        self.fail_queue: Exception | None = None
        self.in_flight = 0
        self.peak = 0
        self.lock = threading.Lock()

    def request(self, method, path, *, body=None, params=None, timeout=60, retries=None):
        if path == '/experiments/x1/jobs/j1/live-slates/':
            deadline = time.monotonic() + FEED_HOLD
            while not self.feed and time.monotonic() < deadline and not self.done.wait(0.01):
                pass
            if not self.feed:
                return {'results': [], 'cursor': params['since']}
            self.since.append(params['since'])
            reply = self.feed.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply
        if path == '/experiments/x1/jobs/j1/queue/':
            assert retries, 'uploads must be retried'
            with self.lock:
                self.queued.append(body)
                self.in_flight += 1
                self.peak = max(self.peak, self.in_flight)
            try:
                assert self.gate.wait(5), 'the test never opened the gate'
                if self.fail_queue is not None:
                    raise self.fail_queue
            finally:
                with self.lock:
                    self.in_flight -= 1
            return None
        if path == '/rater-pools/':
            assert method == 'GET'
            self.pool_queries.append(params)
            return self.pools
        if path == '/workflows/create/':
            assert retries == 0, 'launching must never be retried'
            self.created = body
            return {'experiment': {'id': 'x1'}, 'job': {'id': 'j1'}}
        if path == '/experiments/x1/jobs/j1/':
            status = self.statuses.pop(0) if self.statuses else self.status
            return {'status': status, 'num_sessions': self.num_sessions,
                    'config': {'strategy': {'type': 'live',
                                            'shift_minutes': self.session_minutes}}}
        if path == '/experiments/x1/sessions/':
            # Another job's finished session, which must not count as one of this job's sessions.
            return [{'id': s, 'job_id': 'j1'} for s in self.finished] + [
                {'id': 'other', 'job_id': 'j2'}]
        if path == '/experiments/x1/jobs/j1/costs/':
            return {'token': 'signed', 'cost_per_additional_session': 1.5, 'currency': 'GBP'}
        if path == '/experiments/x1/jobs/j1/add-sessions/':
            assert retries == 0, 'buying must never be retried'
            assert body['token'] == 'signed'
            if isinstance(self.fail_add, int):
                raise ml.Error('refused', self.fail_add)
            self.num_sessions += body['num_sessions']
            self.added.append(body['num_sessions'])
            if self.fail_add == 'lost':
                raise ml.Error('connection reset after the server took the request')
            return {'num_sessions': self.num_sessions}
        if path == '/experiments/x1/jobs/j1/abort/':
            assert method == 'POST'
            self.aborts += 1
            self.status = 'aborted'
            return {'status': 'aborted', 'num_sessions': self.num_sessions}
        raise AssertionError(f'unexpected request {method} {path}')


class Clock:
    """A clock that moves only when a test sets `t`."""

    def __init__(self):
        self.t = T0

    def __call__(self):
        return self.t


def wait_for(condition, timeout=5.0):
    """Waits until condition() is true, and fails the test if it never is."""
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, 'timed out'
        time.sleep(0.005)
