"""Autoscaling against a fake API, driving the staffing check and the feed by hand."""

import logging
import time
from datetime import datetime, timezone

import pytest

import mabyduck_live as ml

T0 = 1_800_000_000.0  # An arbitrary start time, in seconds since the epoch.


class FakeAPI(ml.Client):
    """Answers the endpoints autoscaling uses, and records what it was asked to buy."""

    def __init__(self, places: int = 2):
        super().__init__(api_key='key', project='p1')
        self.places = places
        self.finished: list[str] = []
        self.status = 'active'
        self.added: list[int] = []
        self.fail_add: int | str | None = None
        self.created: dict | None = None

    def request(self, method, path, *, body=None, params=None, timeout=60, retries=6):
        if path.endswith('/live-slates/'):
            time.sleep(0.05)
            return {'results': [], 'cursor': None}
        if path.endswith('/queue/'):
            return None
        if path == '/workflows/create/':
            self.created = body
            return {'experiment': {'id': 'x1'}, 'job': {'id': 'j1'}}
        if path == '/experiments/x1/jobs/j1/':
            return {'status': self.status, 'num_sessions': self.places}
        if path == '/experiments/x1/sessions/':
            return [{'id': s, 'job_id': 'j1'} for s in self.finished]
        if path == '/experiments/x1/jobs/j1/costs/':
            return {'token': 'signed'}
        if path == '/experiments/x1/jobs/j1/add-sessions/':
            assert retries == 0, 'buying must never be retried'
            assert body['token'] == 'signed'
            if self.fail_add == 402:
                raise ml.Error('out of credits', 402)
            self.places += body['num_sessions']
            self.added.append(body['num_sessions'])
            if self.fail_add == 'lost':
                raise ml.Error('connection reset after the server took the request')
            return {'num_sessions': self.places}
        raise AssertionError(f'unexpected request {method} {path}')


class Clock:
    def __init__(self):
        self.t = T0

    def __call__(self):
        return self.t


def make(api=None, **settings):
    api = api or FakeAPI()
    settings = {'max_raters': 100, 'max_concurrent_raters': 20, **settings}
    experiment = ml.LiveExperiment(api, 'x1', 'j1', autoscale=ml.Autoscale(**settings),
                                   shift_minutes=5)
    clock = Clock()
    experiment._clock = clock
    with experiment._lock:
        experiment._last_short = T0
    return api, experiment, clock


def queue(experiment, n):
    """Puts n slates in the queue, as if pushed and uploaded."""
    keys = [f'k{len(experiment._pending) + len(experiment._answers) + i}' for i in range(n)]
    with experiment._lock:
        experiment._pending.update(keys)
        experiment._queued.update(keys)
        experiment._update_short(experiment._clock())
    return keys


def answer(experiment, key, session, rated_at, received_at=None):
    """Delivers one answer through the feed."""
    rated = datetime.fromtimestamp(rated_at, timezone.utc).isoformat().replace('+00:00', 'Z')
    item = {'session_id': session, 'date_updated': rated, 'meta': {'extra': {ml.META_KEY: key}}}
    with experiment._lock:
        experiment._ingest([item], rated_at + 1 if received_at is None else received_at)


def test_hires_for_the_waiting_slates():
    # 60 slates × 12 s ÷ 5 min = 2.4, so 3 raters; the 2 places from launch leave 1 to buy.
    api, experiment, clock = make()
    queue(experiment, 60)
    experiment._scale()
    assert api.added == [1]
    assert experiment.staffing['needed'] == 3


def test_places_not_yet_taken_count_as_raters():
    api, experiment, clock = make(FakeAPI(places=5))
    queue(experiment, 60)
    experiment._scale()
    experiment._scale()
    assert api.added == []


def test_a_purchase_whose_response_was_lost_is_not_repeated():
    api, experiment, clock = make()
    api.fail_add = 'lost'
    queue(experiment, 60)
    experiment._scale()
    experiment._scale()
    assert api.added == [1]


def test_running_out_of_credits_stops_buying():
    api, experiment, clock = make()
    api.fail_add = 402
    queue(experiment, 60)
    experiment._scale()
    api.fail_add = None
    experiment._scale()
    assert api.added == []
    assert 'credits' in experiment.staffing['stopped']


def test_caps_on_raters_at_once_and_in_total():
    api, experiment, clock = make(max_raters=5, max_concurrent_raters=8)
    queue(experiment, 1000)
    experiment._scale()
    assert experiment.staffing['needed'] == 8
    assert api.added == [3]  # Up to max_raters places in all.
    experiment._scale()
    assert api.added == [3]
    assert 'max_raters' in experiment.staffing['stopped']


def test_dry_run_buys_nothing():
    api, experiment, clock = make(dry_run=True)
    queue(experiment, 60)
    experiment._scale()
    assert api.added == []
    assert experiment.staffing['added'] == 1


def test_replaces_raters_whose_shift_is_about_to_end():
    api, experiment, clock = make()
    keys = queue(experiment, 53)
    answer(experiment, keys[0], 's1', T0, received_at=T0)
    answer(experiment, keys[1], 's1', T0 + 200, received_at=T0 + 200)
    clock.t = T0 + 210  # s1's 5-minute shift ends in 90 s, before a new rater could arrive.
    experiment._scale()
    # 51 waiting, less the slate s1 may hold: 50 × 12 s ÷ 5 min = 2 raters, and only the place
    # nobody has taken yet counts.
    assert experiment.staffing['have'] == 1
    assert api.added == [1]


def test_a_shift_is_taken_to_start_before_its_first_answer():
    # The shift clock starts when the session is created, up to a minute before the first
    # answer. 150 s after that answer, s1's 5-minute shift may have only 90 s left: too little
    # for a new rater to arrive, so s1 is replaced now.
    api, experiment, clock = make()
    keys = queue(experiment, 53)
    answer(experiment, keys[0], 's1', T0, received_at=T0)
    answer(experiment, keys[1], 's1', T0 + 140, received_at=T0 + 140)
    clock.t = T0 + 150
    experiment._scale()
    assert experiment.staffing['have'] == 1
    assert api.added == [1]


def test_stops_hiring_while_answers_have_stopped():
    api, experiment, clock = make(FakeAPI(places=1))
    keys = queue(experiment, 31)
    answer(experiment, keys[0], 's1', T0, received_at=T0)
    clock.t = T0 + 200  # s1 is still on shift, but nothing has been rated for over 3 minutes.
    experiment._scale()
    assert experiment.staffing['needed'] > experiment.staffing['have']
    assert api.added == []


def test_hires_again_once_shifts_end_during_a_stall():
    # The last rater's shift is over, so silence means nobody is there, not that raters are
    # stuck: keep recruiting.
    api, experiment, clock = make(FakeAPI(places=1))
    keys = queue(experiment, 31)
    answer(experiment, keys[0], 's1', T0, received_at=T0)
    api.finished = ['s1']
    clock.t = T0 + 400
    experiment._scale()
    assert api.added == [2]


def test_stops_when_the_answer_feed_has_failed():
    # A dead feed never takes answered slates out of the queue, so the queue would look like it
    # keeps growing and every check would buy more raters.
    api, experiment, clock = make()
    queue(experiment, 60)
    with experiment._lock:
        experiment._error = ml.Error('GET live-slates: HTTP 404: Not found', 404)
    experiment._scale()
    experiment._scale()
    assert api.added == []
    assert 'feed' in experiment._stopped


def test_stops_when_the_experiment_is_aborted():
    api, experiment, clock = make()
    api.status = 'aborted'
    queue(experiment, 60)
    experiment._scale()
    assert api.added == []
    assert experiment._stopped is not None


def test_time_per_slate_pools_raters_by_slate():
    # One rater takes 6 s a slate and the other 18 s, over the same 162 s. Together they rate
    # 36 slates in 324 rater-seconds: 9 s each. Averaging each rater's own mean would give 12.
    api, experiment, clock = make()
    keys = iter(queue(experiment, 500))
    with experiment._lock:
        experiment._last_short = T0 - 1000
    fast = [(t, 'fast') for t in range(18, 181, 6)]
    slow = [(t, 'slow') for t in range(18, 181, 18)]
    events = sorted(fast + slow)
    for t, session in events:
        answer(experiment, next(keys), session, T0 + t)
    with experiment._lock:
        assert len(experiment._gaps) == 36
        assert experiment._seconds_per_slate() == pytest.approx(9.0)


def test_time_spent_waiting_for_work_is_not_counted():
    api, experiment, clock = make()
    first = queue(experiment, 1)
    answer(experiment, first[0], 's1', T0 + 1)  # The queue is now empty, so s1 waits.
    clock.t = T0 + 55
    second = queue(experiment, 1)
    answer(experiment, second[0], 's1', T0 + 60)
    with experiment._lock:
        assert len(experiment._gaps) == 0
        assert experiment._seconds_per_slate() == 12.0  # Still the starting guess.


def test_starting_guess_until_enough_answers():
    api, experiment, clock = make(seconds_per_slate=30)
    keys = iter(queue(experiment, 100))
    with experiment._lock:
        experiment._last_short = T0 - 1000
    for i in range(10):
        answer(experiment, next(keys), 's1', T0 + 18 + 5 * i)
    with experiment._lock:
        assert experiment._seconds_per_slate() == 30


def test_launch_caps_raters_at_once_with_autoscale():
    api = FakeAPI()
    experiment = api.launch_live_experiment(
        'pairwise_image', name='n', question='q', rater_pool='b9orpkm', raters=2,
        shift_minutes=5, autoscale=ml.Autoscale(max_raters=50, max_concurrent_raters=12))
    assert api.created['job']['strategy'] == {'type': 'live', 'shift_minutes': 5,
                                              'concurrent_raters': 12}
    assert experiment._autoscale.max_raters == 50


def test_launch_rejects_conflicting_settings():
    api = FakeAPI()
    autoscale = ml.Autoscale(max_raters=10, max_concurrent_raters=5)
    common = dict(name='n', question='q', rater_pool='b', shift_minutes=5, autoscale=autoscale)
    with pytest.raises(ValueError):
        api.launch_live_experiment('pairwise_image', raters=2, concurrent_raters=5, **common)
    with pytest.raises(ValueError):
        api.launch_live_experiment('pairwise_image', raters=11, **common)
    with pytest.raises(ValueError):
        ml.Autoscale(max_raters=10, max_concurrent_raters=5, drain_minutes=0)


def test_logs_each_check(caplog):
    api, experiment, clock = make()
    queue(experiment, 60)
    with caplog.at_level(logging.INFO, logger='mabyduck_live'):
        experiment._scale()
    assert 'needs 3 raters' in caplog.text
