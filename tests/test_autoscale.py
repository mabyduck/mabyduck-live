"""Autoscaling against a fake API, driving the staffing check and the feed by hand."""

import itertools
import threading
from datetime import datetime, timezone

import pytest
from fakes import T0, wait_for

import mabyduck as ml

_KEYS = itertools.count()


def queue(experiment, n):
    """Puts n slates in the queue, as if pushed and uploaded."""
    keys = [f'k{next(_KEYS)}' for _ in range(n)]
    for key in keys:
        experiment._autoscaler.slate_queued(key)
    return keys


def answer(experiment, key, session, rated_at, received_at=None):
    """Delivers one answer through the feed, a second after the rating unless told otherwise."""
    rated = datetime.fromtimestamp(rated_at, timezone.utc).isoformat().replace('+00:00', 'Z')
    item = {'session_id': session, 'date_updated': rated,
            'meta': {'extra': {ml.experiment.META_KEY: key}}}
    clock = experiment._autoscaler._clock
    now, clock.t = clock.t, rated_at + 1 if received_at is None else received_at
    with experiment._lock:
        experiment._ingest([item])
    clock.t = now


def advance(experiment, clock, t):
    """Moves the clock to t, with the answer feed responding until then."""
    clock.t = t
    experiment._autoscaler.feed_responded([], [])


def test_hires_for_the_waiting_slates(make):
    # 60 slates × 12 s ÷ 5 min = 2.4, so 3 raters; the 2 sessions from launch leave 1 to buy.
    api, experiment, clock = make()
    queue(experiment, 60)
    experiment._autoscaler.check()
    assert api.added == [1]
    assert experiment.staffing['needed'] == 3
    assert experiment.staffing['added'] == 1


def test_only_uploaded_slates_are_waiting(make):
    # Uploads that end up failing would otherwise buy sessions for an empty queue.
    api, experiment, clock = make()
    api.gate.clear()
    futures = [experiment.push(ml.Slate('https://h/a.wav', 'https://h/b.wav')) for _ in range(60)]
    experiment._autoscaler.check()
    assert experiment.staffing['waiting'] == 0
    api.gate.set()
    for future in futures:
        future.result(timeout=5)
    experiment._autoscaler.check()
    assert experiment.staffing['waiting'] == 60
    assert api.added == [1]  # 60 slates × 12 s ÷ 5 min = 3 raters, less the 2 sessions.


def test_untaken_sessions_count_as_raters(make):
    api, experiment, clock = make(sessions=5)
    queue(experiment, 60)
    experiment._autoscaler.check()
    experiment._autoscaler.check()
    assert api.added == []


def test_a_purchase_whose_response_was_lost_is_not_repeated(make):
    api, experiment, clock = make()
    api.fail_add = 'lost'
    queue(experiment, 60)
    experiment._autoscaler.check()
    experiment._autoscaler.check()
    assert api.added == [1]


def test_a_purchase_that_fails_otherwise_is_tried_again_at_the_next_check(make):
    # Only 400 and 402 stop buying for good; other failures neither stop nor hold it.
    api, experiment, clock = make()
    api.fail_add = 403
    queue(experiment, 60)
    experiment._autoscaler.check()
    api.fail_add = None
    experiment._autoscaler.check()
    assert api.added == [1]
    assert experiment.staffing['held'] is None


def test_close_waits_for_a_purchase_in_flight(make, monkeypatch):
    # Once close() returns, no purchase can still be going through.
    monkeypatch.setattr(ml.autoscale, 'SCALE_INTERVAL', 0.01)
    api, experiment, clock = make()
    buying, release = threading.Event(), threading.Event()
    request = api.request

    def add_slowly(method, path, **kwargs):
        if path.endswith('/add-sessions/'):
            buying.set()
            assert release.wait(5)
        return request(method, path, **kwargs)

    monkeypatch.setattr(api, 'request', add_slowly)
    queue(experiment, 60)
    assert buying.wait(5)
    closer = threading.Thread(target=experiment.close)
    closer.start()
    closer.join(0.2)
    assert closer.is_alive()
    release.set()
    closer.join(5)
    assert not closer.is_alive()
    assert api.added == [1]


def test_close_while_the_price_is_fetched_buys_nothing(make, monkeypatch):
    api, experiment, clock = make()
    pricing, release = threading.Event(), threading.Event()
    request = api.request

    def price_slowly(method, path, **kwargs):
        if path.endswith('/costs/'):
            pricing.set()
            assert release.wait(5)
        return request(method, path, **kwargs)

    monkeypatch.setattr(api, 'request', price_slowly)
    queue(experiment, 60)
    checker = threading.Thread(target=experiment._autoscaler.check)
    checker.start()
    assert pricing.wait(5)
    experiment._autoscaler._done.set()  # As close() does first.
    release.set()
    checker.join(5)
    assert api.added == []
    assert experiment.staffing['added'] == 0


def test_stops_buying_once_the_program_is_ending(make, monkeypatch):
    # A program that ends without close() waits for its queued uploads, but buys nothing more.
    monkeypatch.setattr(ml.autoscale, '_EXITING', threading.Event())
    api, experiment, clock = make()
    queue(experiment, 60)
    ml.autoscale._EXITING.set()
    experiment._autoscaler.check()
    assert api.added == []


def test_running_out_of_credits_stops_buying(make):
    api, experiment, clock = make()
    api.fail_add = 402
    queue(experiment, 60)
    experiment._autoscaler.check()
    assert experiment.staffing['added'] == 0
    api.fail_add = None
    experiment._autoscaler.check()
    assert api.added == []
    assert 'credits' in experiment.staffing['stopped']


def test_a_refused_purchase_stops_buying(make):
    # An experiment aborted once every session was taken reports 'closed' or 'complete', not
    # 'aborted', and the API refuses to add sessions to it.
    api, experiment, clock = make()
    api.fail_add = 400
    queue(experiment, 60)
    experiment._autoscaler.check()
    api.fail_add = None
    experiment._autoscaler.check()
    assert api.added == []
    assert 'refused' in experiment.staffing['stopped']


def test_no_limit_on_raters_at_once_below_max_sessions(make, monkeypatch):
    # 1000 slates × 12 s ÷ 5 min = 40 raters, whose sessions the client buys at most 10 a check.
    monkeypatch.setattr(ml.autoscale, 'MAX_UNTAKEN', 1000)
    api, experiment, clock = make(max_sessions=60)
    queue(experiment, 1000)
    experiment._autoscaler.check()
    assert experiment.staffing['needed'] == 40
    assert api.added == [10]


def test_at_most_10_untaken_sessions_by_default(make):
    api, experiment, clock = make()
    queue(experiment, 1000)  # 40 raters needed.
    experiment._autoscaler.check()
    assert api.added == [8]  # The 2 launch sessions are untaken too.


def test_untaken_sessions_are_capped(make, monkeypatch):
    monkeypatch.setattr(ml.autoscale, 'MAX_UNTAKEN', 3)
    api, experiment, clock = make()
    keys = queue(experiment, 300)  # 300 × 12 s ÷ 5 min = 12 raters needed.
    experiment._autoscaler.check()
    assert api.added == [1]  # The 2 launch sessions are untaken, so 1 more fits.
    experiment._autoscaler.check()
    assert api.added == [1]
    answer(experiment, keys[0], 's1', T0 + 30)  # A rater takes a session.
    experiment._autoscaler.check()
    assert api.added == [1, 1]
    assert experiment.staffing['untaken'] == 2  # Counted before this check's purchase.


def test_stops_at_max_sessions(make):
    api, experiment, clock = make(max_sessions=5)
    queue(experiment, 1000)
    experiment._autoscaler.check()
    assert api.added == [3]  # Up to max_sessions sessions in all.
    experiment._autoscaler.check()
    assert api.added == [3]
    assert 'max_sessions' in experiment.staffing['stopped']


def test_replaces_raters_whose_session_is_about_to_end(make):
    api, experiment, clock = make()
    keys = queue(experiment, 53)
    answer(experiment, keys[0], 's1', T0, received_at=T0)
    answer(experiment, keys[1], 's1', T0 + 200, received_at=T0 + 200)
    # s1's 5-minute session, counted from a minute before its first answer, ends in 30 s.
    advance(experiment, clock, T0 + 210)
    experiment._autoscaler.check()
    # s1 may hold 2 of the 51 queued slates, which leaves 49 waiting: 49 × 12 s ÷ 5 min = 2
    # raters. s1's session is about to end, so the untaken launch session is the only one counted.
    assert experiment.staffing['waiting'] == 49
    assert experiment.staffing['covered'] == 1
    assert api.added == [1]


def test_a_session_is_taken_to_start_before_its_first_answer(make):
    # The session clock starts when the session is created, up to a minute before the first
    # answer. 150 s after that answer, s1's 5-minute session may have only 90 s left: too little
    # for a new rater to arrive, so s1 is replaced now.
    api, experiment, clock = make()
    keys = queue(experiment, 53)
    answer(experiment, keys[0], 's1', T0, received_at=T0)
    answer(experiment, keys[1], 's1', T0 + 140, received_at=T0 + 140)
    advance(experiment, clock, T0 + 150)
    experiment._autoscaler.check()
    assert experiment.staffing['covered'] == 1
    assert api.added == [1]


def test_replaces_raters_as_early_as_new_ones_took_to_arrive(make):
    # Three sessions from launch at T0, whose raters started 4 minutes later and rate a slate every
    # 12 s. At T0 + 640 s their 10-minute sessions have 200 s left: longer than the 2-minute
    # default lead, but shorter than the 4 minutes replacements took, so all three are replaced
    # now.
    api, experiment, clock = make(sessions=3, session_minutes=10)
    experiment._autoscaler.check()
    keys = iter(queue(experiment, 159))
    for t in range(300, 625, 12):  # 28 slates each, the last at T0 + 624.
        for session in ['s1', 's2', 's3']:
            answer(experiment, next(keys), session, T0 + t, received_at=T0 + t)
    advance(experiment, clock, T0 + 640)
    experiment._autoscaler.check()
    assert experiment.staffing['lead_seconds'] == 240
    # 75 waiting less the 6 slates raters may hold: 69 × 12 s ÷ 5 min = 3 raters, none staying.
    assert experiment.staffing['waiting'] == 69
    assert experiment.staffing['covered'] == 0
    assert api.added == [3]


def test_replaces_raters_as_early_as_bought_sessions_took_to_fill(make):
    # The launch sessions fill at once; sessions bought at t1 fill 200 s later, so 3 of the 5
    # waits are 200 s.
    api, experiment, clock = make(session_minutes=10)
    keys = iter(queue(experiment, 1000))
    for session in ['s1', 's2']:
        answer(experiment, next(keys), session, T0 + 60, received_at=T0 + 60)
    t1 = T0 + 120
    advance(experiment, clock, t1)
    experiment._autoscaler.check()  # Buys sessions at t1.
    assert api.added
    for session in ['s3', 's4', 's5']:
        answer(experiment, next(keys), session, t1 + 260, received_at=t1 + 260)
    advance(experiment, clock, t1 + 300)
    experiment._autoscaler.check()
    assert experiment.staffing['lead_seconds'] == 200


def test_lead_is_at_most_half_a_session(make):
    # With 10-minute sessions, raters took 8 minutes to arrive. Replacing them 8 minutes early
    # would count nearly every rater as leaving, so the lead stops at 5 minutes.
    api, experiment, clock = make(sessions=3, session_minutes=10)
    experiment._autoscaler.check()
    keys = queue(experiment, 3)
    for i, session in enumerate(['s1', 's2', 's3']):
        answer(experiment, keys[i], session, T0 + 540, received_at=T0 + 540)
    with experiment._autoscaler._lock:
        assert experiment._autoscaler._lead_seconds() == 300


def test_stops_hiring_while_answers_have_stopped(make):
    api, experiment, clock = make(sessions=1)
    keys = queue(experiment, 31)
    answer(experiment, keys[0], 's1', T0, received_at=T0)
    advance(experiment, clock, T0 + 200)  # s1 is mid-session, but nothing rated for 3 minutes.
    experiment._autoscaler.check()
    assert experiment.staffing['needed'] > experiment.staffing['covered']
    assert api.added == []
    assert 'no answer has arrived' in experiment.staffing['held']


def test_slates_pushed_after_an_idle_spell_are_not_a_stall(make):
    # Two raters empty the queue, then wait 4 minutes for the next batch: the silence before it
    # arrived is not a stall.
    api, experiment, clock = make(session_minutes=10)
    keys = queue(experiment, 10)
    for i, key in enumerate(keys):
        answer(experiment, key, f's{i % 2}', T0 + 10 * (i + 1))
    clock.t = T0 + 340
    queue(experiment, 200)
    advance(experiment, clock, T0 + 370)
    experiment._autoscaler.check()
    # The 4 gaps of 20 s measured before the queue ran short, averaged with the 12 s default
    # counted as 5, give (5 × 12 + 4 × 20) ÷ 9 = 15.6 s a slate. 200 × 15.6 s ÷ 5 min = 10.4, so
    # 11 raters, less the 2 mid-session.
    assert experiment.staffing['seconds_per_slate'] == pytest.approx(140 / 9)
    assert api.added == [9]


def test_hires_again_once_sessions_end_during_a_stall(make):
    # The last rater's session is over, so silence means nobody is there, not that raters are
    # stuck: keep recruiting.
    api, experiment, clock = make(sessions=1)
    keys = queue(experiment, 31)
    answer(experiment, keys[0], 's1', T0, received_at=T0)
    api.finished = ['s1']
    advance(experiment, clock, T0 + 400)
    experiment._autoscaler.check()
    assert api.added == [2]


def test_holds_while_the_answer_feed_is_silent(make):
    # As above, but the feed has not responded since T0: the sessions that ended may have been
    # rated through, so new sessions would be bought blind. The feed's next response lifts the
    # hold.
    api, experiment, clock = make(sessions=1)
    keys = queue(experiment, 31)
    answer(experiment, keys[0], 's1', T0, received_at=T0)
    api.finished = ['s1']
    clock.t = T0 + 400
    experiment._autoscaler.check()
    assert api.added == []
    assert 'feed' in experiment.staffing['held']
    api.feed = [{'results': [], 'cursor': 'c1'}]
    wait_for(lambda: experiment._fetched == 'c1')
    experiment._autoscaler.check()
    assert api.added == [2]


def test_holds_while_the_experiment_is_paused(make):
    api, experiment, clock = make()
    api.status = 'paused'
    queue(experiment, 60)
    experiment._autoscaler.check()
    assert api.added == []
    assert experiment.staffing['held'] == 'the experiment is paused'
    assert experiment.staffing['stopped'] is None
    api.status = 'active'
    experiment._autoscaler.check()
    assert api.added == [1]


def test_holds_while_no_rater_arrives_until_a_first_answer(make):
    # Nobody has answered 10 minutes after slates began waiting: the experiment may be waiting
    # for approval, and sessions bought now would all open at once later.
    api, experiment, clock = make()
    keys = queue(experiment, 60)
    advance(experiment, clock, T0 + 300)
    experiment._autoscaler.check()
    assert api.added == [1]  # Still buying 5 minutes in.
    advance(experiment, clock, T0 + 660)
    queue(experiment, 200)
    experiment._autoscaler.check()
    assert api.added == [1]
    assert 'no answer has arrived' in experiment.staffing['held']
    answer(experiment, keys[0], 's1', T0 + 665)
    advance(experiment, clock, T0 + 670)
    experiment._autoscaler.check()
    # 259 waiting less the 2 slates s1 may hold: 257 × 12 s ÷ 5 min = 11 raters; 3 sessions.
    assert experiment.staffing['waiting'] == 257
    assert api.added == [1, 8]


def test_late_first_push_is_not_held(make):
    # The 10 minutes count from when slates began waiting, so slates first pushed long after
    # launch still get raters.
    api, experiment, clock = make()
    advance(experiment, clock, T0 + 700)
    queue(experiment, 60)
    advance(experiment, clock, T0 + 800)
    experiment._autoscaler.check()
    assert api.added == [1]  # 60 slates × 12 s ÷ 5 min = 3 raters, less the 2 sessions.
    assert experiment.staffing['held'] is None


def test_stops_when_the_answer_feed_has_failed(make):
    # A dead feed never takes answered slates out of the queue, so the queue would look like it
    # keeps growing and every check would buy more sessions.
    api, experiment, clock = make()
    queue(experiment, 60)
    experiment._end_feed(ml.Error('GET live-slates: HTTP 404: Not found', 404))
    experiment._autoscaler.check()
    experiment._autoscaler.check()
    assert api.added == []
    assert 'feed' in experiment.staffing['stopped']


def test_stops_when_the_experiment_is_aborted(make):
    api, experiment, clock = make()
    queue(experiment, 60)
    experiment._autoscaler.check()
    api.status = 'aborted'
    queue(experiment, 200)
    experiment._autoscaler.check()
    assert api.added == [1]
    assert 'aborted' in experiment.staffing['stopped']


def test_abort_aborts_the_job_and_stops_adding_sessions(make):
    api, experiment, clock = make()
    queue(experiment, 200)
    experiment.abort()
    experiment._autoscaler.check()
    assert api.aborts == 1
    assert api.added == []
    assert 'abort()' in experiment.staffing['stopped']


def test_keeps_buying_once_every_session_is_taken(make):
    # Pools outside Prolific report 'closed' once every session is taken, which is when more are
    # needed.
    api, experiment, clock = make()
    api.status = 'closed'
    queue(experiment, 60)
    experiment._autoscaler.check()
    assert api.added == [1]


def test_time_per_slate_pools_raters_by_slate(make):
    # One rater takes 6 s a slate and the other 18 s, over the same 162 s. Together they rate
    # 36 slates in 324 rater-seconds: 9 s each. Averaging each rater's own mean would give 12.
    # The 12 s default counts as 5 more slates: (5 × 12 + 324) ÷ 41.
    api, experiment, clock = make()
    keys = iter(queue(experiment, 500))
    with experiment._autoscaler._lock:
        experiment._autoscaler._last_queue_low = T0 - 1000
    fast = [(t, 'fast') for t in range(18, 181, 6)]
    slow = [(t, 'slow') for t in range(18, 181, 18)]
    for t, session in sorted(fast + slow):
        answer(experiment, next(keys), session, T0 + t)
    with experiment._autoscaler._lock:
        assert len(experiment._autoscaler._gaps) == 36
        assert experiment._autoscaler._seconds_per_slate() == pytest.approx(384 / 41)


def test_time_spent_waiting_for_work_is_not_counted(make):
    api, experiment, clock = make()
    first = queue(experiment, 1)
    answer(experiment, first[0], 's1', T0 + 1)  # The queue is now empty, so s1 waits.
    clock.t = T0 + 55
    second = queue(experiment, 1)
    answer(experiment, second[0], 's1', T0 + 60)
    with experiment._autoscaler._lock:
        assert len(experiment._autoscaler._gaps) == 0
        assert experiment._autoscaler._seconds_per_slate() == 12.0  # Still the starting guess.


def test_measured_times_take_over_from_the_starting_guess_gradually(make):
    # The 30 s guess counts as 5 measured gaps: 5 gaps of 10 s pull it halfway, to 20 s.
    api, experiment, clock = make(seconds_per_slate=30)
    keys = iter(queue(experiment, 100))
    with experiment._autoscaler._lock:
        experiment._autoscaler._last_queue_low = T0 - 1000
    answer(experiment, next(keys), 's1', T0 + 18)
    with experiment._autoscaler._lock:
        assert experiment._autoscaler._seconds_per_slate() == 30  # One answer measures no gap yet.
    for i in range(1, 6):
        answer(experiment, next(keys), 's1', T0 + 18 + 10 * i)
    with experiment._autoscaler._lock:
        assert len(experiment._autoscaler._gaps) == 5
        assert experiment._autoscaler._seconds_per_slate() == 20.0
