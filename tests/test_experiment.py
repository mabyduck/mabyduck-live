"""Pushing slates, reading answers from the feed, and closing, against a fake API."""

import base64
import threading

import pytest
from fakes import wait_for

import mabyduck_live as ml


def urls(n=0):
    """A slate of two URL stimuli, which need no files."""
    return ml.Slate('https://h/a.wav', 'https://h/b.wav', meta={'n': n})


def test_push_sends_each_slate_alone_with_its_files_inline(api, experiment, tmp_path):
    a, ref = tmp_path / 'a.wav', tmp_path / 'ref.wav'
    a.write_bytes(b'RIFFa')
    ref.write_bytes(b'RIFFr')
    futures = [experiment.push(ml.Slate(a, 'https://h/b.wav', reference=str(ref), meta={'n': n}))
               for n in range(3)]
    for future in futures:
        assert future.result(timeout=5) is None
    # Requests of many slates have overloaded the server.
    assert [len(body['slates']) for body in api.queued] == [1, 1, 1]
    slate = api.queued[0]['slates'][0]
    assert slate['stimuli'] == [
        {'data': base64.b64encode(b'RIFFa').decode(), 'filename': 'a.wav'}, 'https://h/b.wav']
    assert slate['reference'] == {'data': base64.b64encode(b'RIFFr').decode(),
                                  'filename': 'ref.wav'}
    assert set(slate['meta']) == {'n', ml.META_KEY}


def test_push_takes_one_slate_or_several(api, experiment):
    one = experiment.push(urls(0))
    assert one.result(timeout=5) is None
    several = experiment.push([urls(1), urls(2)])
    generated = experiment.push(urls(n) for n in (3, 4, 5))
    assert len(several) == 2 and len(generated) == 3
    for future in [*several, *generated]:
        assert future.result(timeout=5) is None
    assert sorted(body['slates'][0]['meta']['n'] for body in api.queued) == [0, 1, 2, 3, 4, 5]
    assert all(len(body['slates']) == 1 for body in api.queued)


def test_push_returns_before_uploads_finish_and_uploads_in_parallel(api, experiment):
    api.gate.clear()
    futures = [experiment.push(urls(n)) for n in range(6)]
    assert experiment.pending == 6
    assert not any(future.done() for future in futures)
    wait_for(lambda: api.peak >= 2)
    api.gate.set()
    for future in futures:
        future.result(timeout=5)
    assert len(api.queued) == 6


def test_a_slate_that_fails_to_upload_fails_its_future(api, experiment, monkeypatch, tmp_path):
    monkeypatch.setattr(ml, 'MAX_BACKLOG_BYTES', 4)
    path = tmp_path / 'a.wav'
    path.write_bytes(b'x' * 6)  # 8 bytes once base64-encoded.
    slate = ml.Slate(path, 'https://h/b.wav')
    api.fail_queue = ml.Error('Unsupported file extension.', 400)
    future = experiment.push(slate)
    error = future.exception(timeout=5)
    assert isinstance(error, ml.Error) and error.status == 400
    assert experiment.pending == 0
    # The failure's traceback must not keep the slate's encoded files in memory.
    encoded = base64.b64encode(b'x' * 6).decode()
    while error is not None:
        tb = error.__traceback__
        while tb is not None:
            assert encoded not in repr(tb.tb_frame.f_locals)
            tb = tb.tb_next
        error = error.__cause__ or error.__context__
    # Waits for good if the failed slate's bytes still count as waiting to upload.
    second = threading.Thread(target=experiment.push, args=(slate,), daemon=True)
    second.start()
    second.join(5)
    assert not second.is_alive()


def test_changing_config_or_meta_after_push_leaves_the_slate_as_pushed(api, experiment):
    config = {'question': 'Which is clearer?'}
    meta = {'pair': {'id': 1}}
    future = experiment.push(ml.Slate('https://h/a.wav', 'https://h/b.wav', config=config,
                                      meta=meta))
    config['question'] = 'Which is louder?'
    meta['pair']['id'] = 2
    future.result(timeout=5)
    # The fake keeps the request body it was given, so it would show a change to a shared dict.
    slate = api.queued[0]['slates'][0]
    assert slate['config'] == {'question': 'Which is clearer?'}
    assert slate['meta']['pair'] == {'id': 1}


def test_cancelling_a_push_before_it_uploads_withdraws_the_slate(api, experiment, tmp_path):
    path = tmp_path / 'a.wav'
    path.write_bytes(b'x' * 6)
    api.gate.clear()
    # 4 uploads run at once, so the fifth waits for one of them to finish.
    futures = [experiment.push(ml.Slate(path, 'https://h/b.wav')) for _ in range(5)]
    assert futures[4].cancel()
    assert experiment.pending == 4
    api.gate.set()
    for future in futures[:4]:
        future.result(timeout=5)
    assert len(api.queued) == 4
    assert experiment._backlog == 0


def test_meta_that_is_not_plain_json_raises_at_push(api, experiment):
    class Int64:
        """Stands in for a numpy integer, which JSON can't encode."""

    a, b = 'https://h/a.wav', 'https://h/b.wav'
    with pytest.raises(TypeError):
        experiment.push(ml.Slate(a, b, meta={'step': Int64()}))
    with pytest.raises(ValueError):
        experiment.push(ml.Slate(a, b, meta={'loss': float('nan')}))
    assert experiment.pending == 0
    assert api.queued == []


def test_push_waits_while_too_many_bytes_wait_to_upload(api, experiment, monkeypatch, tmp_path):
    monkeypatch.setattr(ml, 'MAX_BACKLOG_BYTES', 4)
    path = tmp_path / 'a.wav'
    path.write_bytes(b'x' * 6)  # 8 bytes once base64-encoded.
    slate = ml.Slate(path, 'https://h/b.wav')
    api.gate.clear()
    experiment.push(slate)  # Over the limit, but nothing else is waiting, so it goes through.
    second = threading.Thread(target=experiment.push, args=(slate,))
    second.start()
    second.join(0.2)
    assert second.is_alive()
    api.gate.set()
    second.join(5)
    assert not second.is_alive()
    wait_for(lambda: len(api.queued) == 2)


def test_a_push_from_a_done_callback_never_waits(api, experiment, monkeypatch, tmp_path):
    # The callback runs in an upload thread, so waiting there for uploads could stall them all.
    monkeypatch.setattr(ml, 'MAX_BACKLOG_BYTES', 4)
    path = tmp_path / 'a.wav'
    path.write_bytes(b'x' * 6)  # 8 bytes once base64-encoded.
    slate = ml.Slate(path, 'https://h/b.wav')
    go, pushed = threading.Event(), threading.Event()
    request = api.request

    def hold_the_first(method, path, *, body=None, **kwargs):
        if body is not None and body['slates'][0]['meta'].get('n') == 'first':
            assert go.wait(5)
            return None
        return request(method, path, body=body, **kwargs)

    monkeypatch.setattr(api, 'request', hold_the_first)
    api.gate.clear()
    first = experiment.push(ml.Slate('https://h/a.wav', 'https://h/b.wav', meta={'n': 'first'}))
    first.add_done_callback(lambda future: (experiment.push(slate), pushed.set()))
    experiment.push(slate)  # Holds the bytes waiting to upload over the limit.
    go.set()
    assert pushed.wait(5)
    api.gate.set()
    wait_for(lambda: len(api.queued) == 2)


def test_interrupting_close_withdraws_slates_not_yet_uploading(api, experiment):
    api.gate.clear()
    futures = [experiment.push(urls(n)) for n in range(6)]
    wait_for(lambda: api.in_flight == 4)
    shutdown = experiment._uploads.shutdown

    def interrupted(wait=True, **kwargs):
        if wait:
            raise KeyboardInterrupt  # Ctrl-C while close() waits for the uploads.
        shutdown(wait=wait, **kwargs)

    experiment._uploads.shutdown = interrupted
    with pytest.raises(KeyboardInterrupt):
        experiment.close()
    del experiment._uploads.shutdown
    assert sum(future.cancelled() for future in futures) == 2
    assert experiment.pending == 4


def test_poll_returns_each_answer_once_then_the_feed_error(api, experiment, monkeypatch):
    monkeypatch.setattr(ml, 'FEED_INTERVAL', 0)
    futures = [experiment.push(urls(n)) for n in range(3)]
    for future in futures:
        future.result(timeout=5)
    key = {body['slates'][0]['meta']['n']: body['slates'][0]['meta'][ml.META_KEY]
           for body in api.queued}

    def rated(n):
        return {'session_id': 's1', 'date_updated': '2026-11-04T12:00:00Z',
                'meta': {'extra': {'n': n, ml.META_KEY: key[n]}}}

    api.feed = [
        {'results': [rated(0)], 'cursor': 'c1'},
        ml.Error('Bad gateway', 502),
        # Slate 0 again: an upload that was retried after going through queued it twice.
        {'results': [rated(1), rated(0)], 'cursor': 'c2'},
        ml.Error('Invalid API key.', 400),
    ]
    wait_for(lambda: experiment._error is not None)
    assert api.since == [None, 'c1', 'c1', 'c2']
    assert [answer['meta']['extra'] for answer in experiment.poll()] == [{'n': 0}, {'n': 1}]
    assert experiment.cursor == 'c2'
    assert experiment.pending == 1
    with pytest.raises(ml.Error, match='Invalid API key'):
        experiment.poll()


def test_a_slate_stays_pending_until_poll_returns_its_answer(api, experiment, monkeypatch):
    # A loop that runs while slates are pending would otherwise end before taking the last
    # answers.
    monkeypatch.setattr(ml, 'FEED_INTERVAL', 0)
    experiment.push(urls()).result(timeout=5)
    key = api.queued[0]['slates'][0]['meta'][ml.META_KEY]
    api.feed = [{'results': [{'meta': {'extra': {'n': 0, ml.META_KEY: key}}}], 'cursor': 'c1'}]
    wait_for(lambda: experiment._fetched == 'c1')
    assert experiment.pending == 1
    assert len(experiment.poll()) == 1
    assert experiment.pending == 0


def test_poll_raises_once_the_experiment_is_aborted(api, monkeypatch):
    # Raters mid-session keep rating after an abort, so the feed is read until their sessions have
    # ended, here at once.
    monkeypatch.setattr(ml, 'FEED_INTERVAL', 0)
    monkeypatch.setattr(ml, 'STATUS_INTERVAL', 0)
    api.status = 'aborted'
    api.session_minutes = 0
    api.feed = [{'results': [{'meta': {'extra': {'n': 0}}}], 'cursor': 'c1'}]
    with ml.LiveExperiment(api, 'x1', 'j1') as experiment:
        wait_for(lambda: experiment._error is not None)
        assert len(experiment.poll()) == 1
        with pytest.raises(ml.Error, match='aborted'):
            experiment.poll()


def test_poll_raises_once_the_experiment_is_in_error(api, monkeypatch):
    monkeypatch.setattr(ml, 'STATUS_INTERVAL', 0)
    api.status = 'error'
    with ml.LiveExperiment(api, 'x1', 'j1') as experiment:
        wait_for(lambda: experiment._error is not None)
        with pytest.raises(ml.Error, match='status is error'):
            experiment.poll()


def test_a_bad_answer_time_keeps_the_feed_and_other_failures_raise_error(make, monkeypatch):
    monkeypatch.setattr(ml, 'FEED_INTERVAL', 0)
    api, experiment, clock = make()

    def rated(n, when):
        return {'session_id': 's1', 'date_updated': when, 'meta': {'extra': {'n': n}}}

    api.feed = [
        {'results': [rated(0, 'garbage')], 'cursor': 'c1'},
        {'results': [rated(1, '2026-11-04T12:00:00Z')], 'cursor': 'c2'},
        {'cursor': 'c3'},  # A reply without results.
    ]
    wait_for(lambda: experiment._error is not None)
    assert [answer['meta']['extra'] for answer in experiment.poll()] == [{'n': 0}, {'n': 1}]
    with pytest.raises(ml.Error):
        experiment.poll()


def test_close_stops_the_threads_and_refuses_pushes(api):
    autoscale = ml.Autoscale(max_sessions=10, seconds_per_slate=12)  # Launching would set it.
    experiment = ml.LiveExperiment(api, 'x1', 'j1', autoscale=autoscale, session_minutes=5)
    experiment.push(urls()).result(timeout=5)
    experiment.close()
    experiment._scaler.join(5)
    assert not experiment._scaler.is_alive()
    api.done.set()  # Returns the feed request the fake is holding.
    experiment._reader.join(5)
    assert not experiment._reader.is_alive()
    with pytest.raises(RuntimeError):
        experiment.push(urls())
    assert experiment.pending == 1  # Pushed before closing, and not yet answered.
