"""Client.request's retry rules, launching, and how slates name and upload their files."""

import base64
from pathlib import Path

import pytest
import requests

import mabyduck as ml


def response(status, content=b'', headers=None):
    r = requests.Response()
    r.status_code = status
    r._content = content
    r.headers.update(headers or {})
    return r


class Transport:
    """Stands in for the HTTP connection: returns, or raises, each scripted reply in turn."""

    def __init__(self):
        self.replies = []
        self.calls = []

    def __call__(self, method, url, **kwargs):
        self.calls.append(method)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
def transport():
    return Transport()


@pytest.fixture
def sleeps(monkeypatch):
    sleeps = []
    monkeypatch.setattr(ml.client.time, 'sleep', sleeps.append)
    return sleeps


@pytest.fixture
def client(transport, monkeypatch):
    client = ml.Client(api_key='k', project_id='p', base_url='http://test')
    monkeypatch.setattr(client._http, 'request', transport)
    return client


def test_a_post_whose_connection_drops_is_sent_once(client, transport, sleeps):
    # The API may have acted on it, so sending it again could, say, buy sessions twice.
    transport.replies = [requests.ConnectionError('reset')] * 10
    with pytest.raises(ml.Error) as raised:
        client.request('POST', '/x/', body={})
    assert raised.value.status is None
    assert transport.calls == ['POST']


def test_a_get_retries_a_server_error(client, transport, sleeps):
    transport.replies = [response(502), response(200, b'{"a": 1}')]
    assert client.request('GET', '/x/') == {'a': 1}
    assert len(transport.calls) == 2


def test_a_rate_limit_is_retried_even_for_a_post(client, transport, sleeps):
    transport.replies = [response(429, headers={'Retry-After': '3'}), response(201)]
    assert client.request('POST', '/x/', body={}) is None
    assert len(transport.calls) == 2
    assert 3 <= sleeps[0] < 4


def test_a_success_that_is_not_json_is_retried(client, transport, sleeps):
    # A proxy's maintenance page can come back with status 200.
    transport.replies = [response(200, b'<html>Back soon</html>'), response(200, b'[1, 2]')]
    assert client.request('GET', '/x/') == [1, 2]


def test_a_launch_left_as_a_draft_raises(api, monkeypatch):
    # Out of credits: the API creates the experiment, then leaves it a draft.
    monkeypatch.setattr(ml.client.time, 'sleep', lambda seconds: None)
    api.statuses = ['pending', 'draft']
    with pytest.raises(ml.Error, match='did not launch'):
        api.launch_live_experiment('pairwise_audio', name='n', question='q', rater_pool='p',
                                   session_minutes=10, sessions=2)


def test_a_launch_whose_response_was_lost_warns_it_may_exist(client, transport, sleeps):
    # The API may have created the experiment, which then launches and bills without another
    # request, so retrying the launch could pay for two.
    transport.replies = [requests.ConnectionError('reset')]
    with pytest.raises(ml.Error, match='may have been created'):
        client.launch_live_experiment('pairwise_audio', name='n', question='q', rater_pool='p',
                                      session_minutes=10, sessions=2)
    assert transport.calls == ['POST']


def test_launch_with_autoscale_opens_two_sessions_and_allows_the_budget_at_once(api):
    with api.launch_live_experiment(
            'pairwise_audio', name='n', question='q', rater_pool='p', session_minutes=5,
            autoscale=ml.Autoscale(max_sessions=50)) as experiment:
        assert experiment._autoscaler.settings.max_sessions == 50
    assert api.created['job']['num_sessions'] == 2
    assert api.created['job']['strategy'] == {'type': 'live', 'shift_minutes': 5,
                                              'concurrent_raters': 50}
    # The API refuses an explicit null for several fields.
    assert None not in api.created['job'].values()
    assert None not in api.created['experiment'].values()
    with api.launch_live_experiment(
            'pairwise_audio', name='n', question='q', rater_pool='p', session_minutes=5,
            autoscale=ml.Autoscale(max_sessions=500)):
        pass
    assert api.created['job']['strategy']['concurrent_raters'] == 100


def test_launch_assumes_the_experiment_type_s_time_per_slate_unless_given(api):
    common = dict(name='n', question='q', rater_pool='p', session_minutes=5)
    cases = [('pairwise_audio', None, 30), ('mushra', None, 79),
             ('inpainting_image', None, 20), ('pairwise_audio', 45, 45)]
    for kind, given, expected in cases:
        autoscale = ml.Autoscale(max_sessions=10, seconds_per_slate=given)
        with api.launch_live_experiment(kind, autoscale=autoscale, **common) as experiment:
            assert experiment._autoscaler.settings.seconds_per_slate == expected


def test_launch_rejects_conflicting_settings(api):
    autoscale = ml.Autoscale(max_sessions=10)
    common = dict(name='n', question='q', rater_pool='p', session_minutes=5)
    with pytest.raises(ValueError):
        api.launch_live_experiment('pairwise_audio', concurrent_raters=5, autoscale=autoscale,
                                   **common)
    with pytest.raises(ValueError):
        api.launch_live_experiment('pairwise_audio', sessions=11, autoscale=autoscale, **common)
    with pytest.raises(ValueError):
        api.launch_live_experiment('pairwise_audio', **common)  # No sessions, no autoscale.
    with pytest.raises(ValueError):
        ml.Autoscale(max_sessions=10, drain_minutes=0)
    with pytest.raises(ValueError):
        ml.Autoscale(max_sessions=10, seconds_per_slate=0)


def test_paths_are_uploaded_and_urls_pass_through(tmp_path):
    path = tmp_path / 'a.wav'
    path.write_bytes(b'RIFF')
    upload = {'data': base64.b64encode(b'RIFF').decode(), 'filename': 'a.wav'}
    assert ml.experiment._upload(str(path)) == upload
    assert ml.experiment._upload(path) == upload
    assert ml.experiment._upload('https://h/x.wav') == 'https://h/x.wav'
    with pytest.raises(FileNotFoundError):
        ml.experiment._upload('C:\\x.wav')  # A drive letter is not a URL scheme.


def test_stimuli_with_the_same_name_are_refused():
    with pytest.raises(ValueError):
        ml.Slate('model_a/utt1.wav', 'model_b/utt1.wav')
    with pytest.raises(ValueError):
        ml.Slate(Path('a/utt1.wav'), 'https://h/b/utt1.mp3?v=2')
    ml.Slate('a/utt1.wav', 'https://h/utt2.wav')


def test_launch_files_the_config_under_the_type_s_name(api):
    common = dict(name='n', question='q', rater_pool='p', sessions=2)
    cases = [('pairwise_image', 'pairwiseImage'), ('mushra', 'mushra'),
             ('multi_acr_video', 'multiAcrVideo')]
    for kind, key in cases:
        with api.launch_live_experiment(kind, config={'allowTie': False}, **common):
            pass
        assert api.created['experiment']['config'] == {key: {'allowTie': False}}
    with api.launch_live_experiment('pairwise_image', **common):
        pass
    assert 'config' not in api.created['experiment']


def test_launch_without_a_pool_uses_the_top_crowd_pool_for_its_type_and_language(api):
    with api.launch_live_experiment('pairwise_video', name='n', question='q', sessions=2,
                                    language='fr'):
        pass
    assert api.pool_queries == [{'scope': 'available', 'type': 'crowd',
                                 'experiment_type': 'pairwise_video', 'language': 'fr'}]
    assert api.created['job']['rater_pool_id'] == 'top'


def test_the_default_pool_is_for_english_unless_a_language_is_given(api):
    assert api.default_rater_pool('acr_image') == 'top'
    assert api.pool_queries[0]['language'] == 'en'


def test_launch_with_a_pool_does_not_look_one_up(api):
    with api.launch_live_experiment('pairwise_audio', name='n', question='q', rater_pool='mine',
                                    sessions=2):
        pass
    assert api.pool_queries == []
    assert api.created['job']['rater_pool_id'] == 'mine'


def test_launch_without_a_pool_fails_before_creating_anything_if_none_fits(api):
    api.pools = []
    with pytest.raises(ml.Error, match='no crowd rater pool'):
        api.launch_live_experiment('pairwise_audio', name='n', question='q', sessions=2)
    assert api.created is None
