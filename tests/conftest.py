import pytest
from fakes import T0, Clock, FakeAPI

import mabyduck as ml


@pytest.fixture
def api():
    api = FakeAPI()
    yield api
    api.done.set()  # Releases feed requests the fake is holding.


@pytest.fixture
def experiment(api):
    """An experiment without autoscaling, closed at the end of the test."""
    experiment = ml.LiveExperiment(api, 'x1', 'j1', session_minutes=5)
    yield experiment
    api.gate.set()
    experiment.close()


@pytest.fixture
def make(api):
    """Makes autoscaled experiments run by a fake clock, launched at T0, and closes them."""
    made = []

    def make(sessions=2, session_minutes=5, **settings):
        api.num_sessions = sessions
        api.session_minutes = session_minutes
        # Built directly, so the experiment type's default never applies; 12 s is pairwise_image's.
        autoscale = ml.Autoscale(**{'max_sessions': 100, 'seconds_per_slate': 12, **settings})
        experiment = ml.LiveExperiment(api, 'x1', 'j1', autoscale=autoscale,
                                       session_minutes=session_minutes)
        made.append(experiment)
        clock = Clock()
        autoscaler = experiment._autoscaler
        with autoscaler._lock:
            autoscaler._clock = clock
            autoscaler._last_queue_low = T0
            autoscaler._last_add = T0
            autoscaler._last_feed_response = T0
        return api, experiment, clock

    yield make
    api.gate.set()
    for experiment in made:
        experiment.close()
