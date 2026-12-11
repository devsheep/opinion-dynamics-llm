"""Verifiche aggiuntive dei parametri e integrazione della dinamica reale."""
from random import Random
from fractions import Fraction
from statistics import mean, pvariance
import pytest
from opinion_dynamics.classical.deffuant import DeffuantOpinionModel, DeffuantDynamics
from opinion_dynamics.core.domain import StateSnapshot, Topology, UpdateBatch
from opinion_dynamics.classical.scheduler import Scheduler
from opinion_dynamics.classical.observations import ObservationRule, ObservationPolicy, StatsCollector
from opinion_dynamics.classical.events import EventCollector
from opinion_dynamics.classical.verification import verify_completed_run


@pytest.mark.parametrize('epsilon,mu', [(-.1,.25),(1.1,.25),(float('nan'),.25),(.5,0),(.5,.51),(.5,float('inf')),(True,.25),(.5,True)])
def test_invalid_parameters(epsilon, mu):
    with pytest.raises((TypeError, ValueError)):
        DeffuantOpinionModel(epsilon, mu)


def test_zero_confidence():
    state = StateSnapshot({10:.25,20:.75})
    result = DeffuantOpinionModel(0,.5).compute_updates(UpdateBatch([10,20]),state,Topology([10,20]))
    assert result.updates == state.opinions
    assert result.exposures == {10:[20],20:[10]}


def test_end_to_end(tmp_path):
    initial = {10:.125,20:.375,30:.625,40:.875}
    policy = ObservationPolicy([ObservationRule('mean',every=1),ObservationRule('variance',every=1),ObservationRule('exposure_counts',every=1,window=1)])
    engine = Scheduler(initial, Topology(initial), DeffuantDynamics(.5,.25,Random(42)), policy)
    previous = engine.state
    for _ in range(20):
        batch, result = engine.step()
        current = engine.state
        i,j = batch.participants
        assert mean(current.opinions.values()) == pytest.approx(mean(initial.values()),abs=1e-12,rel=0)
        assert pvariance(current.opinions.values()) <= pvariance(previous.opinions.values()) + 1e-12
        assert all(current[k] == previous[k] for k in initial if k not in batch.participants)
        assert result.exposures == {i:[j],j:[i]}
        previous = current
    assert engine.normalized_time == 10
    assert engine.activations == 40
    path = tmp_path / 'deffuant.json'
    engine.save_events(path)
    archive = EventCollector.load(path)
    verify_completed_run(archive, horizon=10, batch_size=2)
    assert archive.state_at(20) == engine.state
    assert sum(archive.exposure_counts().values()) == 40
    assert StatsCollector.from_events(policy,archive,batch_size=2).observations == engine.observations
