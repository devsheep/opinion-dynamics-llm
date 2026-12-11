"""Controlli aggiuntivi M11.2 per HK classico e integrazione reale."""
from statistics import mean
from fractions import Fraction
import pytest
from opinion_dynamics.classical.hk import HKOpinionModel, HKDynamics
from opinion_dynamics.core.domain import StateSnapshot, Topology, UpdateBatch
from opinion_dynamics.classical.scheduler import Scheduler
from opinion_dynamics.classical.observations import ObservationRule, ObservationPolicy, StatsCollector
from opinion_dynamics.classical.events import EventCollector
from opinion_dynamics.classical.verification import verify_completed_run


@pytest.mark.parametrize('epsilon', [-.1, 1.1, float('nan'), float('inf'), True])
def test_invalid_epsilon(epsilon):
    with pytest.raises((TypeError, ValueError)):
        HKOpinionModel(epsilon)


def calculate(initial, epsilon):
    return HKOpinionModel(epsilon).compute_updates(
        UpdateBatch(initial), StateSnapshot(initial), Topology(initial))


def test_zero_threshold():
    initial = {10: .25, 20: .25, 30: .75}
    result = calculate(initial, 0)
    assert result.updates == initial
    assert result.exposures == {10: [20], 20: [10], 30: []}


def test_single_agent():
    result = calculate({10: .125}, 0)
    assert result.updates == {10: .125}
    assert result.exposures == {10: []}


def test_mean_not_invariant():
    initial = {10: 0., 20: .25, 30: .5, 40: 1.}
    result = calculate(initial, .5)
    assert result.updates == {10: .25, 20: .25, 30: .4375, 40: .75}
    assert mean(initial.values()) == .4375
    assert mean(result.updates.values()) == .421875
    assert result.exposures == {10:[20,30],20:[10,30],30:[10,20,40],40:[30]}


def test_reject_partial_batch():
    initial = {10: .25, 20: .5, 30: .75}
    with pytest.raises(ValueError):
        HKOpinionModel(.5).compute_updates(UpdateBatch([10,20]),
             StateSnapshot(initial), Topology(initial))


def test_end_to_end(tmp_path):
    initial = {40: 1., 10: 0., 30: .5, 20: .25}
    policy = ObservationPolicy([ObservationRule('mean',every=1),
              ObservationRule('variance',every=1),
              ObservationRule('exposure_counts',every=1,window=1)])
    engine = Scheduler(initial, Topology(initial), HKDynamics(.5), policy)
    for _ in range(6):
        previous = engine.state
        batch, result = engine.step()
        current = engine.state
        assert set(batch.participants) == set(initial)
        ordered = [current[i] for i in sorted(initial, key=initial.get)]
        assert ordered == sorted(ordered)
        assert min(current.opinions.values()) >= min(previous.opinions.values())
        assert max(current.opinions.values()) <= max(previous.opinions.values())
        for i, sources in result.exposures.items():
            assert set(sources) == {j for j in initial if j != i and abs(previous[i]-previous[j]) <= .5}
            assert current[i] == pytest.approx(mean([previous[i], *(previous[j] for j in sources)]),abs=1e-12,rel=0)
    assert engine.step_count == 6
    assert engine.activations == 24
    assert engine.normalized_time == Fraction(6)
    path = tmp_path / 'hk.json'
    engine.save_events(path)
    archive = EventCollector.load(path)
    verify_completed_run(archive,horizon=6,batch_size=4)
    assert archive.state_at(6) == engine.state
    assert StatsCollector.from_events(policy,archive,batch_size=4).observations == engine.observations


def test_determinism():
    initial = {10:.125,20:.25,30:.5,40:.875}
    first = Scheduler(initial,Topology(initial),HKDynamics(.25))
    second = Scheduler(initial,Topology(initial),HKDynamics(.25))
    first.run_until(5)
    second.run_until(5)
    assert first.state == second.state
    assert first.events == second.events
