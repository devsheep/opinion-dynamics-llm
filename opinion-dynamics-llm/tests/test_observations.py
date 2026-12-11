"""Verifiche descrittive e osservazione passiva; nessuna metrica definitiva S/Q."""
from fractions import Fraction
from random import Random
import pytest
from opinion_dynamics.core.domain import Topology, StateSnapshot
from opinion_dynamics.classical.events import EventCollector
from opinion_dynamics.classical.observations import ObservationRule, ObservationPolicy, StatsCollector, final_summary
from opinion_dynamics.classical.scheduler import Scheduler
from opinion_dynamics.classical.scheduling import PairwiseDynamics, SynchronousDynamics
from test_scheduler import IdentityPair, RotateGlobal, SwapPair


def motor(values, policy=None, model=None):
    return Scheduler(values, Topology(values), PairwiseDynamics(model or IdentityPair(), Random(17)), policy)


def test_state_statistics_population_variance():
    p = ObservationPolicy([ObservationRule('mean', 1), ObservationRule('variance', 1)])
    m = motor({0:0,1:1}, p)
    m.run_until(2)
    assert [(s.metric,s.normalized_time,s.value) for s in m.observations] == [
        (metric,t,value) for t in range(3) for metric,value in [('mean',.5),('variance',.25)]]


def test_frequency_and_window_independent():
    p = ObservationPolicy([ObservationRule('mean', 1), ObservationRule('exposure_counts', 2, 3)])
    m = motor({0:.1,1:.9},p)
    m.run_until(6)
    rel = [s for s in m.observations if s.metric == 'exposure_counts']
    assert [(s.normalized_time,s.window_start,s.value) for s in rel] == [
        (4,1,((0,1,3),(1,0,3))), (6,3,((0,1,3),(1,0,3)))]
    assert len([s for s in m.observations if s.metric == 'mean']) == 7


def test_exact_window_edges_and_fractional_time():
    p = ObservationPolicy([ObservationRule('exposure_counts',Fraction(2,3),1)])
    m = motor({0:.1,1:.5,2:.9},p)
    m.run_until(2)
    s = m.observations
    assert [r.normalized_time for r in s] == [Fraction(4,3),Fraction(2)]
    assert [sum(c for _,_,c in r.value) for r in s] == [4,4]


def test_unreachable_frequency_rejected():
    with pytest.raises(ValueError,match='allineata'):
        motor({0:.1,1:.5,2:.9},ObservationPolicy([ObservationRule('mean',1)]))


def test_no_observations_changes_neither_rng_nor_trajectory():
    p = ObservationPolicy([ObservationRule('mean',Fraction(2,5)),ObservationRule('exposure_counts',2,1)])
    values = {i:i/4 for i in range(5)}
    a,b = motor(values,p,SwapPair()),motor(values,None,SwapPair())
    a.run_until(4); b.run_until(4)
    assert a.events == b.events and a.state == b.state
    assert b.observations == ()


@pytest.mark.parametrize('kind',['pair','global'])
def test_online_offline_equal_after_json(tmp_path,kind):
    values = {0:.1,1:.4,2:.8}
    q = Fraction(2,3) if kind == 'pair' else Fraction(1)
    p = ObservationPolicy([ObservationRule('mean',q), ObservationRule('variance',2*q),
                           ObservationRule('exposure_counts',2*q,3*q)])
    m = motor(values,p,SwapPair()) if kind == 'pair' else Scheduler(values,Topology(values),SynchronousDynamics(RotateGlobal()),p)
    m.run_until(6)
    path = tmp_path/'log.json'; m.save_events(path)
    archive = EventCollector.load(path)
    assert StatsCollector.from_events(p,archive,2 if kind == 'pair' else 3).observations == m.observations
    assert final_summary(archive) == m.final_summary()


def test_empty_window_distinct_from_unobserved_window():
    p = ObservationPolicy([ObservationRule('exposure_counts',1,2)])
    m = Scheduler({0:.5},Topology([0]),SynchronousDynamics(RotateGlobal()),p)
    m.run_until(1); assert m.observations == ()
    m.run_until(2); assert m.observations[0].value == ()
    assert m.observations[0].window_start == 0


def test_final_summary_not_forced_onto_regular_series():
    p = ObservationPolicy([ObservationRule('mean',2)])
    m = motor({0:.1,1:.9},p); m.run_until(3)
    assert [s.step for s in m.observations] == [0,2]
    summary = m.final_summary()
    assert [s.step for s in summary] == [3,3,3]
    assert summary[-1].value == ((0,1,3),(1,0,3))


def test_failed_archive_rejected():
    a = EventCollector(StateSnapshot({0:.5}),Topology([0])); a.mark_failed()
    with pytest.raises(ValueError): final_summary(a)
    with pytest.raises(ValueError): StatsCollector.from_events(ObservationPolicy([]),a,1)


@pytest.mark.parametrize('args',[('S',1),('mean',0),('variance',1,2),('exposure_counts',1),('exposure_counts',1,0)])
def test_invalid_rule(args):
    with pytest.raises(ValueError): ObservationRule(*args)


def test_float_time_rejected():
    with pytest.raises(TypeError): ObservationRule('mean',.5)


def test_duplicate_rule_rejected():
    with pytest.raises(ValueError): ObservationPolicy([ObservationRule('mean',1),ObservationRule('mean',2)])


def test_observer_failure_marks_archive_failed(monkeypatch,tmp_path):
    m = motor({0:.1,1:.9},ObservationPolicy([ObservationRule('mean',1)]))
    def fail(*args): raise RuntimeError('observation failure')
    monkeypatch.setattr(StatsCollector,'observe',fail)
    with pytest.raises(RuntimeError): m.step()
    assert m.failed and len(m.events)==1
    path=tmp_path/'failed.json'; m.save_events(path)
    assert EventCollector.load(path).failed
    with pytest.raises(RuntimeError): m.final_summary()
