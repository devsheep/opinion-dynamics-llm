"""Verifica del motore con stub, non delle leggi di Deffuant/HK."""
from fractions import Fraction
from random import Random

import pytest

from opinion_dynamics.core.domain import Agent, StateSnapshot, Topology, UpdateBatch
from opinion_dynamics.classical.opinion_model import PairwiseOpinionModel, SynchronousOpinionModel, UpdateResult
from opinion_dynamics.classical.scheduling import PairwiseDynamics, SynchronousDynamics
from opinion_dynamics.classical.scheduler import Scheduler, Updater


class SwapPair(PairwiseOpinionModel):
    def _compute_updates(self, batch, state, topology):
        i, j = batch.participants
        return UpdateResult({i: state[j], j: state[i]}, {i: [j], j: [i]})


class IdentityPair(PairwiseOpinionModel):
    def _compute_updates(self, batch, state, topology):
        i, j = batch.participants
        return UpdateResult({i: state[i], j: state[j]}, {i: [j], j: [i]})


class RotateGlobal(SynchronousOpinionModel):
    def _compute_updates(self, batch, state, topology):
        ids = batch.participants
        sources = {i: ids[(k+1) % len(ids)] for k, i in enumerate(ids)}
        return UpdateResult({i: state[j] for i,j in sources.items()},
                            {i: [j] if i != j else [] for i,j in sources.items()})


class BrokenPair(PairwiseOpinionModel):
    def _compute_updates(self, batch, state, topology):
        raise ValueError('Errore di calcolo')


def make_pair(values, model=None, seed=3):
    return Scheduler(values, Topology(values), PairwiseDynamics(model or SwapPair(), Random(seed)))


def test_initial_state_is_independent():
    values = {8: .2, 4: .8}
    motor = make_pair(values)
    values[8] = .5
    assert motor.state.opinions == {8: .2, 4: .8}
    assert motor.step_count == motor.activations == motor.normalized_time == 0
    motor.step()
    assert motor.initial_state.opinions == {8: .2, 4: .8}


def test_pair_commit_and_next_snapshot():
    motor = make_pair({8: .2, 4: .8})
    before = motor.state
    batch, result = motor.step()
    assert set(batch.participants) == {8,4}
    assert motor.state.opinions == result.updates == {8: .8,4: .2}
    assert before.opinions == {8: .2,4: .8}
    motor.step()
    assert motor.state == before
    assert (motor.step_count, motor.activations, motor.normalized_time) == (2,4,2)


def test_global_commit_uses_same_snapshot():
    values = {0:.1, 1:.4, 2:.8}
    motor = Scheduler(values, Topology(values), SynchronousDynamics(RotateGlobal()))
    batch, result = motor.step()
    assert batch.participants == (0,1,2)
    assert motor.state.opinions == result.updates == {0:.4,1:.8,2:.1}
    assert (motor.step_count, motor.activations, motor.normalized_time) == (1,3,1)


def test_no_change_advances_time_and_exposures():
    motor = make_pair({0:.1,1:.9,2:.5}, IdentityPair())
    batch, result = motor.step()
    i,j = batch.participants
    assert result.exposures == {i:[j],j:[i]}
    assert motor.state == motor.initial_state
    assert motor.step_count == 1 and motor.activations == 2
    assert motor.normalized_time == Fraction(2,3)


@pytest.mark.parametrize('n,horizon', [(2,3),(6,2),(5,2),(3,Fraction(4,3))])
def test_exact_pair_horizon(n,horizon):
    motor = make_pair({i:.5 for i in range(n)}, IdentityPair())
    motor.run_until(horizon)
    assert motor.normalized_time == horizon
    assert motor.activations == n*horizon
    assert motor.step_count == n*horizon/2


def test_global_horizon_even_without_changes():
    motor = Scheduler({0:.5,1:.5,2:.5}, Topology([0,1,2]), SynchronousDynamics(RotateGlobal()))
    motor.run_until(3)
    assert motor.step_count == 3 and motor.activations == 9
    assert motor.state == motor.initial_state


def test_unreachable_horizon_no_rng_consumed():
    rng = Random(3)
    motor = Scheduler({0:.1,1:.5,2:.9}, Topology([0,1,2]), PairwiseDynamics(SwapPair(),rng))
    before = rng.getstate()
    with pytest.raises(ValueError):
        motor.run_until(1)
    assert rng.getstate() == before and motor.step_count == 0 and not motor.failed
    motor.run_until(2)
    assert motor.step_count == 3


def test_absolute_horizon_and_noop():
    motor = make_pair({0:.1,1:.9})
    motor.run_until(1)
    motor.run_until(1)
    assert motor.step_count == 1
    motor.run_until(3)
    assert motor.step_count == 3
    with pytest.raises(ValueError):
        motor.run_until(2)
    assert not motor.failed


@pytest.mark.parametrize('horizon', [-1,0.5,True])
def test_invalid_horizon(horizon):
    motor = make_pair({0:.1,1:.9})
    with pytest.raises((ValueError,TypeError)):
        motor.run_until(horizon)
    assert motor.step_count == 0


def test_single_agent_global_only():
    with pytest.raises(ValueError):
        make_pair({0:.1})
    motor = Scheduler({0:.1}, Topology([0]), SynchronousDynamics(RotateGlobal()))
    motor.run_until(2)
    assert motor.state[0] == .1 and motor.normalized_time == 2


def test_population_mismatch():
    with pytest.raises(ValueError):
        Scheduler({0:.1},Topology([0,1]),SynchronousDynamics(RotateGlobal()))


def test_failure_prevents_reuse():
    motor = make_pair({0:.1,1:.9}, BrokenPair())
    with pytest.raises(ValueError):
        motor.step()
    assert motor.failed and motor.step_count == motor.activations == 0
    assert motor.state == motor.initial_state
    with pytest.raises(RuntimeError):
        motor.step()
    with pytest.raises(RuntimeError):
        motor.run_until(2)


def test_updater_rejects_stale_snapshot_before_commit():
    agents = [Agent(0,.1), Agent(1,.9)]
    state = StateSnapshot.from_agents(agents)
    agents[0].opinion = .2
    with pytest.raises(ValueError):
        Updater().commit(agents,state,UpdateBatch([0,1]),Topology([0,1]),
                         UpdateResult({0:.3,1:.7},{0:[1],1:[0]}))
    assert [a.opinion for a in agents] == [.2,.9]


def test_updater_rejects_partial_result_before_commit():
    agents = [Agent(0,.1),Agent(1,.9)]
    state = StateSnapshot.from_agents(agents)
    with pytest.raises(ValueError):
        Updater().commit(agents,state,UpdateBatch([0,1]),Topology([0,1]),
                         UpdateResult({0:.3},{0:[1]}))
    assert StateSnapshot.from_agents(agents) == state


def test_same_inputs_same_trajectory():
    a,b = (make_pair({5:.2,3:.4,7:.9},seed=8) for _ in range(2))
    for _ in range(20):
        assert a.step() == b.step()
        assert a.state == b.state
