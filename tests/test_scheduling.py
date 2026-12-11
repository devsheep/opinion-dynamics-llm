"""Verifica dei protocolli del batch, non delle formule di Deffuant/HK."""
from dataclasses import FrozenInstanceError
from random import Random

import pytest

from opinion_dynamics.core.domain import StateSnapshot, Topology, UpdateBatch
from opinion_dynamics.classical.opinion_model import (
    OpinionModel, PairwiseOpinionModel, SynchronousOpinionModel, UpdateResult,
)
from opinion_dynamics.classical.scheduling import (
    SchedulingPolicy, PairwisePolicy, SynchronousPolicy, SimulationDynamics,
    PairwiseDynamics, SynchronousDynamics,
)


class PairStub(PairwiseOpinionModel):
    def _compute_updates(self, batch, state, topology):
        i, j = batch.participants
        return UpdateResult({i: state[i], j: state[j]}, {i: [j], j: [i]})


class SyncStub(SynchronousOpinionModel):
    def _compute_updates(self, batch, state, topology):
        return UpdateResult({i: state[i] for i in batch.participants},
                            {i: [] for i in batch.participants})


class GenericStub(OpinionModel):
    def _compute_updates(self, batch, state, topology):
        return UpdateResult({i: state[i] for i in batch.participants},
                            {i: [] for i in batch.participants})


@pytest.fixture
def society():
    return StateSnapshot({10: .1, 4: .5, 90: .9}), Topology([90, 10, 4])


def test_abstract_contracts():
    for cls in (SchedulingPolicy, PairwiseOpinionModel, SynchronousOpinionModel):
        with pytest.raises(TypeError):
            cls()


def test_pairwise_seed_and_rng_progress(society):
    state, graph = society
    rng = Random(23)
    policy = PairwisePolicy(rng)
    independent = PairwisePolicy(Random(23))
    initial_rng_state = rng.getstate()
    expected_rng = Random(23)
    actual = [policy.next_batch(state, graph).participants for _ in range(20)]
    assert rng.getstate() != initial_rng_state
    assert actual == [tuple(expected_rng.sample(graph.agent_ids, 2)) for _ in range(20)]
    assert actual == [independent.next_batch(state, graph).participants for _ in range(20)]
    assert all(len(set(pair)) == 2 and graph.has_edge(*pair) for pair in actual)
    # Con tre coppie possibili e venti estrazioni, le ripetizioni sono ammesse.
    assert len({frozenset(pair) for pair in actual}) < len(actual)
    assert dict(state.opinions) == {10: .1, 4: .5, 90: .9}


def test_pairwise_independent_of_opinions(society):
    state, graph = society
    altered = StateSnapshot({10: .9, 4: .9, 90: .9})
    p, q = PairwisePolicy(Random(5)), PairwisePolicy(Random(5))
    assert [p.next_batch(state, graph) for _ in range(12)] == [
        q.next_batch(altered, graph) for _ in range(12)]


def test_pairwise_one_agent_rejected():
    with pytest.raises(ValueError):
        PairwisePolicy(Random(1)).next_batch(StateSnapshot({3: .5}), Topology([3]))


def test_generator_required():
    with pytest.raises(TypeError):
        PairwisePolicy(42)


def test_synchronous_global(society):
    state, graph = society
    policy = SynchronousPolicy()
    assert policy.next_batch(state, graph).participants == graph.agent_ids
    assert policy.next_batch(state, graph) == policy.next_batch(state, graph)


def test_synchronous_single_agent():
    assert SynchronousPolicy().next_batch(StateSnapshot({3: .5}), Topology([3])).participants == (3,)


@pytest.mark.parametrize('policy', [PairwisePolicy(Random(5)), SynchronousPolicy()])
def test_policy_rejects_population_mismatch(policy):
    with pytest.raises(ValueError):
        policy.next_batch(StateSnapshot({0: .4}), Topology([0, 1]))


@pytest.mark.parametrize('returned,error', [(None, TypeError), (UpdateBatch([99]), ValueError)])
def test_policy_validates_output(society, returned, error):
    class BadPolicy(SchedulingPolicy):
        def _next_batch(self, state, topology):
            return returned
    with pytest.raises(error):
        BadPolicy().next_batch(*society)


@pytest.mark.parametrize('model,batch', [
    (PairStub(), UpdateBatch([10])),
    (PairStub(), UpdateBatch([10, 4, 90])),
    (SyncStub(), UpdateBatch([10, 4])),
])
def test_model_rejects_wrong_batch(society, model, batch):
    with pytest.raises(ValueError):
        model.compute_updates(batch, *society)


@pytest.mark.parametrize('model,policy', [
    (PairStub(), SynchronousPolicy()),
    (SyncStub(), PairwisePolicy(Random(1))),
    (GenericStub(), PairwisePolicy(Random(1))),
])
def test_reject_incompatible_composition(model, policy):
    with pytest.raises(TypeError):
        SimulationDynamics(model, policy)


def test_convenience_constructors_and_frozen_pairing(society):
    state, graph = society
    pair = PairwiseDynamics(PairStub(), Random(9))
    sync = SynchronousDynamics(SyncStub())
    for dynamics, size in ((pair, 2), (sync, 3)):
        batch = dynamics.policy.next_batch(state, graph)
        result = dynamics.model.compute_updates(batch, state, graph)
        assert len(batch) == size
        assert set(result.updates) == set(batch.participants)
        with pytest.raises(FrozenInstanceError):
            dynamics.model = GenericStub()
    with pytest.raises(TypeError):
        PairwiseDynamics(SyncStub(), Random(9))
    with pytest.raises(TypeError):
        SynchronousDynamics(PairStub())
