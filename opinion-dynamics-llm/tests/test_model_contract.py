"""Verifica del contratto comune tramite modelli fittizi, non Deffuant/HK."""
import pytest
from dataclasses import FrozenInstanceError
from opinion_dynamics.core.domain import Agent, StateSnapshot, Topology, UpdateBatch
from opinion_dynamics.classical.opinion_model import OpinionModel, UpdateResult


class StubModel(OpinionModel):
    def __init__(self, result):
        self.result = result
        self.calls = 0

    def _compute_updates(self, batch, state, topology):
        self.calls += 1
        return self.result


def test_abstract_model():
    with pytest.raises(TypeError):
        OpinionModel()


def test_result_defensive_copies():
    updates = {0: .2, 1: .8}
    exposures = {0: [1], 1: [0]}
    result = UpdateResult(updates, exposures)
    updates[0] = .9
    exposures[0].clear()
    result.updates[0] = .9
    result.exposures[0].clear()
    assert result.updates == {0: .2, 1: .8}
    assert result.exposures == {0: [1], 1: [0]}
    with pytest.raises(FrozenInstanceError):
        result._updates = {}


@pytest.mark.parametrize('updates, exposures', [
    ({}, {}),
    ({0: .2}, {}),
    ({0: .2}, {1: []}),
    ({0: 1.1}, {0: []}),
    ({0: float('nan')}, {0: []}),
    ({0: .2}, {0: [0]}),
    ({0: .2}, {0: [1, 1]}),
    ({True: .2}, {1: []}),
    ({0: .2}, {0: [True]}),
])
def test_invalid_results(updates, exposures):
    with pytest.raises((TypeError, ValueError)):
        UpdateResult(updates, exposures)


def test_unchanged_opinions_with_exposure():
    state = StateSnapshot({0: .2, 1: .8})
    result = UpdateResult({0: .2, 1: .8}, {0: [1], 1: [0]})
    model = StubModel(result)
    assert model.compute_updates(UpdateBatch([0, 1]), state, Topology([0, 1])) == result
    assert result.updates == dict(state.opinions)
    assert result.exposures == {0: [1], 1: [0]}


def test_empty_exposure_and_source_outside_batch():
    state = StateSnapshot({0: .2, 1: .8, 2: .4})
    graph = Topology([0, 1, 2])
    result = UpdateResult({0: .2, 1: .6}, {0: [], 1: [2]})
    assert StubModel(result).compute_updates(UpdateBatch([0, 1]), state, graph) == result


@pytest.mark.parametrize('result', [
    UpdateResult({0: .2}, {0: [1]}),
    UpdateResult({0: .2, 1: .8, 2: .4}, {0: [], 1: [], 2: []}),
    UpdateResult({0: .2, 1: .8}, {0: [99], 1: []}),
])
def test_reject_inconsistent_result(result):
    with pytest.raises(ValueError):
        StubModel(result).compute_updates(UpdateBatch([0, 1]),
            StateSnapshot({0: .2, 1: .8, 2: .4}), Topology([0, 1, 2]))


def test_reject_non_result():
    with pytest.raises(TypeError):
        StubModel({0: .2}).compute_updates(UpdateBatch([0]),
            StateSnapshot({0: .2}), Topology([0]))


@pytest.mark.parametrize('batch, graph', [
    (UpdateBatch([0]), Topology([0, 1, 2])),
    (UpdateBatch([0, 99]), Topology([0, 1])),
])
def test_input_validated_before_model(batch, graph):
    model = StubModel(None)
    with pytest.raises(ValueError):
        model.compute_updates(batch, StateSnapshot({0: .2, 1: .8}), graph)
    assert model.calls == 0


def test_computation_does_not_commit():
    agents = [Agent(0, .2), Agent(1, .8)]
    state = StateSnapshot.from_agents(agents)
    result = UpdateResult({0: .3, 1: .7}, {0: [1], 1: [0]})
    StubModel(result).compute_updates(UpdateBatch([0, 1]), state, Topology([0, 1]))
    assert [a.opinion for a in agents] == [.2, .8]
    assert dict(state.opinions) == {0: .2, 1: .8}
