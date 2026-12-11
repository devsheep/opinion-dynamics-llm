import pytest
from dataclasses import FrozenInstanceError
from opinion_dynamics.core.domain import Agent, Topology, StateSnapshot, UpdateBatch


@pytest.mark.parametrize("value", [0, .4, 1])
def test_agent_valid_opinion(value):
    agent = Agent(5, value)
    assert agent.id == 5
    assert agent.opinion == value
    agent.opinion = .7
    assert agent.opinion == .7
    with pytest.raises(AttributeError):
        agent.id = 6


@pytest.mark.parametrize("value", [-.01, 1.01, float('nan'), float('inf'), -float('inf'), True, '0.5'])
def test_agent_rejects_invalid_opinion(value):
    with pytest.raises((ValueError, TypeError)):
        Agent(0, value)
    agent = Agent(0, .5)
    with pytest.raises((ValueError, TypeError)):
        agent.opinion = value
    assert agent.opinion == .5


def test_complete_topology_and_no_self_loops():
    agents = [Agent(9, .1), Agent(3, .5), Agent(7, .9)]
    graph = Topology(a.id for a in agents)
    for i in graph.agent_ids:
        assert len(graph.neighbors(i)) == 2
        for j in graph.agent_ids:
            assert graph.has_edge(i, j) == (i != j)
    assert sum(map(len, graph.adjacency.values())) // 2 == 3
    agents[0].opinion = 1
    assert graph.neighbors(9) == (3, 7)
    with pytest.raises(TypeError):
        graph.adjacency[9] = ()
    with pytest.raises(FrozenInstanceError):
        graph.adjacency = {}
    with pytest.raises(KeyError):
        graph.has_edge(9, 99)


def test_single_agent_topology():
    assert Topology([42]).neighbors(42) == ()


@pytest.mark.parametrize("ids", [[], [1, 1], [True], ['1']])
def test_invalid_ids(ids):
    for constructor in (Topology, UpdateBatch):
        with pytest.raises((ValueError, TypeError)):
            constructor(ids)


def test_snapshot_is_independent_and_read_only():
    source = {9: .2, 3: .8}
    snapshot = StateSnapshot(source)
    source[9] = .9
    assert snapshot[9] == .2
    with pytest.raises(TypeError):
        snapshot.opinions[9] = .4
    with pytest.raises(FrozenInstanceError):
        snapshot.opinions = {}
    agents = [Agent(9, .2), Agent(3, .8)]
    first = StateSnapshot.from_agents(agents)
    agents[0].opinion = .5
    second = StateSnapshot.from_agents(agents)
    assert first[9] == .2 and second[9] == .5
    assert first[3] == second[3] == .8


def test_snapshot_population_consistency():
    state = StateSnapshot({1: .1, 2: .4, 3: .9})
    state.validate_against(Topology([3, 2, 1]))
    with pytest.raises(ValueError):
        state.validate_against(Topology([1, 2]))
    with pytest.raises(ValueError):
        StateSnapshot.from_agents([Agent(1, .2), Agent(1, .3)])
    with pytest.raises(ValueError):
        StateSnapshot({1: float('nan')})
    with pytest.raises(ValueError):
        StateSnapshot({})


def test_pair_and_global_batch():
    state = StateSnapshot({1: .1, 2: .4, 3: .9})
    pair = UpdateBatch([1, 3])
    full = UpdateBatch(state.opinions)
    for batch in (pair, full):
        batch.validate_against(state)
    assert len(pair) == 2 and len(full) == 3
    with pytest.raises(ValueError):
        UpdateBatch([1, 99]).validate_against(state)
    with pytest.raises(FrozenInstanceError):
        pair.participants = (2,)


def test_no_aliasing_in_batch_or_topology():
    ids = [1, 2, 3]
    batch, graph = UpdateBatch(ids), Topology(ids)
    ids.append(4)
    assert batch.participants == graph.agent_ids == (1, 2, 3)
