from dataclasses import FrozenInstanceError
import pytest
from opinion_dynamics.core.domain import StateSnapshot, Topology
from opinion_dynamics.llm.domain import LLMAgent, LLMStateSnapshot


@pytest.mark.parametrize('bad', [True, 1.0, '1', None])
def test_invalid_id(bad):
    with pytest.raises(TypeError):
        LLMAgent(bad, .5, 'opinion')


@pytest.mark.parametrize('bad', [-.01, 1.01, float('nan'), float('inf'), -float('inf'), True, '0.5'])
def test_invalid_stance(bad):
    with pytest.raises((ValueError, TypeError)):
        LLMAgent(1, bad, 'opinion')


@pytest.mark.parametrize('bad', ['', '  ', None, 42])
def test_invalid_semantic_opinion(bad):
    with pytest.raises((ValueError, TypeError)):
        LLMAgent(1, .5, bad)


def test_boundaries_and_original_text():
    assert LLMAgent(1, 0, ' text ').semantic_opinion == ' text '
    assert LLMAgent(2, 1, 'text').opinion == 1.0


def test_immutable_agent():
    a = LLMAgent(1, .5, 'old')
    with pytest.raises(FrozenInstanceError):
        a.opinion = .7


def test_atomic_replacement():
    a = LLMAgent(1, .5, 'old')
    with pytest.raises(ValueError):
        a.with_opinion(.8, '')
    b = a.with_opinion(.8, 'new')
    assert (a.opinion, a.semantic_opinion) == (.5, 'old')
    assert (b.id, b.opinion, b.semantic_opinion) == (1, .8, 'new')


def test_snapshot_is_independent_and_readonly():
    agents = [LLMAgent(1, .5, 'old')]
    snap = LLMStateSnapshot(agents)
    agents.clear()
    assert snap[1].opinion == .5
    with pytest.raises(TypeError):
        snap.agents[1] = LLMAgent(1, .6, 'new')


def test_duplicate_and_empty_population():
    a = LLMAgent(1, .5, 'old')
    for agents in ([], [a, a]):
        with pytest.raises(ValueError):
            LLMStateSnapshot(agents)


def test_numeric_projection_and_topology():
    snap = LLMStateSnapshot([LLMAgent(1, .2, 'a'), LLMAgent(2, .8, 'b')])
    assert isinstance(snap.numeric_snapshot(), StateSnapshot)
    assert snap.numeric_snapshot().opinions == {1: .2, 2: .8}
    snap.validate_against(Topology([2, 1]))
    with pytest.raises(ValueError):
        snap.validate_against(Topology([1, 3]))


def test_replacement_does_not_change_previous_snapshot():
    old = LLMStateSnapshot([LLMAgent(1, .2, 'a'), LLMAgent(2, .8, 'b')])
    new = old.with_agent(old[1].with_opinion(.3, 'c'))
    assert old[1].opinion == .2 and new[1].opinion == .3
    assert old[2] is new[2]
    with pytest.raises(KeyError):
        old.with_agent(LLMAgent(3, .4, 'new'))
