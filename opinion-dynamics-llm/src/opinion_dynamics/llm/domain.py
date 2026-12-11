"""M23: immutable LLM state; no inference or scheduling dependencies."""
from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterable, Mapping

from opinion_dynamics.core.domain import StateSnapshot, Topology, _validate_id, _validate_opinion


@dataclass(frozen=True, slots=True)
class LLMAgent:
    id: int
    opinion: float
    semantic_opinion: str

    def __post_init__(self) -> None:
        _validate_id(self.id)
        object.__setattr__(self, 'opinion', _validate_opinion(self.opinion))
        if not isinstance(self.semantic_opinion, str):
            raise TypeError('Semantic opinion must be a string')
        if not self.semantic_opinion.strip():
            raise ValueError('Semantic opinion must not be empty')

    def with_opinion(self, opinion: float, semantic_opinion: str) -> 'LLMAgent':
        """Validate both components before returning a replacement state."""
        return LLMAgent(self.id, opinion, semantic_opinion)


@dataclass(frozen=True, slots=True, init=False)
class LLMStateSnapshot:
    agents: Mapping[int, LLMAgent]

    def __init__(self, agents: Iterable[LLMAgent]) -> None:
        population: dict[int, LLMAgent] = {}
        for agent in agents:
            if not isinstance(agent, LLMAgent):
                raise TypeError('Expected LLMAgent')
            if agent.id in population:
                raise ValueError('Duplicate agent ID')
            population[agent.id] = agent
        if not population:
            raise ValueError('Population must not be empty')
        object.__setattr__(self, 'agents', MappingProxyType(population))

    def __getitem__(self, agent_id: int) -> LLMAgent:
        return self.agents[agent_id]

    def numeric_snapshot(self) -> StateSnapshot:
        return StateSnapshot({i: a.opinion for i, a in self.agents.items()})

    def validate_against(self, topology: Topology) -> None:
        self.numeric_snapshot().validate_against(topology)

    def with_agent(self, agent: LLMAgent) -> 'LLMStateSnapshot':
        if not isinstance(agent, LLMAgent):
            raise TypeError('Expected LLMAgent')
        if agent.id not in self.agents:
            raise KeyError(agent.id)
        return LLMStateSnapshot(agent if i == agent.id else a
                                for i, a in self.agents.items())
