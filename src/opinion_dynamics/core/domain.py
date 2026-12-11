"""M9.9.1: stato e ambiente dei modelli classici di opinion dynamics.

Nessuna regola di influenza o di scheduling in questo modulo.
"""
from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType
from typing import Iterable, Mapping


def _validate_id(agent_id: int) -> None:
    if type(agent_id) is not int:
        raise TypeError("L'identificativo deve essere un int")


def _validate_opinion(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("L'opinione deve essere un numero reale scalare")
    if not 0 <= value <= 1 or not isfinite(value):
        raise ValueError("L'opinione deve essere finita e appartenere a [0, 1]")
    return float(value)


def _unique_ids(agent_ids: Iterable[int]) -> tuple[int, ...]:
    ids = tuple(agent_ids)
    for agent_id in ids:
        _validate_id(agent_id)
    if not ids:
        raise ValueError("La collezione di identificativi non può essere vuota")
    if len(set(ids)) != len(ids):
        raise ValueError("Identificativi duplicati")
    return ids


class Agent:
    """Identità stabile tramite API pubblica e opinione corrente modificabile."""
    __slots__ = ("_id", "_opinion")

    def __init__(self, id: int, opinion: float) -> None:
        _validate_id(id)
        self._id = id
        self.opinion = opinion

    @property
    def id(self) -> int:
        return self._id

    @property
    def opinion(self) -> float:
        return self._opinion

    @opinion.setter
    def opinion(self, value: float) -> None:
        self._opinion = _validate_opinion(value)


@dataclass(frozen=True, slots=True, init=False)
class Topology:
    """Grafo potenziale completo, statico, non orientato e senza autoarchi."""
    adjacency: Mapping[int, tuple[int, ...]]

    def __init__(self, agent_ids: Iterable[int]) -> None:
        ids = _unique_ids(agent_ids)
        adjacency = {i: tuple(j for j in ids if j != i) for i in ids}
        object.__setattr__(self, "adjacency", MappingProxyType(adjacency))

    @property
    def agent_ids(self) -> tuple[int, ...]:
        return tuple(self.adjacency)

    def neighbors(self, agent_id: int) -> tuple[int, ...]:
        return self.adjacency[agent_id]

    def has_edge(self, source: int, target: int) -> bool:
        if source not in self.adjacency or target not in self.adjacency:
            raise KeyError("Agente non presente nella topologia")
        return target in self.neighbors(source)


@dataclass(frozen=True, slots=True, init=False)
class StateSnapshot:
    """Copia indipendente e in sola lettura delle opinioni della popolazione."""
    opinions: Mapping[int, float]

    def __init__(self, opinions: Mapping[int, float]) -> None:
        if not opinions:
            raise ValueError("La popolazione non può essere vuota")
        copy = {}
        for agent_id, opinion in opinions.items():
            _validate_id(agent_id)
            copy[agent_id] = _validate_opinion(opinion)
        object.__setattr__(self, "opinions", MappingProxyType(copy))

    @classmethod
    def from_agents(cls, agents: Iterable[Agent]) -> "StateSnapshot":
        population = tuple(agents)
        _unique_ids(agent.id for agent in population)
        return cls({agent.id: agent.opinion for agent in population})

    def __getitem__(self, agent_id: int) -> float:
        return self.opinions[agent_id]

    def validate_against(self, topology: Topology) -> None:
        """Verifica che lo snapshot copra esattamente la popolazione sociale."""
        if self.opinions.keys() != topology.adjacency.keys():
            raise ValueError("Snapshot e topologia hanno popolazioni differenti")


@dataclass(frozen=True, slots=True, init=False)
class UpdateBatch:
    """Identificativi distinti da elaborare sullo stesso snapshot."""
    participants: tuple[int, ...]

    def __init__(self, participants: Iterable[int]) -> None:
        object.__setattr__(self, "participants", _unique_ids(participants))

    def validate_against(self, state: StateSnapshot) -> None:
        """Da invocare al confine tra scheduling e calcolo del modello."""
        if not set(self.participants).issubset(state.opinions):
            raise ValueError("Il batch contiene agenti assenti dallo snapshot")

    def __len__(self) -> int:
        return len(self.participants)
