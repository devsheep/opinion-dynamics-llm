"""M9.9.2–3: contratti dei modelli classici, senza regole concrete."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterable, Mapping

from opinion_dynamics.core.domain import (
    StateSnapshot, Topology, UpdateBatch, _validate_id, _validate_opinion,
)


@dataclass(frozen=True, slots=True, init=False)
class UpdateResult:
    """Risultato non ancora pubblicato; copie difensive tramite API pubblica.

    updates: valori assoluti successivi, anche invariati.
    exposures: ricevente -> interlocutori sociali, anche lista vuota.
    """
    _updates: Mapping[int, float]
    _exposures: Mapping[int, tuple[int, ...]]

    def __init__(self, updates: Mapping[int, float],
                 exposures: Mapping[int, Iterable[int]]) -> None:
        new_updates = {}
        for agent_id, opinion in updates.items():
            _validate_id(agent_id)
            new_updates[agent_id] = _validate_opinion(opinion)
        new_exposures = {}
        for receiver, sources in exposures.items():
            _validate_id(receiver)
            sources = tuple(sources)
            for source in sources:
                _validate_id(source)
                if source == receiver:
                    raise ValueError("L'auto-inclusione non è esposizione sociale")
            if len(set(sources)) != len(sources):
                raise ValueError("Interlocutori duplicati nello stesso batch classico")
            new_exposures[receiver] = sources
        if not new_updates or new_updates.keys() != new_exposures.keys():
            raise ValueError("Aggiornamenti ed esposizioni devono coprire gli stessi partecipanti")
        object.__setattr__(self, "_updates", MappingProxyType(new_updates))
        object.__setattr__(self, "_exposures", MappingProxyType(new_exposures))

    @property
    def updates(self) -> dict[int, float]:
        return dict(self._updates)

    @property
    def exposures(self) -> dict[int, list[int]]:
        return {i: list(sources) for i, sources in self._exposures.items()}

    def validate_against(self, batch: UpdateBatch, topology: Topology) -> None:
        if set(self._updates) != set(batch.participants):
            raise ValueError("Il risultato deve coprire esattamente il batch")
        for receiver, sources in self._exposures.items():
            if receiver not in topology.adjacency:
                raise ValueError("Ricevente assente dalla topologia")
            for source in sources:
                if source not in topology.adjacency or not topology.has_edge(receiver, source):
                    raise ValueError("Esposizione non ammessa dalla topologia")


class OpinionModel(ABC):
    """Contratto per il calcolo sullo stato scalare pre-batch.

    Le sottoclassi implementano _compute_updates e verificano i vincoli
    specifici del modello. Nessun commit, scheduling o avanzamento del tempo.
    """

    def compute_updates(self, batch: UpdateBatch, state: StateSnapshot,
                        topology: Topology) -> UpdateResult:
        state.validate_against(topology)
        batch.validate_against(state)
        self._validate_batch(batch, state, topology)
        result = self._compute_updates(batch, state, topology)
        if not isinstance(result, UpdateResult):
            raise TypeError("Il modello deve restituire un UpdateResult")
        result.validate_against(batch, topology)
        return result

    def _validate_batch(self, batch: UpdateBatch, state: StateSnapshot,
                        topology: Topology) -> None:
        """Hook per i vincoli specifici della semantica del batch."""

    @abstractmethod
    def _compute_updates(self, batch: UpdateBatch, state: StateSnapshot,
                         topology: Topology) -> UpdateResult:
        """Calcola senza modificare lo stato corrente degli agenti."""
        raise NotImplementedError


class PairwiseOpinionModel(OpinionModel):
    """Contratto bilaterale: due agenti distinti e adiacenti."""

    def _validate_batch(self, batch: UpdateBatch, state: StateSnapshot,
                        topology: Topology) -> None:
        if len(batch) != 2:
            raise ValueError("Il modello bilaterale richiede due agenti")
        i, j = batch.participants
        if not topology.has_edge(i, j):
            raise ValueError("La coppia non è ammessa dalla topologia")


class SynchronousOpinionModel(OpinionModel):
    """Contratto globale: un'unica elaborazione per ogni agente."""

    def _validate_batch(self, batch: UpdateBatch, state: StateSnapshot,
                        topology: Topology) -> None:
        if set(batch.participants) != set(state.opinions):
            raise ValueError("Il modello sincrono globale richiede tutta la popolazione")
