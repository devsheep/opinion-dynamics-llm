"""M9.9.3: selezione dei batch classici e composizione vincolata.

Non applica aggiornamenti, non avanza il tempo e non decide l'arresto.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from random import Random

from opinion_dynamics.core.domain import StateSnapshot, Topology, UpdateBatch
from opinion_dynamics.classical.opinion_model import (
    OpinionModel, PairwiseOpinionModel, SynchronousOpinionModel,
)


class SchedulingPolicy(ABC):
    """Produce un batch sullo stato corrente, senza modificarlo."""

    def next_batch(self, state: StateSnapshot, topology: Topology) -> UpdateBatch:
        state.validate_against(topology)
        batch = self._next_batch(state, topology)
        if not isinstance(batch, UpdateBatch):
            raise TypeError("La policy deve restituire un UpdateBatch")
        batch.validate_against(state)
        return batch

    @abstractmethod
    def _next_batch(self, state: StateSnapshot, topology: Topology) -> UpdateBatch:
        raise NotImplementedError


class PairwisePolicy(SchedulingPolicy):
    """Campionamento uniforme di una coppia sulla topologia completa.

    Senza reinserimento nel batch; nuovi campionamenti a ogni chiamata.
    Il generatore è fornito dal chiamante e non viene reinizializzato.
    """

    def __init__(self, rng: Random) -> None:
        if not isinstance(rng, Random):
            raise TypeError("Fornire un generatore random.Random")
        self._rng = rng

    def _next_batch(self, state: StateSnapshot, topology: Topology) -> UpdateBatch:
        ids = topology.agent_ids
        if len(ids) < 2:
            raise ValueError("La dinamica bilaterale richiede almeno due agenti")
        return UpdateBatch(self._rng.sample(ids, 2))


class SynchronousPolicy(SchedulingPolicy):
    """Batch globale, nell'ordine degli ID della topologia."""

    def _next_batch(self, state: StateSnapshot, topology: Topology) -> UpdateBatch:
        return UpdateBatch(topology.agent_ids)


@dataclass(frozen=True, slots=True)
class SimulationDynamics:
    """Composizione ammessa per i due protocolli classici del nucleo.

    La compatibilità riguarda il protocollo del batch, non la correttezza
    della formula di influenza né l'effettivo commit del simulatore.
    """
    model: OpinionModel
    policy: SchedulingPolicy

    def __post_init__(self) -> None:
        compatible = (
            isinstance(self.model, PairwiseOpinionModel)
            and type(self.policy) is PairwisePolicy
        ) or (
            isinstance(self.model, SynchronousOpinionModel)
            and type(self.policy) is SynchronousPolicy
        )
        if not compatible:
            raise TypeError("Modello e scheduling non compatibili con i protocolli classici")


class PairwiseDynamics(SimulationDynamics):
    """Composizione bilaterale classica; modello concreto nel M10."""
    __slots__ = ()

    def __init__(self, model: PairwiseOpinionModel, rng: Random) -> None:
        super().__init__(model, PairwisePolicy(rng))


class SynchronousDynamics(SimulationDynamics):
    """Composizione sincrona globale classica; modello concreto nel M11."""
    __slots__ = ()

    def __init__(self, model: SynchronousOpinionModel) -> None:
        super().__init__(model, SynchronousPolicy())
