"""M9.9.4–5: motore sequenziale, commit logico e tempo esatto per i classici."""
from fractions import Fraction
from typing import Iterable, Mapping
from pathlib import Path

from opinion_dynamics.classical.events import EventCollector, InteractionEvent
from opinion_dynamics.classical.observations import Observation, ObservationPolicy, StatsCollector, final_summary

from opinion_dynamics.core.domain import Agent, StateSnapshot, Topology, UpdateBatch
from opinion_dynamics.classical.opinion_model import UpdateResult
from opinion_dynamics.classical.scheduling import PairwisePolicy, SimulationDynamics


class Updater:
    """Valida tutto prima di mutare gli agenti; nessun calcolo di influenza.

    Commit logico in un motore sequenziale, non una transazione concorrente.
    """

    def commit(self, agents: Iterable[Agent], state: StateSnapshot,
               batch: UpdateBatch, topology: Topology,
               result: UpdateResult) -> None:
        population = tuple(agents)
        current = StateSnapshot.from_agents(population)
        current.validate_against(topology)
        state.validate_against(topology)
        batch.validate_against(state)
        if current != state:
            raise ValueError("Lo stato corrente è diverso dallo snapshot pre-batch")
        if not isinstance(result, UpdateResult):
            raise TypeError("Atteso UpdateResult")
        result.validate_against(batch, topology)
        by_id = {agent.id: agent for agent in population}
        updates = result.updates  # valori già validati e copia indipendente
        for agent_id, opinion in updates.items():
            by_id[agent_id].opinion = opinion


class Scheduler:
    """Una singola esecuzione classica; agenti posseduti dal motore.

    Le proprietà espongono snapshot, non riferimenti agli agenti mutabili.
    Ogni step completato aumenta A anche quando le opinioni non cambiano.
    """

    def __init__(self, initial_opinions: Mapping[int, float],
                 topology: Topology, dynamics: SimulationDynamics,
                 observation_policy: ObservationPolicy | None = None) -> None:
        initial = StateSnapshot(initial_opinions)
        initial.validate_against(topology)
        if not isinstance(dynamics, SimulationDynamics):
            raise TypeError("Atteso SimulationDynamics")
        self._batch_size = 2 if type(dynamics.policy) is PairwisePolicy else len(initial.opinions)
        if self._batch_size > len(initial.opinions):
            raise ValueError("Popolazione troppo piccola per la dinamica")
        self._initial_state = initial
        self._agents = tuple(Agent(i, initial[i]) for i in topology.agent_ids)
        self._topology = topology
        self._dynamics = dynamics
        self._updater = Updater()
        self._step_count = 0
        self._activations = 0
        self._failed = False
        self._event_collector = EventCollector(initial, topology)
        self._stats = (None if observation_policy is None else StatsCollector(
            observation_policy, initial, topology, self._batch_size))

    @property
    def initial_state(self) -> StateSnapshot:
        return self._initial_state

    @property
    def state(self) -> StateSnapshot:
        return StateSnapshot.from_agents(self._agents)

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def activations(self) -> int:
        return self._activations

    @property
    def normalized_time(self) -> Fraction:
        return Fraction(self._activations, len(self._agents))

    @property
    def failed(self) -> bool:
        return self._failed

    @property
    def events(self) -> tuple[InteractionEvent, ...]:
        return self._event_collector.events

    @property
    def observations(self) -> tuple[Observation, ...]:
        return () if self._stats is None else self._stats.observations

    def final_summary(self) -> tuple[Observation, ...]:
        self._ensure_usable()
        return final_summary(self._event_collector)

    def save_events(self, path: str | Path) -> None:
        """Esporta anche eventuali prefissi falliti, marcati come tali."""
        self._event_collector.save(path)

    def _ensure_usable(self) -> None:
        if self._failed:
            raise RuntimeError("Esecuzione fallita: non riutilizzare il motore")

    def step(self) -> tuple[UpdateBatch, UpdateResult]:
        """Esegue un batch. Il risultato restituito è già applicato.

        Lo storico è registrato dopo il commit. In caso di errore
        durante il batch, il motore non è riutilizzabile: nessun rollback
        del generatore, dei modelli o di eventuali mutazioni parziali.
        """
        self._ensure_usable()
        try:
            state = self.state
            batch = self._dynamics.policy.next_batch(state, self._topology)
            if len(batch) != self._batch_size:
                raise ValueError("Cardinalità del batch incompatibile")
            result = self._dynamics.model.compute_updates(batch, state, self._topology)
            self._updater.commit(self._agents, state, batch, self._topology, result)
            self._step_count += 1
            self._activations += len(batch)
            event = InteractionEvent(self._step_count, self.normalized_time, batch, result)
            self._event_collector.record(event)
            if self._stats is not None:
                self._stats.observe(event, self.state)
            return batch, result
        except BaseException:
            self._failed = True
            self._event_collector.mark_failed()
            raise

    def run_until(self, horizon: int | Fraction) -> StateSnapshot:
        """Orizzonte assoluto tau esatto, non durata relativa.

        Scelta tecnica provvisoria: rifiuta orizzonti non raggiungibili con
        batch interi, senza alterare scheduling, arrotondare o consumare RNG.
        Non costituisce una scelta del valore sperimentale di T.
        """
        self._ensure_usable()
        if type(horizon) not in (int, Fraction):
            raise TypeError("L'orizzonte deve essere int o Fraction")
        remaining = horizon * len(self._agents) - self._activations
        if remaining < 0 or remaining % self._batch_size != 0:
            raise ValueError("Orizzonte non raggiungibile con batch interi")
        for _ in range(int(remaining // self._batch_size)):
            self.step()
        return self.state
