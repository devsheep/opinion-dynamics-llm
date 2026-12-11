"""M9.9.6: osservazioni descrittive, online e offline, senza S o Q."""
from collections import Counter, deque
from dataclasses import dataclass
from fractions import Fraction
from statistics import mean, pvariance
from typing import Iterable

from opinion_dynamics.core.domain import StateSnapshot, Topology
from opinion_dynamics.classical.events import EventCollector, InteractionEvent


_STATE_METRICS = ('mean', 'variance')
_METRICS = (*_STATE_METRICS, 'exposure_counts')


def _time(value: int | Fraction) -> Fraction:
    if type(value) not in (int, Fraction):
        raise TypeError('Usare int o Fraction per il tempo esatto')
    return Fraction(value)


@dataclass(frozen=True, slots=True)
class ObservationRule:
    metric: str
    every: Fraction
    window: Fraction | None = None

    def __post_init__(self):
        if self.metric not in _METRICS:
            raise ValueError('Metrica non supportata')
        object.__setattr__(self, 'every', _time(self.every))
        if self.every <= 0:
            raise ValueError('Frequenza non positiva')
        if self.metric == 'exposure_counts':
            if self.window is None:
                raise ValueError('Finestra richiesta per le esposizioni')
            object.__setattr__(self, 'window', _time(self.window))
            if self.window <= 0:
                raise ValueError('Finestra non positiva')
        elif self.window is not None:
            raise ValueError('Le metriche di stato sono istantanee')


@dataclass(frozen=True, slots=True, init=False)
class ObservationPolicy:
    rules: tuple[ObservationRule, ...]

    def __init__(self, rules: Iterable[ObservationRule]):
        rules = tuple(rules)
        if any(not isinstance(rule, ObservationRule) for rule in rules):
            raise TypeError('Attese ObservationRule')
        if len({r.metric for r in rules}) != len(rules):
            raise ValueError('Una regola per metrica')
        object.__setattr__(self, 'rules', rules)

    def validate_grid(self, quantum: Fraction):
        quantum = _time(quantum)
        if quantum <= 0:
            raise ValueError('Griglia non positiva')
        if any(rule.every % quantum != 0 for rule in self.rules):
            raise ValueError('Frequenza non allineata ai batch: nessun arrotondamento')

    def due(self, time: int | Fraction) -> tuple[ObservationRule, ...]:
        time = _time(time)
        if time < 0:
            raise ValueError('Tempo negativo')
        return tuple(r for r in self.rules if time % r.every == 0
                     and (r.window is None or time >= r.window))


# Triple (sorgente, ricevente, conteggio), ordinate per riproducibilità.
ExposureCounts = tuple[tuple[int, int, int], ...]


def _state_metric(metric: str, state: StateSnapshot) -> float:
    values = state.opinions.values()
    return mean(values) if metric == 'mean' else pvariance(values)


def _exposure_counts(events: Iterable[InteractionEvent]) -> ExposureCounts:
    counts = Counter()
    for event in events:
        for receiver, sources in event.exposures.items():
            counts.update((source, receiver) for source in sources)
    return tuple((source, receiver, count)
                 for (source, receiver), count in sorted(counts.items()))


@dataclass(frozen=True, slots=True)
class Observation:
    metric: str
    step: int
    normalized_time: Fraction
    value: float | ExposureCounts
    window_start: Fraction | None = None


class StatsCollector:
    """Campionamento post-commit; stessi calcoli online e nel replay.

    Finestre (tau-window, tau], attribuzione dell'intero evento al tempo
    di completamento. Nessuna osservazione relazionale su finestre parziali.
    """
    def __init__(self, policy: ObservationPolicy, initial_state: StateSnapshot,
                 topology: Topology, batch_size: int):
        if not isinstance(policy, ObservationPolicy):
            raise TypeError('Attesa ObservationPolicy')
        initial_state.validate_against(topology)
        if type(batch_size) is not int or not 1 <= batch_size <= len(topology.agent_ids):
            raise ValueError('Dimensione batch non valida')
        self._quantum = Fraction(batch_size, len(topology.agent_ids))
        policy.validate_grid(self._quantum)
        self._policy = policy
        self._topology = topology
        self._batch_size = batch_size
        self._step = 0
        self._samples: list[Observation] = []
        self._recent: deque[InteractionEvent] = deque()
        self._max_window = max((r.window for r in policy.rules if r.window is not None),
                               default=Fraction(0))
        self._sample(initial_state, Fraction(0))

    @property
    def observations(self) -> tuple[Observation, ...]:
        return tuple(self._samples)

    def _sample(self, state: StateSnapshot, time: Fraction):
        for rule in self._policy.due(time):
            if rule.window is None:
                value = _state_metric(rule.metric, state)
                start = None
            else:
                start = time - rule.window
                value = _exposure_counts(e for e in self._recent
                                         if start < e.normalized_time <= time)
            self._samples.append(Observation(rule.metric, self._step, time, value, start))

    def observe(self, event: InteractionEvent, state: StateSnapshot):
        """Riceve l'evento completato e lo snapshot successivo dal motore/replay."""
        state.validate_against(self._topology)
        event.result.validate_against(event.batch, self._topology)
        if (event.step != self._step + 1 or len(event.batch) != self._batch_size
                or event.normalized_time != self._quantum * event.step):
            raise ValueError('Evento non coerente con la griglia di osservazione')
        if any(state[i] != value for i, value in event.updates.items()):
            raise ValueError('Snapshot successivo incoerente con gli aggiornamenti')
        self._step = event.step
        time = event.normalized_time
        if self._max_window:
            self._recent.append(event)
            while self._recent and self._recent[0].normalized_time <= time - self._max_window:
                self._recent.popleft()
        self._sample(state, time)

    @classmethod
    def from_events(cls, policy: ObservationPolicy, archive: EventCollector,
                    batch_size: int) -> 'StatsCollector':
        if archive.failed:
            raise ValueError('Archivio fallito: non utilizzabile come replica valida')
        stats = cls(policy, archive.initial_state, archive.topology, batch_size)
        states = archive.replay()
        next(states)  # lo stato iniziale è già stato osservato
        for event, (_, state) in zip(archive.events, states, strict=True):
            stats.observe(event, state)
        return stats


def final_summary(archive: EventCollector) -> tuple[Observation, ...]:
    """Sintesi del prefisso archiviato, non certificazione del completamento."""
    if archive.failed:
        raise ValueError('Archivio fallito: non utilizzabile come replica valida')
    events = archive.events
    step = len(events)
    time = events[-1].normalized_time if events else Fraction(0)
    state = archive.state_at(step)
    return tuple(Observation(metric, step, time, _state_metric(metric, state))
                 for metric in _STATE_METRICS) + (
        Observation('exposure_counts', step, time, _exposure_counts(events), Fraction(0)),
    )
