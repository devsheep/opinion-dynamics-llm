"""M9.9.5: eventi completati, replay e archivio delle esposizioni classiche."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path
from typing import Iterator

from opinion_dynamics.core.domain import StateSnapshot, Topology, UpdateBatch
from opinion_dynamics.classical.opinion_model import UpdateResult


@dataclass(frozen=True, slots=True)
class InteractionEvent:
    """Evento di un batch pubblicato; risultato immutabile e tempo esatto."""
    step: int
    normalized_time: Fraction
    batch: UpdateBatch
    result: UpdateResult

    def __post_init__(self) -> None:
        if type(self.step) is not int or self.step <= 0:
            raise ValueError("Lo step deve essere un intero positivo")
        if type(self.normalized_time) is not Fraction or self.normalized_time <= 0:
            raise ValueError("Atteso tempo razionale positivo")
        if not isinstance(self.batch, UpdateBatch) or not isinstance(self.result, UpdateResult):
            raise TypeError("Attesi UpdateBatch e UpdateResult")
        if set(self.participants) != self.result.updates.keys():
            raise ValueError("Risultato non coerente con i partecipanti")

    @property
    def participants(self) -> tuple[int, ...]:
        return self.batch.participants

    @property
    def updates(self) -> dict[int, float]:
        return self.result.updates

    @property
    def exposures(self) -> dict[int, list[int]]:
        return self.result.exposures


class EventCollector:
    """Log append-only tramite API pubblica; una singola esecuzione sequenziale.

    Nessuna metrica o decisione di arresto. Il replay ricostruisce solo lo stato
    scalare e non riesegue il modello né ripristina il suo generatore.
    """
    def __init__(self, initial_state: StateSnapshot, topology: Topology) -> None:
        initial_state.validate_against(topology)
        self._initial_state = initial_state
        self._topology = topology
        self._events: list[InteractionEvent] = []
        self._activations = 0
        self._failed = False

    @property
    def initial_state(self) -> StateSnapshot:
        return self._initial_state

    @property
    def topology(self) -> Topology:
        return self._topology

    @property
    def events(self) -> tuple[InteractionEvent, ...]:
        return tuple(self._events)

    @property
    def failed(self) -> bool:
        return self._failed

    def mark_failed(self) -> None:
        self._failed = True

    def record(self, event: InteractionEvent) -> None:
        if self.failed:
            raise RuntimeError("Archivio di un'esecuzione fallita")
        if not isinstance(event, InteractionEvent):
            raise TypeError("Atteso InteractionEvent")
        if event.step != len(self._events) + 1:
            raise ValueError("Step non consecutivo")
        event.batch.validate_against(self._initial_state)
        event.result.validate_against(event.batch, self._topology)
        activations = self._activations + len(event.batch)
        if event.normalized_time != Fraction(activations, len(self._topology.agent_ids)):
            raise ValueError("Tempo non coerente con le attivazioni cumulative")
        self._events.append(event)
        self._activations = activations

    def state_at(self, step: int) -> StateSnapshot:
        """Stato dopo lo step indicato (0 = iniziale), anche per prefissi falliti."""
        if type(step) is not int or not 0 <= step <= len(self._events):
            raise ValueError("Step non presente nell'archivio")
        opinions = dict(self._initial_state.opinions)
        for k in range(step):
            opinions.update(self._events[k].updates)
        return StateSnapshot(opinions)

    def replay(self) -> Iterator[tuple[int, StateSnapshot]]:
        """Itera sugli stati senza rieseguire alcuna influenza."""
        opinions = dict(self._initial_state.opinions)
        yield 0, self._initial_state
        for event in self.events:
            opinions.update(event.updates)
            yield event.step, StateSnapshot(opinions)

    def exposure_counts(self) -> Counter[tuple[int, int]]:
        """Conteggi diretti (sorgente, ricevente); nessuna simmetrizzazione."""
        counts = Counter()
        for event in self._events:
            for receiver, sources in event.exposures.items():
                counts.update((source, receiver) for source in sources)
        return counts

    def save(self, path: str | Path) -> None:
        """Esporta un archivio JSON versionato (non un checkpoint di inferenza).

        failed=False non implica raggiungimento dell'orizzonte sperimentale.
        Non è un log su disco transazionale: conservazione in memoria fino al save.
        """
        payload = {
            'schema_version': 1,
            'failed': self.failed,
            'topology': {'kind': 'complete', 'agent_ids': self.topology.agent_ids},
            'initial_opinions': list(self.initial_state.opinions.items()),
            'events': [
                {'step': e.step,
                 'normalized_time': [e.normalized_time.numerator, e.normalized_time.denominator],
                 'participants': e.participants,
                 'updates': list(e.updates.items()),
                 'exposures': list(e.exposures.items())}
                for e in self._events
            ],
        }
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')

    @classmethod
    def load(cls, path: str | Path) -> 'EventCollector':
        """Carica e rivalida struttura, cronologia e topologia del log."""
        payload = json.loads(Path(path).read_text(encoding='utf-8'))
        if type(payload['schema_version']) is not int or payload['schema_version'] != 1:
            raise ValueError("Versione dell'archivio non supportata")
        if payload['topology']['kind'] != 'complete' or type(payload['failed']) is not bool:
            raise ValueError("Metadati dell'archivio non validi")
        topology = Topology(payload['topology']['agent_ids'])
        collector = cls(StateSnapshot(_pairs_to_dict(payload['initial_opinions'])), topology)
        for row in payload['events']:
            numerator, denominator = row['normalized_time']
            if type(numerator) is not int or type(denominator) is not int or denominator <= 0:
                raise ValueError("Tempo serializzato non valido")
            collector.record(InteractionEvent(
                row['step'], Fraction(numerator, denominator),
                UpdateBatch(row['participants']),
                UpdateResult(_pairs_to_dict(row['updates']), _pairs_to_dict(row['exposures'])),
            ))
        if payload['failed']:
            collector.mark_failed()
        return collector


def _pairs_to_dict(rows: list) -> dict:
    """Coppie JSON per conservare gli ID interi e rilevare duplicati."""
    result = {}
    for key, value in rows:
        if type(key) is not int or key in result:
            raise ValueError("ID non valido o duplicato nell'archivio")
        result[key] = value
    return result
