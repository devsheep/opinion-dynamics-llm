"""Versioned append-only JSONL records. No influence inferred from errors."""
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from fractions import Fraction
import json
import os
from pathlib import Path

from opinion_dynamics.llm.scheduler import InteractionRecord
from opinion_dynamics.llm.initialization import InitializationResult, InitializationError

SCHEMA_VERSION = 1


def json_value(value):
    """Keep exact rational time and immutable snapshots serializable."""
    if isinstance(value, Fraction):
        return {'numerator': value.numerator, 'denominator': value.denominator}
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: json_value(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(v) for v in value]
    return value


def interaction_events(record: InteractionRecord) -> list[dict]:
    """Derive delivered-message opportunities separately from valid decisions.

    Exposure here means an input prepared and submitted to the client, not
    verified delivery to the server or comprehension by the model.
    Candidate inputs are recorded even if P1 subsequently failed.
    Repeated attempts are separately recorded, not extra social exposures.
    This list is a derived summary, not a chronological event stream;
    the chronological inference attempts are in the InteractionRecord.
    """
    i, j = record.initiator_id, record.partner_id
    events = [{'type': 'PUBLIC_OPINIONS_PRESENTED', 'recipient': i,
               'candidate_ids': list(record.candidate_ids)}]
    if j is not None:
        events.extend([{'type': 'PARTNER_SELECTED', 'initiator': i, 'partner': j},
                       {'type': 'ARGUMENT_PRESENTED', 'sender': i, 'recipient': j,
                        'phase': 'P2', 'message': record.initial_message}])
    if record.reply is not None:
        events.append({'type': 'ARGUMENT_PRESENTED', 'sender': j, 'recipient': i,
                       'phase': 'P3', 'message': record.reply})
    for agent_id in record.committed_ids:
        old, new = record.before[agent_id], record.after[agent_id]
        events.append({'type': 'VALID_UPDATE', 'agent_id': agent_id,
                       'numeric_changed': old.opinion != new.opinion,
                       'text_changed': old.semantic_opinion != new.semantic_opinion})
    for attempt in record.attempts:
        if attempt.error is not None:
            events.append({'type': 'GENERATION_FAILED', 'phase': attempt.phase,
                           'agent_id': attempt.agent_id, 'attempt': attempt.attempt,
                           'error_type': attempt.error_type})
    events.append({'type': 'INTERACTION_' + record.status.upper(),
                   'failed_phase': record.failed_phase})
    return events


class JSONLEventLog:
    """Create a new log, never overwrite a previous replica. Flush each record.

    This is not a resumable checkpoint or an atomic transaction with the engine.
    """
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._file = None

    def __enter__(self):
        self._file = self.path.open('x', encoding='utf-8')
        return self

    def __exit__(self, *exc):
        self._file.close()
        self._file = None

    def write(self, kind: str, payload):
        if self._file is None:
            raise RuntimeError('Event log is not open')
        line = json.dumps({'schema_version': SCHEMA_VERSION, 'kind': kind,
                           'data': json_value(payload)}, ensure_ascii=False, allow_nan=False)
        self._file.write(line + '\n')
        self._file.flush()
        os.fsync(self._file.fileno())

    def initialization(self, outcome: InitializationResult | InitializationError):
        if isinstance(outcome, InitializationError):
            self.write('initialization_failed', {'failed_agent_id': outcome.failed_agent_id,
                       'partial_agents': outcome.partial_agents, 'attempts': outcome.attempts})
        elif isinstance(outcome, InitializationResult):
            self.write('initialization_completed', outcome)
        else:
            raise TypeError('Expected initialization outcome')

    def interaction(self, record: InteractionRecord):
        self.write('interaction', {'record': record, 'events': interaction_events(record)})
