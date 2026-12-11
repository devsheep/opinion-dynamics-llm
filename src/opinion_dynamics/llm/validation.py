"""Structural validation only: no numerical repair or semantic judgment."""
import json
from opinion_dynamics.llm.domain import LLMAgent


def unique_object(pairs: list[tuple]) -> dict:
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f'Duplicate JSON key: {key}')
        obj[key] = value
    return obj


def _reject_constant(value: str):
    raise ValueError(f'Invalid JSON constant: {value}')


def _object(content: str, keys: set[str]) -> dict:
    obj = json.loads(content, object_pairs_hook=unique_object,
                     parse_constant=_reject_constant)
    if not isinstance(obj, dict) or set(obj) != keys:
        raise ValueError(f'Expected exactly these fields: {sorted(keys)}')
    return obj


def _message(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Expected a non-empty string')
    return value


def parse_initialization(content: str) -> str:
    return _message(_object(content, {'opinion'})['opinion'])


def parse_selection(content: str, ids: tuple[int, ...]) -> tuple[int, str]:
    obj = _object(content, {'selected_agent', 'message'})
    partner = obj['selected_agent']
    if type(partner) is not int or partner not in ids:
        raise ValueError('Partner must be an available integer ID')
    return partner, _message(obj['message'])


def parse_update(content: str, agent: LLMAgent, reply: bool) -> tuple[LLMAgent, str | None]:
    obj = _object(content, {'stance', 'opinion', 'message'} if reply else {'stance', 'opinion'})
    # Both state components and reply must validate before commit.
    replacement = agent.with_opinion(obj['stance'], obj['opinion'])
    return replacement, _message(obj['message']) if reply else None
