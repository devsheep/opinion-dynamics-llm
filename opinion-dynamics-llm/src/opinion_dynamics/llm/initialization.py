"""M23: initialize a complete population or expose a diagnostic failure.

Prompt composition and seed derivation are injected by the caller. The
initializer does not decide the topic, stance anchors, or master-seed policy.
"""
from dataclasses import dataclass
import json
from typing import Callable

from opinion_dynamics.core.domain import StateSnapshot, Topology
from opinion_dynamics.llm.client import LLMClient, InferenceError, InferenceResult
from opinion_dynamics.llm.domain import LLMAgent, LLMStateSnapshot
from opinion_dynamics.llm.validation import parse_initialization


@dataclass(frozen=True, slots=True)
class InitializationAttempt:
    agent_id: int
    attempt: int  # zero-based; 0 is the initial request
    seed: int
    prompt: str
    result: InferenceResult | None = None
    error: str | None = None
    error_type: str | None = None
    error_response: str | None = None


@dataclass(frozen=True, slots=True)
class InitializationResult:
    snapshot: LLMStateSnapshot
    attempts: tuple[InitializationAttempt, ...]


class InitializationError(RuntimeError):
    def __init__(self, failed_agent_id: int, partial_agents: tuple[LLMAgent, ...],
                 attempts: tuple[InitializationAttempt, ...]):
        super().__init__(f'Initialization failed for agent {failed_agent_id}')
        self.failed_agent_id = failed_agent_id
        self.partial_agents = partial_agents
        self.attempts = attempts


def initialization_schema() -> dict:
    return {'type': 'object', 'properties': {'opinion': {'type': 'string'}},
            'required': ['opinion'], 'additionalProperties': False}


def initialize_population(
    initial: StateSnapshot,
    topology: Topology,
    client: LLMClient,
    *,
    build_prompt: Callable[[int, float], str],
    seed_for_attempt: Callable[[int, int], int],
    max_retries: int,
) -> InitializationResult:
    """Use at most 1 + max_retries requests per agent; never change a stance.

    Retries reuse the original prompt, with a caller-provided attempt seed.
    Only inference failures and invalid generated JSON are retried; programming
    and configuration errors propagate instead of being hidden.
    """
    if type(max_retries) is not int or max_retries < 0:
        raise ValueError('max_retries must be a non-negative integer')
    initial.validate_against(topology)
    agents: list[LLMAgent] = []
    attempts: list[InitializationAttempt] = []
    for agent_id, stance in initial.opinions.items():
        prompt = build_prompt(agent_id, stance)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError('Initialization prompt must be non-empty')
        for attempt in range(max_retries + 1):
            seed = seed_for_attempt(agent_id, attempt)
            if type(seed) is not int:
                raise TypeError('Inference seed must be an integer')
            result = None
            try:
                result = client.infer(prompt, seed, initialization_schema())
            except InferenceError as exc:
                raw = getattr(exc, 'response_data', None)
                attempts.append(InitializationAttempt(
                    agent_id, attempt, seed, prompt, result, str(exc),
                    type(exc).__name__, json.dumps(raw, ensure_ascii=False) if raw is not None else None))
                continue
            try:
                opinion = parse_initialization(result.content)
            except ValueError as exc:
                attempts.append(InitializationAttempt(
                    agent_id, attempt, seed, prompt, result, str(exc), type(exc).__name__))
                continue
            agents.append(LLMAgent(agent_id, stance, opinion))
            attempts.append(InitializationAttempt(agent_id, attempt, seed, prompt, result))
            break
        else:
            raise InitializationError(agent_id, tuple(agents), tuple(attempts))
    snapshot = LLMStateSnapshot(agents)
    snapshot.validate_against(topology)
    return InitializationResult(snapshot, tuple(attempts))
