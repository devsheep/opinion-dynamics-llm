"""M25: sequential reciprocal interactions, individual commits, exact social clock.

The caller supplies separate scheduling randomness and inference seeds. No
horizon policy is imposed here. Records are in-memory; llm_runner persists them.
"""
from dataclasses import dataclass
from fractions import Fraction
import json
from random import Random
from typing import Callable, Literal

from opinion_dynamics.core.domain import Topology
from opinion_dynamics.llm.client import LLMClient, InferenceError, InferenceResult
from opinion_dynamics.llm.domain import LLMStateSnapshot
from opinion_dynamics.llm.prompts import PromptBuilder, selection_schema, update_schema
from opinion_dynamics.llm.validation import parse_selection, parse_update

Phase = Literal['P1', 'P2', 'P3']
Status = Literal['completed', 'partial', 'failed']


@dataclass(frozen=True, slots=True)
class InferenceAttempt:
    phase: Phase
    agent_id: int
    attempt: int
    seed: int
    prompt: str
    schema_json: str
    result: InferenceResult | None = None
    error: str | None = None
    error_type: str | None = None
    error_response: str | None = None


@dataclass(frozen=True, slots=True)
class InteractionRecord:
    step: int
    initiator_id: int
    candidate_ids: tuple[int, ...]
    partner_id: int | None
    status: Status
    failed_phase: Phase | None
    activations: int  # increment for this step
    cumulative_activations: int
    normalized_time: Fraction
    before: LLMStateSnapshot
    after: LLMStateSnapshot
    initial_message: str | None
    reply: str | None
    committed_ids: tuple[int, ...]
    attempts: tuple[InferenceAttempt, ...]


class LLMScheduler:
    def __init__(self, initial: LLMStateSnapshot, topology: Topology,
                 client: LLMClient, *, prompt_builder: PromptBuilder,
                 rng: Random, seed_for_attempt: Callable[[int, Phase, int], int],
                 max_retries: int, candidate_rng: Random | None = None):
        initial.validate_against(topology)
        if len(initial.agents) < 2:
            raise ValueError('At least two agents are required')
        if type(max_retries) is not int or max_retries < 0:
            raise ValueError('max_retries must be a non-negative integer')
        self._initial = self._state = initial
        self._topology, self._client = topology, client
        self._builder, self._rng = prompt_builder, rng
        # Direct callers may omit this for backward compatibility. The integrated
        # runner always supplies a master-seed-derived independent stream.
        self._candidate_rng = candidate_rng if candidate_rng is not None else Random(0)
        if self._candidate_rng is rng:
            raise ValueError("Candidate and scheduling RNGs must be separate")
        self._seed_for_attempt, self._max_retries = seed_for_attempt, max_retries
        self._records: list[InteractionRecord] = []
        self._attempts: list[InferenceAttempt] = []
        self._activations = self._steps = self._calls = self._completed = 0
        self._broken = False

    @property
    def initial_state(self): return self._initial
    @property
    def state(self): return self._state
    @property
    def records(self): return tuple(self._records)
    @property
    def attempts(self): return tuple(self._attempts)
    @property
    def steps(self): return self._steps
    @property
    def step_count(self): return self._steps
    @property
    def activations(self): return self._activations
    @property
    def inference_calls(self): return self._calls
    @property
    def completed_interactions(self): return self._completed
    @property
    def normalized_time(self): return Fraction(self._activations, len(self._initial.agents))

    def _infer(self, phase: Phase, agent_id: int, prompt: str, schema: dict, parse):
        for attempt in range(self._max_retries + 1):
            seed = self._seed_for_attempt(self._steps, phase, attempt)
            if type(seed) is not int:
                raise TypeError('Inference seed must be an integer')
            base = (phase, agent_id, attempt, seed, prompt, json.dumps(schema))
            self._calls += 1
            try:
                result = self._client.infer(prompt, seed, schema)
            except InferenceError as exc:
                raw = getattr(exc, 'response_data', None)
                self._attempts.append(InferenceAttempt(*base, error=str(exc),
                    error_type=type(exc).__name__, error_response=json.dumps(raw) if raw is not None else None))
                continue
            try:
                value = parse(result.content)
            except (ValueError, TypeError) as exc:
                self._attempts.append(InferenceAttempt(*base, result=result,
                    error=str(exc), error_type=type(exc).__name__))
                continue
            self._attempts.append(InferenceAttempt(*base, result=result))
            return value
        return None

    def step(self) -> InteractionRecord:
        if self._broken:
            raise RuntimeError('Scheduler stopped after an unexpected error')
        # Do not silently resume after a programming error mid-interaction.
        try:
            return self._step()
        except Exception:
            self._broken = True
            raise

    def _step(self) -> InteractionRecord:
        before = self._state
        self._steps += 1
        start = len(self._attempts)
        i = self._rng.choice(self._topology.agent_ids)
        a = before[i]
        candidates = list(self._topology.neighbors(i))
        self._candidate_rng.shuffle(candidates)
        ids = tuple(candidates)
        self._activations += 1
        j = None
        msg = reply = None
        committed: list[int] = []
        count = 1

        def finish(status: Status, failed: Phase | None):
            if status == 'completed':
                self._completed += 1
            record = InteractionRecord(self._steps, i, ids, j, status, failed,
                count, self._activations, self.normalized_time, before, self._state,
                msg, reply, tuple(committed), tuple(self._attempts[start:]))
            self._records.append(record)
            return record

        selected = self._infer('P1', i,
            self._builder.selection(a, [before[k] for k in ids]),
            selection_schema(ids), lambda text: parse_selection(text, ids))
        if selected is None:
            return finish('failed', 'P1')
        j, msg = selected
        b = before[j]
        self._activations += 1
        count = 2
        response = self._infer('P2', j, self._builder.response(b, i, msg),
            update_schema(include_message=True), lambda text: parse_update(text, b, True))
        if response is None:
            return finish('failed', 'P2')
        new_b, reply = response
        self._state = self._state.with_agent(new_b)
        committed.append(j)
        final = self._infer('P3', i, self._builder.final_update(a, j, msg, reply),
            update_schema(), lambda text: parse_update(text, a, False))
        if final is None:
            return finish('partial', 'P3')
        new_a, _ = final
        self._state = self._state.with_agent(new_a)
        committed.append(i)
        return finish('completed', None)
