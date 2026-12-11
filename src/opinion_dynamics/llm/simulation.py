"""M27: single-replica integration. No final experimental protocol is assumed."""
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import platform
from random import Random
from statistics import mean, pvariance
import csv

from opinion_dynamics.core.domain import StateSnapshot, Topology
from opinion_dynamics.llm.client import InferenceConfig, LLMClient, OllamaClient
from opinion_dynamics.llm.events import JSONLEventLog
from opinion_dynamics.llm.initialization import initialize_population, InitializationError
from opinion_dynamics.llm.prompts import PromptBuilder, PROMPT_VERSION, DEFAULT_TOPIC
from opinion_dynamics.llm.runner import run_until
from opinion_dynamics.llm.scheduler import LLMScheduler

SEED_VERSION = 'sha256-v1'


def derive_seed(master_seed: int, stream: str, *coordinates: int | str) -> int:
    """Stable derivation (not Python hash); 31-bit for Ollama interoperability.

    Stream separation is logical, not a guarantee of statistical independence.
    Finite seed space permits collisions.
    """
    if type(master_seed) is not int:
        raise TypeError('master_seed must be an integer')
    payload = json.dumps([SEED_VERSION, master_seed, stream, *coordinates],
                         ensure_ascii=True, separators=(',', ':')).encode('ascii')
    return int.from_bytes(sha256(payload).digest()[:8], 'big') % (2**31)


@dataclass(frozen=True)
class SimulationConfig:
    inference: InferenceConfig
    master_seed: int
    horizon: int | Fraction
    max_retries: int

    def validate(self, n: int):
        if type(self.master_seed) is not int:
            raise TypeError('master_seed must be an integer')
        if type(self.max_retries) is not int or self.max_retries < 0:
            raise ValueError('max_retries must be a non-negative integer')
        cfg = self.inference
        if not isinstance(cfg.model, str) or not cfg.model.strip():
            raise ValueError('Model name required')
        for name in ('temperature', 'top_p', 'timeout'):
            value = getattr(cfg, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
                raise ValueError(f'Invalid {name}')
        if cfg.temperature < 0 or not 0 < cfg.top_p <= 1 or cfg.timeout <= 0:
            raise ValueError('Invalid inference sampling or timeout settings')
        for name in ('top_k', 'num_ctx', 'num_predict'):
            value = getattr(cfg, name)
            if type(value) is not int or value < (0 if name == 'top_k' else 1):
                raise ValueError(f'Invalid {name}')
        if n < 2:
            raise ValueError('At least two agents required')
        if type(self.horizon) not in (int, Fraction) or self.horizon <= 0 or (Fraction(self.horizon)*n).denominator != 1:
            raise ValueError('Positive horizon on activation grid required')


def run_replica(initial: StateSnapshot, config: SimulationConfig, path: str | Path,
                *, client: LLMClient | None = None, base_url: str = 'http://localhost:11434'):
    """Use exactly the supplied numerical initial state, suitable for pairing."""
    topology = Topology(initial.opinions)
    config.validate(len(topology.agent_ids))
    builder = PromptBuilder()
    master = config.master_seed
    schedule_seed = derive_seed(master, 'scheduling')
    candidate_seed = derive_seed(master, 'candidate_order')
    injected = client is not None
    if client is None:
        client = OllamaClient(config.inference, base_url)
    with JSONLEventLog(path) as log:
        log.write('replica_config', {'config': config, 'seed_version': SEED_VERSION,
                   'schedule_seed': schedule_seed, 'candidate_seed': candidate_seed,
                   'prompt_version': PROMPT_VERSION, 'topic': DEFAULT_TOPIC,
                   'numeric_initial': initial, 'topology': topology,
                   'python': platform.python_version(), 'client_type': type(client).__name__,
                   'injected_client': injected, 'base_url': None if injected else base_url})
        try:
            outcome = initialize_population(initial, topology, client,
                build_prompt=builder.initialization, max_retries=config.max_retries,
                seed_for_attempt=lambda agent, attempt: derive_seed(master, 'initialization', agent, attempt))
        except InitializationError as exc:
            log.initialization(exc)
            raise
        log.initialization(outcome)
        scheduler = LLMScheduler(outcome.snapshot, topology, client, prompt_builder=builder,
            rng=Random(schedule_seed), candidate_rng=Random(candidate_seed),
            max_retries=config.max_retries,
            seed_for_attempt=lambda step, phase, attempt: derive_seed(master, 'interaction', step, phase, attempt))
        summary = run_until(scheduler, config.horizon, log)
        log.write('replica_summary', {'initialization_inference_calls': len(outcome.attempts),
                  'total_inference_calls': len(outcome.attempts)+scheduler.inference_calls})
    return summary


def export_numeric_trajectory(log_path: str | Path, csv_path: str | Path):
    """Export numeric snapshots from complete JSONL records; descriptive only.

    One row per agent per step; time is exact as numerator/denominator.
    No interpolation, no echo-chamber metric and no causal inference.
    """
    rows = []
    with Path(log_path).open(encoding='utf-8') as f:
        for line in f:
            event = json.loads(line)
            if event['kind'] == 'run_started':
                rows.append((0, {'numerator':0,'denominator':1}, event['data']['initial_state']))
            elif event['kind'] == 'interaction':
                r = event['data']['record']
                rows.append((r['step'], r['normalized_time'], r['after']))
    if not rows:
        raise ValueError('No initialized run in log')
    with Path(csv_path).open('x', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['step','time_numerator','time_denominator','agent_id','stance','population_mean','population_variance'])
        for step, t, state in rows:
            agents = state['agents']
            values = [a['opinion'] for a in agents.values()]
            m, v = mean(values), pvariance(values)
            for agent in agents.values():
                writer.writerow([step,t['numerator'],t['denominator'],agent['id'],agent['opinion'],m,v])


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--initial', required=True, type=Path, help='JSON object mapping integer IDs to stances')
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--master-seed', required=True, type=int)
    p.add_argument('--horizon', required=True, type=Fraction)
    p.add_argument('--max-retries', required=True, type=int)
    p.add_argument('--model', required=True)
    p.add_argument('--temperature', required=True, type=float)
    p.add_argument('--top-k', required=True, type=int)
    p.add_argument('--top-p', required=True, type=float)
    p.add_argument('--num-ctx', required=True, type=int)
    p.add_argument('--num-predict', required=True, type=int)
    p.add_argument('--timeout', required=True, type=float)
    p.add_argument('--base-url', default='http://localhost:11434')
    args = p.parse_args()
    raw = json.loads(args.initial.read_text(encoding='utf-8'))
    if not isinstance(raw, dict) or any(str(int(k)) != k for k in raw):
        p.error('--initial must map canonical integer ID strings to stances')
    if args.output.suffix.lower() != '.jsonl':
        p.error('--output must end with .jsonl')
    initial = StateSnapshot({int(k):v for k,v in raw.items()})
    config = SimulationConfig(InferenceConfig(args.model,args.temperature,args.top_k,args.top_p,
        args.num_ctx,args.num_predict,args.timeout),args.master_seed,args.horizon,args.max_retries)
    print(run_replica(initial,config,args.output,base_url=args.base_url))
    export_numeric_trajectory(args.output,args.output.with_suffix('.csv'))
