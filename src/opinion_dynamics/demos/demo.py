"""Smoke test eseguibile: dinamiche fittizie, NON Deffuant o HK.

Non usare i dati prodotti come risultati scientifici.
"""
import argparse
import json
import platform
from pathlib import Path
from random import Random

from opinion_dynamics.core.domain import Topology
from opinion_dynamics.classical.events import EventCollector
from opinion_dynamics.classical.observations import ObservationPolicy, ObservationRule, StatsCollector, final_summary
from opinion_dynamics.classical.opinion_model import PairwiseOpinionModel, SynchronousOpinionModel, UpdateResult
from opinion_dynamics.classical.scheduler import Scheduler
from opinion_dynamics.classical.scheduling import PairwiseDynamics, SynchronousDynamics
from opinion_dynamics.classical.verification import verify_completed_run


class DemoSwap(PairwiseOpinionModel):
    """Scambia due valori per rendere verificabile il commit bilaterale."""
    def _compute_updates(self, batch, state, topology):
        i, j = batch.participants
        return UpdateResult({i: state[j], j: state[i]}, {i: [j], j: [i]})


class DemoRotate(SynchronousOpinionModel):
    """Ruota i valori per rendere verificabile la pubblicazione globale."""
    def _compute_updates(self, batch, state, topology):
        ids = batch.participants
        sources = {i: ids[(k+1) % len(ids)] for k, i in enumerate(ids)}
        return UpdateResult({i: state[j] for i, j in sources.items()},
                            {i: [j] if i != j else [] for i, j in sources.items()})


def run_demo(output: Path, seed: int = 42) -> dict:
    output = Path(output)
    # Non sovrascrivere accidentalmente dati di esecuzioni precedenti.
    output.mkdir(parents=True, exist_ok=False)
    initial = {10: .125, 20: .375, 30: .625, 40: .875}
    horizon = 2
    policy = ObservationPolicy([ObservationRule('mean', 1),
                                ObservationRule('variance', 1),
                                ObservationRule('exposure_counts', 1, 1)])
    manifest = {'purpose': 'integration_demo_only', 'python': platform.python_version(),
                'implementation': platform.python_implementation(),
                'horizon': horizon, 'population': len(initial),
                'observations': [{'metric': r.metric, 'every': str(r.every),
                                  'window': None if r.window is None else str(r.window)}
                                 for r in policy.rules], 'runs': {}}
    for name, dynamics, size in (
        ('pairwise_stub', PairwiseDynamics(DemoSwap(), Random(seed)), 2),
        ('global_stub', SynchronousDynamics(DemoRotate()), len(initial)),
    ):
        motor = Scheduler(initial, Topology(initial), dynamics, policy)
        state = motor.run_until(horizon)
        path = output / f'{name}.json'
        motor.save_events(path)
        archive = EventCollector.load(path)
        verify_completed_run(archive, horizon, size)
        if (archive.state_at(motor.step_count) != state
                or StatsCollector.from_events(policy, archive, size).observations != motor.observations
                or final_summary(archive) != motor.final_summary()):
            raise RuntimeError('Incoerenza tra esecuzione e replay')
        manifest['runs'][name] = {
            'model': type(dynamics.model).__name__, 'policy': type(dynamics.policy).__name__,
            'archive': path.name, 'batch_size': size, 'steps': motor.step_count,
            'activations': motor.activations, 'normalized_time': str(motor.normalized_time),
            'seed_scheduling': seed if size == 2 else None,
            'rng': 'random.Random / Mersenne Twister' if size == 2 else None,
            'exposures': sum(archive.exposure_counts().values()),
            'structural_verification': 'passed',
            'final_opinions': [[i, value] for i, value in state.opinions.items()],
        }
    (output / 'demo_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('runs/demo_output'))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    result = run_demo(args.output, args.seed)
    print('DEMO TECNICA - NON RISULTATI SCIENTIFICI')
    for name, run in result['runs'].items():
        print(f"{name}: step={run['steps']}, A={run['activations']}, "
              f"tau={run['normalized_time']}, esposizioni={run['exposures']}")
    print(f'Archivi e manifest: {args.output}')
