"""M13.4: analisi di sensibilità didattica, non protocollo definitivo."""
import argparse
import json
import platform
from pathlib import Path
from random import Random
from statistics import mean, pvariance

from opinion_dynamics.classical.deffuant import DeffuantDynamics
from opinion_dynamics.core.domain import Topology
from opinion_dynamics.classical.events import EventCollector
from opinion_dynamics.classical.hk import HKDynamics
from opinion_dynamics.classical.scheduler import Scheduler
from opinion_dynamics.classical.verification import verify_completed_run


def run(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    initial_opinions = {agent_id: (2 * agent_id + 1) / 20 for agent_id in range(10)}
    topology = Topology(initial_opinions)
    epsilon_values = (0.125, 0.20, 0.30, 0.40, 1.0)
    seeds = tuple(range(10))
    horizon = 100
    mu = 0.5
    runs = []
    encounter_sequences = {}

    for epsilon in epsilon_values:
        configurations = [
            ('Deffuant', seed, DeffuantDynamics(epsilon, mu, Random(seed)), 2)
            for seed in seeds
        ]
        configurations.append(('HK', None, HKDynamics(epsilon), len(initial_opinions)))

        for model_name, seed, dynamics, batch_size in configurations:
            scheduler = Scheduler(initial_opinions, topology, dynamics)
            final_state = scheduler.run_until(horizon)
            filename = f'{model_name.lower()}_epsilon_{epsilon:g}_seed_{seed}.json'
            scheduler.save_events(output / filename)
            archive = EventCollector.load(output / filename)
            verify_completed_run(archive, horizon, batch_size)
            if archive.state_at(scheduler.step_count) != final_state:
                raise RuntimeError('Replay mismatch')
            if model_name == 'Deffuant':
                sequence = tuple(event.participants for event in archive.events)
                if seed in encounter_sequences and sequence != encounter_sequences[seed]:
                    raise RuntimeError('Scheduling mismatch across epsilon values')
                encounter_sequences[seed] = sequence
            final_opinions = list(final_state.opinions.values())
            runs.append({
                'model': model_name, 'epsilon': epsilon, 'seed': seed,
                'archive': filename, 'final_opinions': list(final_state.opinions.items()),
                'mean': mean(final_opinions), 'variance': pvariance(final_opinions),
                'diameter': max(final_opinions) - min(final_opinions),
                'batches': scheduler.step_count, 'activations': scheduler.activations,
            })

    summary = {
        'purpose': 'didactic_only', 'python': platform.python_version(),
        'rng': 'random.Random (Mersenne Twister)', 'initial_opinions': list(initial_opinions.items()),
        'initial_variance': pvariance(initial_opinions.values()),
        'epsilon_values': epsilon_values, 'seeds_deffuant': seeds,
        'mu_deffuant': mu, 'horizon': horizon, 'topology': 'complete',
        'numeric_convention': 'float; original strict Deffuant and inclusive HK thresholds',
        'runs': runs,
    }
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    print(f'{len(runs)} completed and replay-verified runs')
    for epsilon in epsilon_values:
        values = [run['variance'] for run in runs if run['model'] == 'Deffuant' and run['epsilon'] == epsilon]
        hk = next(run for run in runs if run['model'] == 'HK' and run['epsilon'] == epsilon)
        print(f'{epsilon:g}: D mean={mean(values):.9g}, min={min(values):.9g}, max={max(values):.9g}; HK={hk["variance"]:.9g}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('runs/sensitivity_output'))
    run(parser.parse_args().output)
