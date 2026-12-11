"""M11.3: confronto didattico HK con gli archivi Deffuant di M10.3."""
import argparse
import json
import platform
from fractions import Fraction
from pathlib import Path
from statistics import mean, pvariance

from opinion_dynamics.core.domain import Topology
from opinion_dynamics.classical.events import EventCollector
from opinion_dynamics.classical.hk import HKDynamics
from opinion_dynamics.classical.scheduler import Scheduler
from opinion_dynamics.classical.verification import verify_completed_run


def describe(archive, horizon, batch_size):
    verify_completed_run(archive, horizon, batch_size)
    initial = archive.initial_state.opinions
    group = {i: x < .5 for i, x in initial.items()}
    samples = []
    pre = dict(initial)
    first_unchanged = None
    events = archive.events
    for step, state in archive.replay():
        if step == 0:
            time = 0
        else:
            event = events[step-1]
            time = event.normalized_time
            if first_unchanged is None and all(pre[i] == x for i, x in event.updates.items()):
                first_unchanged = step
            pre.update(event.updates)
        if time in (0, 1, 2, 3, 5, 10, 25, 50, 100):
            samples.append({'time': int(time), 'opinions': list(state.opinions.items()),
                            'mean': mean(state.opinions.values()), 'variance': pvariance(state.opinions.values())})
    windows = []
    for start, end in [(0, 1), (0, 10), (90, 100), (0, 100)]:
        counts = [(source, receiver) for e in events if start < e.normalized_time <= end
                  for receiver, sources in e.exposures.items() for source in sources]
        windows.append({'start': start, 'end': end, 'exposures': len(counts),
                        'cross_group_exposures': sum(group[i] != group[j] for i,j in counts),
                        'distinct_undirected_pairs': len({tuple(sorted(pair)) for pair in counts})})
    return {'samples': samples, 'windows': windows, 'batches': len(archive.events),
            'activations': len(archive.events)*batch_size,
            'first_unchanged_batch': first_unchanged}


def run(output, deffuant_dir):
    prior = json.loads((deffuant_dir / 'summary.json').read_text(encoding='utf-8'))
    initial = dict(prior['initial_opinions'])
    horizon = prior['horizon']
    output.mkdir(parents=True, exist_ok=False)
    results = {'purpose': 'didactic_only', 'python': platform.python_version(),
               'horizon': horizon, 'initial_opinions': list(initial.items()),
               'group_definition': prior['group_definition'], 'deffuant_seed': prior['seed'],
               'deffuant_mu': prior['mu'], 'runs': []}
    for r in prior['runs']:
        epsilon = r['epsilon']
        d = EventCollector.load(deffuant_dir / r['archive'])
        assert dict(d.initial_state.opinions) == initial
        engine = Scheduler(initial, Topology(initial), HKDynamics(epsilon))
        engine.run_until(horizon)
        name = f'epsilon_{epsilon:g}.json'
        engine.save_events(output / name)
        hk = EventCollector.load(output / name)
        assert hk.state_at(engine.step_count) == engine.state
        results['runs'].append({'epsilon': epsilon, 'hk_archive': name,
                                'deffuant_archive': r['archive'],
                                'hk': describe(hk, horizon, len(initial)),
                                'deffuant': describe(d, horizon, 2)})
    # Controllo matematico indipendente della soglia al bordo, non un nuovo modello del motore.
    rational = {i: Fraction(str(x)) for i, x in initial.items()}
    epsilon = Fraction(3, 10)
    exact = rational.copy()
    for step in range(1, horizon + 1):
        exact = {i: mean(y for y in exact.values() if abs(x-y) <= epsilon)
                 for i, x in exact.items()}
        if len(set(exact.values())) == 1:
            break
    results['boundary_diagnostic'] = {
        'purpose': 'independent_exact_arithmetic_check_not_simulator',
        'epsilon': '3/10', 'example_pair': [1, 4],
        'float_distance': abs(initial[1] - initial[4]),
        'exact_distance': str(abs(rational[1] - rational[4])),
        'iterations': step, 'exact_consensus': len(set(exact.values())) == 1,
        'opinions': [[i, str(x)] for i, x in exact.items()]}
    (output / 'summary.json').write_text(json.dumps(results, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('runs/hk_demo_output'))
    p.add_argument('--deffuant-dir', type=Path, default=Path('examples/classical/deffuant_demo_output'))
    args = p.parse_args()
    run(args.output, args.deffuant_dir)
