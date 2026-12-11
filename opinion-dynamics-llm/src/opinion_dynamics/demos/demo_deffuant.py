"""M10.3: confronto didattico appaiato, non protocollo sperimentale definitivo."""
import argparse
import json
import platform
from pathlib import Path
from random import Random
from statistics import mean, pvariance

from opinion_dynamics.classical.deffuant import DeffuantDynamics
from opinion_dynamics.core.domain import Topology
from opinion_dynamics.classical.events import EventCollector
from opinion_dynamics.classical.scheduler import Scheduler
from opinion_dynamics.classical.verification import verify_completed_run


def run(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    initial = {i: (2*i+1)/20 for i in range(10)}
    n, horizon, seed, mu = len(initial), 100, 42, .5
    times = (0, 10, 25, 50, 100)
    reference_pairs = None
    summary = {'purpose': 'didactic_only', 'python': platform.python_version(),
               'implementation': platform.python_implementation(), 'rng': 'random.Random (Mersenne Twister)',
               'seed': seed, 'mu': mu, 'horizon': horizon, 'initial_opinions': list(initial.items()),
               'group_definition': 'fixed initial opinion below 0.5 versus above 0.5', 'runs': []}
    for epsilon in (.125, .30, 1.):
        engine = Scheduler(initial, Topology(initial), DeffuantDynamics(epsilon, mu, Random(seed)))
        samples = []
        for t in times:
            engine.run_until(t)
            opinions = engine.state.opinions
            samples.append({'time': t, 'opinions': list(opinions.items()),
                            'mean': mean(opinions.values()), 'variance': pvariance(opinions.values())})
        filename = f'epsilon_{epsilon:g}.json'
        engine.save_events(output / filename)
        archive = EventCollector.load(output / filename)
        verify_completed_run(archive, horizon, 2)
        assert archive.state_at(engine.step_count) == engine.state
        pairs = tuple(tuple(sorted(event.participants)) for event in archive.events)
        if reference_pairs is None:
            reference_pairs = pairs
        else:
            assert pairs == reference_pairs, 'Paired scheduling mismatch'
        pre = dict(initial)
        changed = cross = cross_changed = blocked = cross_blocked = 0
        for event in archive.events:
            i, j = event.participants
            different_group = (initial[i] < .5) != (initial[j] < .5)
            change = any(pre[k] != v for k, v in event.updates.items())
            forbidden = not abs(pre[i]-pre[j]) < epsilon
            cross += different_group
            changed += change
            cross_changed += different_group and change
            blocked += forbidden
            cross_blocked += different_group and forbidden
            pre.update(event.updates)
        summary['runs'].append({'epsilon': epsilon, 'archive': filename, 'samples': samples,
            'encounters': len(pairs), 'distinct_pairs': len(set(pairs)), 'exposures': sum(archive.exposure_counts().values()),
            'changed_encounters': changed, 'blocked_encounters': blocked, 'cross_group_encounters': cross,
            'cross_group_changed': cross_changed, 'cross_group_blocked': cross_blocked,
            'max_final_gap_within_initial_groups': max(max(pre[i] for i in group)-min(pre[i] for i in group) for group in (range(5), range(5,10)))})
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    print('Three completed runs; identical pair sequence verified.')
    for r in summary['runs']:
        print(r['epsilon'], r['changed_encounters'], r['blocked_encounters'], r['cross_group_encounters'], r['cross_group_changed'], r['cross_group_blocked'], r['distinct_pairs'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('runs/deffuant_demo_output'))
    run(parser.parse_args().output)
