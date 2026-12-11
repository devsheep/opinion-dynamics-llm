"""Verifica end-to-end con stub: nessuna legge scientifica concreta."""
from collections import Counter
from fractions import Fraction
from random import Random
import json
import pytest

from opinion_dynamics.demos.demo import DemoSwap, DemoRotate, run_demo
from opinion_dynamics.core.domain import Topology, StateSnapshot, UpdateBatch
from opinion_dynamics.classical.events import EventCollector, InteractionEvent
from opinion_dynamics.classical.opinion_model import UpdateResult
from opinion_dynamics.classical.observations import ObservationPolicy, ObservationRule, StatsCollector
from opinion_dynamics.classical.scheduler import Scheduler
from opinion_dynamics.classical.scheduling import PairwiseDynamics, SynchronousDynamics
from opinion_dynamics.classical.verification import verify_completed_run


@pytest.mark.parametrize('kind', ['pairwise', 'global'])
@pytest.mark.parametrize('n', [4, 5])
def test_full_run_against_independent_expected_states(tmp_path, kind, n):
    ids = tuple(10+3*i for i in range(n))
    initial = {i: k/(n-1) for k,i in enumerate(ids)}
    rng = Random(53)
    reference_rng = Random(53)
    size = 2 if kind == 'pairwise' else n
    dynamics = (PairwiseDynamics(DemoSwap(), rng) if kind == 'pairwise'
                else SynchronousDynamics(DemoRotate()))
    q = Fraction(size, n)
    policy = ObservationPolicy([ObservationRule('mean', q),
                                ObservationRule('variance', q),
                                ObservationRule('exposure_counts', q, q)])
    motor = Scheduler(initial, Topology(ids), dynamics, policy)
    expected = initial.copy()
    states = [StateSnapshot(expected)]
    counts = Counter()
    for k in range(1, int(2/q)+1):
        if kind == 'pairwise':
            i,j = reference_rng.sample(ids, 2)
            participants = (i,j)
            new = expected | {i: expected[j], j: expected[i]}
            exposures = {i:[j], j:[i]}
        else:
            participants = ids
            new = {i: expected[ids[(idx+1)%n]] for idx,i in enumerate(ids)}
            exposures = {i: [ids[(idx+1)%n]] for idx,i in enumerate(ids)}
        motor.step()
        event = motor.events[-1]
        assert event.participants == participants
        assert event.exposures == exposures
        assert event.updates == {i: new[i] for i in participants}
        assert event.normalized_time == k*q
        expected = new
        states.append(StateSnapshot(expected))
        assert motor.state == states[-1]
        counts.update((source, receiver) for receiver, sources in exposures.items() for source in sources)
        assert motor.observations[-1].value == tuple(sorted((s,r,1) for r,ss in exposures.items() for s in ss))
    assert motor.normalized_time == 2 and motor.activations == 2*n
    path = tmp_path/'log.json'
    motor.save_events(path)
    archive = EventCollector.load(path)
    verify_completed_run(archive, 2, size)
    assert list(archive.replay()) == list(enumerate(states))
    assert archive.exposure_counts() == counts
    assert StatsCollector.from_events(policy, archive, size).observations == motor.observations
    assert motor.initial_state == states[0]


def test_completion_check_rejects_clean_but_incomplete():
    initial = {0:.2,1:.8}
    motor = Scheduler(initial, Topology(initial), PairwiseDynamics(DemoSwap(), Random(1)))
    archive = EventCollector(motor.initial_state, Topology(initial))
    assert not archive.failed
    with pytest.raises(ValueError, match='Numero di batch'):
        verify_completed_run(archive, 2, 2)
    verify_completed_run(archive, 0, 2)


def test_completion_check_rejects_failed():
    archive = EventCollector(StateSnapshot({0:.5}), Topology([0]))
    archive.mark_failed()
    with pytest.raises(ValueError, match='fallita'):
        verify_completed_run(archive, 0, 1)


def test_completion_check_rejects_mixed_batch_sizes():
    values = {0:.1,1:.4,2:.9}
    archive = EventCollector(StateSnapshot(values), Topology(values))
    for step, ids, time in [(1,[0],Fraction(1,3)),(2,[0,1,2],Fraction(4,3))]:
        archive.record(InteractionEvent(step,time,UpdateBatch(ids),
                       UpdateResult({i:values[i] for i in ids},{i:[] for i in ids})))
    with pytest.raises(ValueError, match='protocollo'):
        verify_completed_run(archive, Fraction(4,3), 2)


def test_demo_archives_and_manifest(tmp_path):
    folder = tmp_path/'demo'
    manifest = run_demo(folder)
    assert manifest == json.loads((folder/'demo_manifest.json').read_text())
    assert manifest['purpose'] == 'integration_demo_only'
    for name, expected_steps in [('pairwise_stub',4),('global_stub',2)]:
        row = manifest['runs'][name]
        assert row['steps'] == expected_steps
        assert row['activations'] == 8 and row['normalized_time'] == '2'
        archive = EventCollector.load(folder/row['archive'])
        verify_completed_run(archive, 2, row['batch_size'])
        assert archive.state_at(expected_steps).opinions == dict(row['final_opinions'])
    with pytest.raises(FileExistsError):
        run_demo(folder)
