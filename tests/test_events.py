"""Verifica degli eventi e del replay; nessuna formula scientifica concreta."""
from fractions import Fraction
import json

import pytest

from opinion_dynamics.core.domain import StateSnapshot, Topology, UpdateBatch
from opinion_dynamics.classical.opinion_model import UpdateResult
from opinion_dynamics.classical.events import InteractionEvent, EventCollector
from opinion_dynamics.classical.scheduler import Scheduler
from opinion_dynamics.classical.scheduling import SynchronousDynamics
from test_scheduler import make_pair, IdentityPair, RotateGlobal, BrokenPair


def event(step=1, time=Fraction(2, 3)):
    return InteractionEvent(step, time, UpdateBatch([0, 1]),
                            UpdateResult({0: .3, 1: .7}, {0: [1], 1: [0]}))


def collector():
    return EventCollector(StateSnapshot({0: .1, 1: .9, 2: .4}), Topology([0, 1, 2]))


def test_event_copies_and_is_immutable():
    e = event()
    e.updates[0] = .9
    e.exposures[0].clear()
    assert e.updates[0] == .3 and e.exposures[0] == [1]
    with pytest.raises(AttributeError):
        e.step = 2


@pytest.mark.parametrize('step,time', [(0,Fraction(1)),(True,Fraction(1)),(1,Fraction(0)),(1,.5)])
def test_invalid_event_context(step,time):
    with pytest.raises(ValueError):
        event(step,time)


def test_invalid_event_participants():
    with pytest.raises(ValueError):
        InteractionEvent(1,Fraction(1),UpdateBatch([0,2]),event().result)


@pytest.mark.parametrize('step,time', [(2,Fraction(2,3)),(1,Fraction(1))])
def test_record_rejects_bad_chronology(step,time):
    c = collector()
    with pytest.raises(ValueError):
        c.record(event(step,time))
    assert c.events == ()
    c.record(event())
    assert len(c.events) == 1


def test_record_checks_topology():
    c = collector()
    e = InteractionEvent(1,Fraction(2,3),UpdateBatch([0,1]),UpdateResult({0:.3,1:.7},{0:[9],1:[0]}))
    with pytest.raises(ValueError):
        c.record(e)
    assert not c.events


def test_state_at_preserves_nonparticipants():
    c = collector()
    c.record(event())
    assert c.state_at(0) == c.initial_state
    assert c.state_at(1).opinions == {0:.3,1:.7,2:.4}
    with pytest.raises(ValueError):
        c.state_at(2)


def test_replay_matches_live_states(tmp_path):
    motor = make_pair({5:.2,3:.4,7:.9},seed=8)
    expected = [(0,motor.state)]
    for k in range(10):
        motor.step()
        expected.append((k+1,motor.state))
    path = tmp_path/'log.json'
    motor.save_events(path)
    loaded = EventCollector.load(path)
    assert loaded.events == motor.events
    assert list(loaded.replay()) == expected
    assert loaded.state_at(10) == motor.state
    assert loaded.topology.agent_ids == (5,3,7)
    assert loaded.events[-1].normalized_time == Fraction(20,3)


def test_no_change_still_recorded(tmp_path):
    motor = make_pair({0:.1,1:.9},IdentityPair())
    motor.run_until(3)
    assert len(motor.events) == 3
    assert all(e.updates == {0:.1,1:.9} for e in motor.events)
    path = tmp_path/'log.json'
    motor.save_events(path)
    assert EventCollector.load(path).exposure_counts() == {(0,1):3,(1,0):3}


def test_global_directed_counts(tmp_path):
    values = {0:.1,1:.4,2:.8}
    motor = Scheduler(values,Topology(values),SynchronousDynamics(RotateGlobal()))
    motor.run_until(2)
    path = tmp_path/'log.json'
    motor.save_events(path)
    c = EventCollector.load(path)
    assert c.exposure_counts() == {(1,0):2,(2,1):2,(0,2):2}
    assert c.state_at(2) == motor.state


def test_empty_exposures_and_empty_log(tmp_path):
    motor = Scheduler({0:.1},Topology([0]),SynchronousDynamics(RotateGlobal()))
    path = tmp_path/'log.json'
    motor.save_events(path)
    assert list(EventCollector.load(path).replay()) == [(0,motor.state)]
    motor.step()
    motor.save_events(path)
    c = EventCollector.load(path)
    assert c.events[0].exposures == {0:[]}
    assert not c.exposure_counts()


def test_model_failure_no_event(tmp_path):
    motor = make_pair({0:.1,1:.9},BrokenPair())
    with pytest.raises(ValueError):
        motor.step()
    path = tmp_path/'log.json'
    motor.save_events(path)
    c = EventCollector.load(path)
    assert motor.failed and c.failed and c.events == ()


def test_registration_failure_after_commit(monkeypatch,tmp_path):
    motor = make_pair({0:.1,1:.9})
    motor.step()
    def fail(*args):
        raise OSError('Errore di registrazione')
    monkeypatch.setattr(EventCollector,'record',fail)
    with pytest.raises(OSError):
        motor.step()
    assert motor.failed and motor.step_count == 2 and len(motor.events) == 1
    with pytest.raises(RuntimeError):
        motor.step()
    path = tmp_path/'log.json'
    motor.save_events(path)
    monkeypatch.undo()
    c = EventCollector.load(path)
    assert c.failed and len(c.events) == 1
    assert c.state_at(1) != motor.state
    with pytest.raises(RuntimeError):
        c.record(event(2,Fraction(2)))


@pytest.mark.parametrize('field,value', [('step',3),('normalized_time',[5,3]),('updates',[[0,.2],[0,.3],[1,.7]])])
def test_load_rejects_corrupted_event(tmp_path,field,value):
    c = collector()
    c.record(event())
    path = tmp_path/'log.json'
    c.save(path)
    data = json.loads(path.read_text())
    data['events'][0][field] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        EventCollector.load(path)
