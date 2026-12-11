import json
from fractions import Fraction
import pytest
from opinion_dynamics.llm.events import JSONLEventLog, interaction_events
from opinion_dynamics.llm.runner import run_until
from opinion_dynamics.llm.validation import parse_initialization
from opinion_dynamics.llm.initialization import InitializationError
from test_llm_initialization import run, FakeClient
from test_llm_scheduler import make, P1, P2, P3


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_exact_horizon(tmp_path):
    s,c=make([P1,P2,P3]); p=tmp_path/'run.jsonl'
    with JSONLEventLog(p) as log:
        out=run_until(s, 1, log)
    assert out['actual_time']==1 and out['overshoot']==0
    rows=read(p)
    assert [r['kind'] for r in rows]==['run_started','interaction','run_finished']
    assert rows[1]['data']['record']['normalized_time']=={'numerator':1,'denominator':1}
    assert rows[1]['data']['record']['after']['agents']['2']['opinion']==.6
    assert rows[1]['data']['record']['attempts'][0]['result']['content']==P1


def test_overshoot_after_failed_selection(tmp_path):
    s,c=make(['bad',P1,P2,P3]); p=tmp_path/'run.jsonl'
    # With two agents, a one-activation failure then a pair crosses target 2.
    # The second initiator is also 1 for Random(1).
    with JSONLEventLog(p) as log:
        out=run_until(s, 1, log)
    assert out['actual_time']==Fraction(3,2) and out['overshoot']==Fraction(1,2)
    assert out['steps']==2 and out['completed_interactions']==1
    assert out['interaction_inference_calls']==4
    assert len(c.calls)==4


@pytest.mark.parametrize('bad',[0,-1,True,0.5,Fraction(1,3)])
def test_invalid_horizon_before_inference(tmp_path,bad):
    s,c=make([])
    with JSONLEventLog(tmp_path/'run.jsonl') as log:
        with pytest.raises(ValueError): run_until(s,bad,log)
    assert not c.calls


def test_partial_exposure_and_update(tmp_path):
    s,c=make([P1,P2,'bad']); record=s.step(); events=interaction_events(record)
    assert [(e['sender'],e['recipient']) for e in events if e['type']=='ARGUMENT_PRESENTED']==[(1,2),(2,1)]
    assert [e['agent_id'] for e in events if e['type']=='VALID_UPDATE']==[2]
    assert events[-1]['type']=='INTERACTION_PARTIAL'
    assert any(e['type']=='GENERATION_FAILED' and e['phase']=='P3' for e in events)


def test_failed_selection_public_only():
    s,c=make(['bad']); events=interaction_events(s.step())
    assert events[0]['type']=='PUBLIC_OPINIONS_PRESENTED'
    assert not any(e['type'] in ('ARGUMENT_PRESENTED','VALID_UPDATE','PARTNER_SELECTED') for e in events)


def test_semantic_only_update():
    s,c=make([P1,'{"stance":0.8,"opinion":"new B","message":"argument B"}',P3])
    updates=[e for e in interaction_events(s.step()) if e['type']=='VALID_UPDATE']
    assert updates[0]['numeric_changed'] is False and updates[0]['text_changed'] is True


def test_initialization_success_and_failure(tmp_path):
    p=tmp_path/'init.jsonl'
    out=run(FakeClient(['{"opinion":"a"}','{"opinion":"b"}']))
    with pytest.raises(InitializationError) as err:
        run(FakeClient(['{"opinion":"a"}','bad']),retries=0)
    with JSONLEventLog(p) as log: log.initialization(out); log.initialization(err.value)
    rows=read(p)
    assert rows[0]['data']['snapshot']['agents']['1']['opinion']==.2
    assert rows[1]['kind']=='initialization_failed'
    assert rows[1]['data']['partial_agents'][0]['id']==1
    assert rows[1]['data']['attempts'][-1]['result']['content']=='bad'


def test_never_overwrite(tmp_path):
    p=tmp_path/'run.jsonl'; p.write_text('old')
    with pytest.raises(FileExistsError):
        with JSONLEventLog(p): pass
    assert p.read_text()=='old'


def test_unexpected_error_aborts_and_preserves_partial_state(tmp_path):
    s,c=make([P1,P2,RuntimeError('bug')]); p=tmp_path/'run.jsonl'
    with JSONLEventLog(p) as log:
        with pytest.raises(RuntimeError,match='bug'): run_until(s,1,log)
    rows=read(p)
    assert rows[-1]['kind']=='run_aborted'
    assert rows[-1]['data']['state']['agents']['2']['opinion']==.6
    assert len(rows[-1]['data']['attempts'])==2


def test_resume_rejected(tmp_path):
    s,c=make([P1,P2,P3]); s.step()
    with JSONLEventLog(tmp_path/'run.jsonl') as log:
        with pytest.raises(ValueError,match='fresh'): run_until(s,2,log)


@pytest.mark.parametrize('bad',['{"opinion":NaN}','{"opinion":"a","opinion":"b"}','{"opinion":" "}'])
def test_strict_json(bad):
    with pytest.raises(ValueError): parse_initialization(bad)
