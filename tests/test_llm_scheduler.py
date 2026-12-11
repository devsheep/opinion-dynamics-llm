import json
from fractions import Fraction
from random import Random
import pytest
from opinion_dynamics.core.domain import Topology
from opinion_dynamics.llm.domain import LLMAgent, LLMStateSnapshot
from opinion_dynamics.llm.prompts import PromptBuilder
from opinion_dynamics.llm.scheduler import LLMScheduler
from opinion_dynamics.llm.client import InferenceTimeoutError, InferenceIncompleteError
from test_llm_initialization import FakeClient

P1 = '{"selected_agent":2,"message":"argument A"}'
P2 = '{"stance":0.6,"opinion":"new B","message":"argument B"}'
P3 = '{"stance":0.4,"opinion":"new A"}'


def make(outputs, retries=0, **kwargs):
    client = FakeClient(outputs)
    args = dict(initial=LLMStateSnapshot([LLMAgent(1,.2,'old A'), LLMAgent(2,.8,'old B')]),
                topology=Topology([1,2]), client=client, prompt_builder=PromptBuilder(),
                rng=Random(1), seed_for_attempt=lambda step, phase, attempt: 100*step+10*int(phase[1])+attempt,
                max_retries=retries)
    args.update(kwargs)
    return LLMScheduler(**args), client


def test_complete_sequential_interaction():
    s,c = make([P1,P2,P3])
    e = s.step()
    assert (e.initiator_id,e.partner_id,e.status,e.committed_ids)==(1,2,'completed',(2,1))
    assert e.before[2].opinion==.8 and e.after[2].opinion==.6 and e.after[1].opinion==.4
    assert e.after[2].semantic_opinion=='new B'
    assert s.activations==2 and s.normalized_time==1 and s.completed_interactions==1
    assert s.steps==1 and s.inference_calls==3
    assert [a.seed for a in e.attempts]==[110,120,130]
    assert 'argument A' in c.calls[1][0] and 'argument B' in c.calls[2][0]
    assert 'argument A' in c.calls[2][0]
    assert c.calls[0][2]['properties']['selected_agent']['enum']==[2]


@pytest.mark.parametrize('bad',['{}','not JSON','{"selected_agent":1,"message":"a"}',
    '{"selected_agent":true,"message":"a"}','{"selected_agent":2,"message":" "}',
    '{"selected_agent":2,"selected_agent":2,"message":"a"}'])
def test_invalid_selection(bad):
    s,c=make([bad]); e=s.step()
    assert e.status=='failed' and e.failed_phase=='P1' and e.partner_id is None
    assert s.activations==1 and s.normalized_time==Fraction(1,2)
    assert s.state==e.before and s.inference_calls==1
    assert e.attempts[0].result.content==bad


@pytest.mark.parametrize('bad',['{"stance":1.25,"opinion":"b","message":"r"}',
    '{"stance":true,"opinion":"b","message":"r"}',
    '{"stance":NaN,"opinion":"b","message":"r"}',
    '{"stance":0.6,"opinion":" ","message":"r"}',
    '{"stance":0.6,"opinion":"b","message":""}'])
def test_failed_response_preserves_both(bad):
    s,c=make([P1,bad]); e=s.step()
    assert e.failed_phase=='P2' and e.status=='failed' and e.initial_message=='argument A'
    assert e.reply is None and not e.committed_ids
    assert s.activations==2 and s.inference_calls==2 and s.state==e.before


def test_partial_retains_b_commit():
    s,c=make([P1,P2,'bad']); e=s.step()
    assert e.status=='partial' and e.failed_phase=='P3' and e.committed_ids==(2,)
    assert s.state[2].opinion==.6 and s.state[1].opinion==.2
    assert s.activations==2 and s.completed_interactions==0
    assert e.reply=='argument B'


def test_retries_do_not_advance_social_clock():
    s,c=make(['bad',P1,InferenceTimeoutError('timeout'),P2,'bad',P3], retries=1)
    e=s.step()
    assert e.status=='completed' and s.inference_calls==6 and s.activations==2
    assert [a.seed for a in e.attempts]==[110,111,120,121,130,131]
    assert [a.attempt for a in e.attempts]==[0,1,0,1,0,1]
    assert c.calls[0][0]==c.calls[1][0] and c.calls[2][0]==c.calls[3][0]
    assert e.attempts[2].error_type=='InferenceTimeoutError'


def test_incomplete_response_diagnostics():
    s,c=make([InferenceIncompleteError('length',response_data={'message':{'content':'partial'}})])
    e=s.step(); assert 'partial' in e.attempts[0].error_response


def test_second_step_and_snapshot_isolation():
    s,c=make([P1,P2,P3,P1,P2,P3]); e1=s.step(); e2=s.step()
    assert e2.before==e1.after and s.steps==2 and s.activations==4
    assert s.inference_calls==6 and s.completed_interactions==2
    assert s.initial_state[2].opinion==.8 and s.records==(e1,e2)


def test_semantic_only_update_is_committed():
    s,c=make([P1,'{"stance":0.8,"opinion":"new B","message":"r"}',P3])
    e=s.step(); assert e.after[2].opinion==e.before[2].opinion
    assert e.after[2].semantic_opinion!='old B' and 2 in e.committed_ids


def test_programming_error_propagates_and_prevents_resume():
    s,c=make([P1,P2,RuntimeError('bug')]);
    with pytest.raises(RuntimeError,match='bug'): s.step()
    assert s.state[2].opinion==.6
    with pytest.raises(RuntimeError,match='stopped'): s.step()


@pytest.mark.parametrize('bad',[-1,True,1.5])
def test_invalid_retry_limit(bad):
    with pytest.raises(ValueError): make([],retries=bad)


def test_topology_mismatch():
    with pytest.raises(ValueError): make([],topology=Topology([1,3]))


def test_single_agent_rejected():
    with pytest.raises(ValueError): make([],initial=LLMStateSnapshot([LLMAgent(1,.5,'a')]),topology=Topology([1]))
