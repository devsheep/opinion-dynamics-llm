import csv
import json
from fractions import Fraction
from random import Random
import pytest
from opinion_dynamics.core.domain import StateSnapshot, Topology
from opinion_dynamics.llm.client import InferenceConfig
from opinion_dynamics.llm.domain import LLMAgent, LLMStateSnapshot
from opinion_dynamics.llm.prompts import PromptBuilder
from opinion_dynamics.llm.scheduler import LLMScheduler
from opinion_dynamics.llm.simulation import SimulationConfig, derive_seed, run_replica, export_numeric_trajectory
from opinion_dynamics.llm.initialization import InitializationError
from test_llm_initialization import FakeClient


def config():
    return SimulationConfig(InferenceConfig('fake',.7,40,.9,4096,128,10),42,1,0)


def fake_outputs():
    # Determine the first initiator using the same stream, not a hardcoded ID.
    i = Random(derive_seed(42,'scheduling')).choice((1,2))
    j = 3-i
    return ['{"opinion":"first"}','{"opinion":"second"}',
            json.dumps({'selected_agent':j,'message':'argument'}),
            '{"stance":0.6,"opinion":"new B","message":"reply"}',
            '{"stance":0.4,"opinion":"new A"}']


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_seed_stability_and_streams():
    assert derive_seed(42,'scheduling') == derive_seed(42,'scheduling')
    assert len({derive_seed(42,s) for s in ['scheduling','candidate_order','initialization','interaction']})==4
    assert derive_seed(42,'interaction',1,'P1',0)!=derive_seed(42,'interaction',1,'P1',1)


def test_integration_and_export(tmp_path):
    p=tmp_path/'run.jsonl'; c=FakeClient(fake_outputs())
    out=run_replica(StateSnapshot({1:.2,2:.8}),config(),p,client=c)
    assert out['actual_time']==1 and out['completed_interactions']==1
    rows=read(p)
    assert [r['kind'] for r in rows]==['replica_config','initialization_completed','run_started','interaction','run_finished','replica_summary']
    assert rows[-1]['data']['total_inference_calls']==5
    assert rows[0]['data']['injected_client'] is True
    assert rows[1]['data']['snapshot']['agents']['1']['opinion']==.2
    export_numeric_trajectory(p,tmp_path/'out.csv')
    with (tmp_path/'out.csv').open() as f: data=list(csv.DictReader(f))
    assert len(data)==4 and float(data[0]['population_mean'])==.5
    assert float(data[0]['population_variance'])==pytest.approx(.09)
    with pytest.raises(FileExistsError): export_numeric_trajectory(p,tmp_path/'out.csv')


def test_same_master_replays_fake_run(tmp_path):
    initial=StateSnapshot({1:.2,2:.8})
    for name in ['a','b']:
        run_replica(initial,config(),tmp_path/name,client=FakeClient(fake_outputs()))
    assert (tmp_path/'a').read_bytes()==(tmp_path/'b').read_bytes()


def test_initialization_failure_persisted(tmp_path):
    p=tmp_path/'failed'; c=FakeClient(['{"opinion":"ok"}','bad'])
    with pytest.raises(InitializationError): run_replica(StateSnapshot({1:.2,2:.8}),config(),p,client=c)
    assert [r['kind'] for r in read(p)]==['replica_config','initialization_failed']


def test_candidate_order_reproducible_retry_and_schema():
    ids=tuple(range(1,11)); initial=LLMStateSnapshot([LLMAgent(i,.5,'opinion') for i in ids])
    def run():
        c=FakeClient(['bad','bad','bad','bad'])
        s=LLMScheduler(initial,Topology(ids),c,prompt_builder=PromptBuilder(),rng=Random(7),
                       candidate_rng=Random(42),seed_for_attempt=lambda *args:42,max_retries=1)
        a,b=s.step(),s.step()
        assert c.calls[0][0]==c.calls[1][0]
        assert c.calls[0][2]['properties']['selected_agent']['enum']==list(a.candidate_ids)
        for r in (a,b): assert set(r.candidate_ids)==set(ids)-{r.initiator_id}
        assert a.candidate_ids!=tuple(sorted(a.candidate_ids))
        return a,b
    assert run()==run()


def test_invalid_horizon_before_initialization(tmp_path):
    from dataclasses import replace
    with pytest.raises(ValueError):
        run_replica(StateSnapshot({1:.2,2:.8}),replace(config(),horizon=Fraction(1,3)),tmp_path/'bad',client=FakeClient([]))
    assert not (tmp_path/'bad').exists()


def test_candidate_rng_does_not_change_initiator_sequence():
    ids=tuple(range(1,11)); initial=LLMStateSnapshot([LLMAgent(i,.5,'opinion') for i in ids])
    def run(candidate_seed):
        s=LLMScheduler(initial,Topology(ids),FakeClient(['bad']*10),prompt_builder=PromptBuilder(),
                       rng=Random(7),candidate_rng=Random(candidate_seed),
                       seed_for_attempt=lambda *args:42,max_retries=0)
        return [s.step() for _ in range(10)]
    a,b=run(1),run(2)
    assert [r.initiator_id for r in a]==[r.initiator_id for r in b]
    assert any(x.candidate_ids!=y.candidate_ids for x,y in zip(a,b))


def test_invalid_config_does_not_contact_client(tmp_path):
    from dataclasses import replace
    bad=replace(config(),inference=replace(config().inference,temperature=float('nan')))
    with pytest.raises(ValueError):
        run_replica(StateSnapshot({1:.2,2:.8}),bad,tmp_path/'bad',client=FakeClient([]))
    assert not (tmp_path/'bad').exists()
