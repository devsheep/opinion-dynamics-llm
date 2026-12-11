from fractions import Fraction
from random import Random
import numpy as np
import pytest
from opinion_dynamics.core.domain import StateSnapshot, Topology
from opinion_dynamics.analysis.metrics import PolarizationMeasure, scott_bandwidth, selectivity, network_metrics
from opinion_dynamics.analysis.windows import ObservationStep, classical_steps, llm_steps, summarize_windows
from opinion_dynamics.classical.scheduler import Scheduler
from opinion_dynamics.classical.events import EventCollector
from opinion_dynamics.classical.deffuant import DeffuantDynamics
from opinion_dynamics.classical.hk import HKDynamics
from opinion_dynamics.llm.simulation import run_replica
from test_llm_simulation import config, fake_outputs
from test_llm_initialization import FakeClient


def state(*values):
    return StateSnapshot(dict(enumerate(values, 1)))


def test_scott():
    assert scott_bandwidth(state(.2,.8)) == pytest.approx(np.std([.2,.8],ddof=1)*2**(-.2))
    with pytest.raises(ValueError): scott_bandwidth(state(.5,.5))


@pytest.mark.parametrize('c',[0,.5,1])
def test_consensus(c):
    assert PolarizationMeasure(.05)(state(c,c,c)) == 0


@pytest.mark.parametrize('values',[(0,1),(.2,.2,.8),(.01,.5,.99)])
def test_density_and_quadrature(values):
    m=PolarizationMeasure(.07)
    x,f,w=m.density(state(*values))
    assert np.dot(f,w)==pytest.approx(1)
    assert min(f)>=0
    brute=np.sum((w*f**1.5)[:,None]*(w*f)[None,:]*abs(x[:,None]-x[None,:]))
    assert m(state(*values))==pytest.approx(brute,abs=1e-12)


def test_reflection_symmetry():
    m=PolarizationMeasure(.08)
    assert m(state(0,.1,.7))==pytest.approx(m(state(1,.9,.3)))


def test_grid_convergence():
    s=state(.0,.1,.8,1)
    assert PolarizationMeasure(.08,grid_size=1001)(s)==pytest.approx(PolarizationMeasure(.08,grid_size=2001)(s),rel=1e-4)


def test_synthetic_polarization():
    m=PolarizationMeasure(.05)
    assert m(state(*([.2]*5+[.8]*5)))>m(state(*([.2]*8+[.8]*2)))
    assert m(state(*([.1]*5+[.9]*5)))>m(state(*([.3]*5+[.7]*5)))
    assert m(state(*([.2]*5+[.8]*5)))>m(state(*np.linspace(.05,.95,10)))


def test_selectivity():
    s=state(.2,.4,.6,.8)
    assert selectivity(s,2,[1,3,4],[4])==pytest.approx(-2/15)
    assert selectivity(s,2,[1,3,4],[1,3])==pytest.approx(1/15)
    assert selectivity(s,2,[1,3,4],[]) is None
    assert selectivity(s,2,[1,3,4],[1,3,4])==0
    with pytest.raises(ValueError): selectivity(s,2,[1,3,4],[2])


def test_network():
    s=state(.2,.2,.8,.8,.5)
    blank=network_metrics(s.opinions,{},s)
    assert blank['modularity'] is None and blank['active_nodes']==0
    r=network_metrics(s.opinions,{(1,2):2,(3,4):2},s)
    assert r['modularity']==pytest.approx(.5)
    assert r['active_nodes']==4 and r['interaction_count']==4
    assert r['within_community_distance']==0
    assert [5] in r['communities']


@pytest.mark.parametrize('model,dynamics',[('deffuant',DeffuantDynamics(0,.5,Random(9))),('hk',HKDynamics(.25))])
def test_classical_adapter(tmp_path,model,dynamics):
    s=state(.2,.4,.6,.8)
    sched=Scheduler(s.opinions,Topology(s.opinions),dynamics)
    while sched.normalized_time<2: sched.step()
    p=tmp_path/'events.json';sched.save_events(p)
    steps=list(classical_steps(EventCollector.load(p),model))
    r=summarize_windows(s,steps,PolarizationMeasure(.08),horizon=2,width=1)
    assert len(r['windows'])==2 and steps[-1].after==sched.state
    if model=='deffuant':
        assert sched.state==s and r['windows'][0]['interaction_count']==2
        assert r['windows'][0]['selection_count']==4
    else:
        assert r['windows'][0]['interaction_count']==3
        assert r['windows'][0]['selection_count']==4


def test_llm_adapter(tmp_path):
    s=state(.2,.8);p=tmp_path/'run.jsonl'
    run_replica(s,config(),p,client=FakeClient(fake_outputs()))
    initial,steps,target=llm_steps(p)
    assert initial==s and target==1 and len(steps)==1
    assert steps[0].scores==(0.,) and steps[0].edges==((1,2),)
    r=summarize_windows(s,steps,PolarizationMeasure(.08),horizon=1,width=1)
    assert r['windows'][0]['interaction_count']==1
    p.write_text('\n'.join(p.read_text().splitlines()[:-1])+'\n')
    with pytest.raises(ValueError): llm_steps(p)


def test_crossing_window_and_overshoot():
    s=state(.2,.4,.6,.8)
    steps=[ObservationStep(Fraction(3,4),s,(.1,),((1,2),)),
           ObservationStep(Fraction(5,4),s,(.2,),((1,2),)),
           ObservationStep(Fraction(7,4),s,(),(),1,1),
           ObservationStep(Fraction(9,4),s,(.3,),((1,2),))]
    r=summarize_windows(s,steps,PolarizationMeasure(.08),horizon=2,width=1)
    a,b=r['windows']
    assert a['actual_snapshot_time']=='3/4' and b['actual_snapshot_time']=='9/4'
    assert a['interaction_count']==1 and b['interaction_count']==2
    assert b['failed_exchanges']==1 and b['empty_selections']==1
    assert r['selectivity']==pytest.approx(.2)


def test_empty_window_and_incomplete():
    s=state(.2,.8); steps=[ObservationStep(Fraction(1),s,(),(),2,0)]
    r=summarize_windows(s,steps,PolarizationMeasure(.08),horizon=1,width=1)
    assert r['windows'][0]['selectivity'] is None and r['windows'][0]['modularity'] is None
    with pytest.raises(ValueError): summarize_windows(s,steps,PolarizationMeasure(.08),horizon=2,width=1)


@pytest.mark.parametrize('phase,expected_edges,expected_scores',[('P2',(),(0.,)),('P3',((1,2),),(0.,))])
def test_failed_llm_exchange(tmp_path,phase,expected_edges,expected_scores):
    outputs=fake_outputs()
    if phase=='P2': outputs=outputs[:3]+['bad']
    else: outputs[-1]='bad'
    p=tmp_path/'run.jsonl';s=state(.2,.8)
    run_replica(s,config(),p,client=FakeClient(outputs))
    _,steps,_=llm_steps(p)
    assert steps[0].failed_exchanges==1 and steps[0].edges==expected_edges
    assert steps[0].scores==expected_scores


def test_p1_failure_no_selection(tmp_path):
    p=tmp_path/'run.jsonl';s=state(.2,.8)
    run_replica(s,config(),p,client=FakeClient(fake_outputs()[:2]+['bad','bad']))
    _,steps,_=llm_steps(p)
    assert len(steps)==2 and all(not step.scores and not step.edges and step.empty_selections==1 for step in steps)
