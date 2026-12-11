import json
from collections import Counter
from pathlib import Path

import pytest
from opinion_dynamics.tools import campaign as c
from opinion_dynamics.classical.events import EventCollector
from opinion_dynamics.llm.client import InferenceResult


class FakeClient:
    def __init__(self, fail=False):
        self.calls=0
        self.fail=fail

    def infer(self,prompt,seed,schema=None):
        self.calls+=1
        if self.fail: raise RuntimeError('interrupted fake server')
        props=schema['properties']
        if 'selected_agent' in props:
            out=dict(selected_agent=props['selected_agent']['enum'][0],message='argument')
        elif 'stance' in props:
            out=dict(stance=.5,opinion='opinion')
            if 'message' in props: out['message']='reply'
        else: out=dict(opinion='initial opinion')
        return InferenceResult(json.dumps(out),'fake',seed,10,5,0,.1,.2,.3,'stop')


def test_manifest_full_design(tmp_path):
    p=c.create(tmp_path/'campaign','campaign',42)
    assert p==c.load(tmp_path/'campaign')
    assert Counter(conf['model'] for _,conf in c.tasks(p))=={'deffuant':240,'hk':80,'llm':20}
    assert len({b['initial_seed'] for b in p['blocks']})==20
    assert all(len(b['initial'])==50 for b in p['blocks'])
    assert p['blocks']!=c.plan('pilot',42)['blocks']
    with pytest.raises(FileExistsError): c.create(tmp_path/'campaign','campaign',42)


def test_manifest_changes_rejected(tmp_path):
    root=tmp_path/'campaign'; p=c.create(root,'campaign',42)
    p['horizon']=5; c.write(root/'manifest.json',p)
    with pytest.raises(ValueError): c.load(root)


def test_classical_pairing_and_skip(tmp_path):
    root=tmp_path/'campaign'; c.create(root,'campaign',42)
    assert c.run(root,'deffuant',2)==2
    p=c.load(root); jobs=list(c.tasks(p,'deffuant'))[:2]
    def log(b,conf):
        job=c.job_dir(root,b,conf); marker=c.read(job/'complete.json')
        return EventCollector.load(job/marker['attempt']/'raw.json'),marker
    a,marker=log(*jobs[0]); b,_=log(*jobs[1])
    assert a.initial_state==b.initial_state
    assert [e.participants for e in a.events]==[e.participants for e in b.events]
    assert c.run(root,'deffuant',1)==1
    assert log(*jobs[0])[1]==marker
    assert c.status(root)['deffuant']['complete']==3


def test_hk_complete(tmp_path):
    root=tmp_path/'campaign'; c.create(root,'campaign',42)
    c.run(root,'hk',1)
    assert c.status(root)['hk']['complete']==1


def test_pilot_recovery_and_diagnostics(tmp_path):
    root=tmp_path/'pilot'; p=c.create(root,'pilot',42)
    with pytest.raises(RuntimeError): c.run(root,'llm',client=FakeClient(True))
    assert c.status(root)['llm']['incomplete']==1
    client=FakeClient(); assert c.run(root,'llm',client=client)==1
    assert client.calls==125
    assert c.run(root,'llm',client=client)==0 and client.calls==125
    b,conf=next(c.tasks(p)); job=c.job_dir(root,b,conf)
    attempts=list(job.glob('attempt-*')); assert len(attempts)==2
    assert sum((a/'failure.json').exists() for a in attempts)==1
    marker=c.read(job/'complete.json'); selected=job/marker['attempt']
    d=c.read(selected/'diagnostics.json')
    assert d['counts']['calls']==125 and d['counts']['calls_P0']==50
    assert d['counts']['exchange_completed']==25 and d['phase_tokens']['P1']['max_combined_tokens']==15
    assert len(c.read(selected/'metrics.json')['windows'])==1
    (selected/'metrics.json').write_text('{}')
    with pytest.raises(ValueError,match='Corrupt'): c.run(root,'llm',client=client)


def test_server_identity_mismatch(tmp_path,monkeypatch):
    root=tmp_path/'pilot'; c.create(root,'pilot',42)
    c.write(root/'llm_identity.json',{'digest':'old'})
    monkeypatch.setattr(c,'server_identity',lambda *_:{'digest':'new'})
    with pytest.raises(RuntimeError,match='digest changed'): c.run(root,'llm')
    assert c.status(root)['llm']['incomplete']==1
