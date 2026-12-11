"""M32.2: deterministic campaign plan and sequential, replica-level recovery."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
from random import Random
import time
from uuid import uuid4

import requests

from opinion_dynamics.analysis.metrics import PolarizationMeasure, scott_bandwidth
from opinion_dynamics.analysis.windows import classical_steps, llm_steps, summarize_windows
from opinion_dynamics.classical.deffuant import DeffuantDynamics
from opinion_dynamics.classical.events import EventCollector
from opinion_dynamics.classical.hk import HKDynamics
from opinion_dynamics.classical.scheduler import Scheduler
from opinion_dynamics.classical.verification import verify_completed_run
from opinion_dynamics.core.domain import StateSnapshot, Topology
from opinion_dynamics.llm.client import InferenceConfig
from opinion_dynamics.llm.prompts import DEFAULT_TOPIC, PROMPT_VERSION
from opinion_dynamics.llm.simulation import (SEED_VERSION, SimulationConfig, derive_seed,
                                               export_numeric_trajectory, run_replica)


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, data):
    """Publish a complete JSON document; one writer per campaign required."""
    tmp = path.with_name('.'+path.name+'.'+uuid4().hex+'.tmp')
    with tmp.open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2, allow_nan=False, sort_keys=True)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def code_digest():
    root = Path(__file__).resolve().parents[1]
    h = sha256()
    for p in sorted(root.rglob('*.py')):
        h.update(str(p.relative_to(root)).encode()); h.update(b'\0'); h.update(p.read_bytes())
    return h.hexdigest()


def plan(profile, master_seed=42):
    if profile not in ('campaign','pilot') or type(master_seed) is not int:
        raise ValueError('Invalid profile or seed')
    n, r, horizon, width = (50,20,20,5) if profile=='campaign' else (50,1,1,1)
    configurations = []
    if profile=='campaign':
        for e in (.1,.2,.3,.5):
            for m in (.1,.25,.5):
                configurations.append(dict(id=f'd_e{e:g}_m{m:g}',model='deffuant',epsilon=e,mu=m))
        for e in (.1,.2,.3,.5):
            configurations.append(dict(id=f'hk_e{e:g}',model='hk',epsilon=e))
    configurations.append(dict(id='llm',model='llm'))
    blocks = []
    for i in range(1,r+1):
        seed = derive_seed(master_seed,profile,'initial',i)
        rng = Random(seed)
        initial = {str(j):rng.random() for j in range(1,n+1)}
        blocks.append(dict(id=f'r{i:02d}',initial_seed=seed,initial=initial,
                           classical_seed=derive_seed(master_seed,profile,'classical',i),
                           llm_seed=derive_seed(master_seed,profile,'llm',i),
                           bandwidth=scott_bandwidth(StateSnapshot({int(k):v for k,v in initial.items()}))))
    return dict(schema_version=1,profile=profile,master_seed=master_seed,seed_version=SEED_VERSION,
                n=n,horizon=horizon,width=width,configurations=configurations,blocks=blocks,
                inference=asdict(InferenceConfig('olmo-3:7b-instruct-q4_K_M',.7,40,.9,4096,256,300)),
                max_retries=1,topic=DEFAULT_TOPIC,prompt_version=PROMPT_VERSION,
                alpha=.5,grid_size=1001,code_sha256=code_digest())


def create(root, profile, master_seed):
    data = plan(profile,master_seed)
    root.mkdir(parents=True,exist_ok=False)
    write(root/'manifest.json',data)
    return data


def load(root):
    data = read(root/'manifest.json')
    if data != plan(data['profile'],data['master_seed']):
        raise ValueError('Manifest or source code differs from the original plan; do not mix campaigns')
    return data


def tasks(data, model='all'):
    for b in data['blocks']:
        for c in data['configurations']:
            if model=='all' or c['model']==model or (model=='classical' and c['model']!='llm'):
                yield b,c


def job_dir(root,b,c):
    return root/'replicas'/b['id']/c['id']


def complete(root,b,c):
    job = job_dir(root,b,c)
    marker = job/'complete.json'
    if not marker.exists():
        return False
    data = read(marker)
    if data['block']!=b['id'] or data['configuration']!=c['id'] or data['manifest_sha256']!=digest(root/'manifest.json'):
        raise ValueError(f'Invalid completion marker: {job}')
    names = {'raw.jsonl','trajectory.csv','metrics.json','attempt.json','diagnostics.json'} if c['model']=='llm' else {'raw.json','metrics.json','attempt.json'}
    if set(data['files'])!=names or not data['attempt'].startswith('attempt-') or Path(data['attempt']).name!=data['attempt']:
        raise ValueError(f'Invalid completion files: {job}')
    for name,expected in data['files'].items():
        p = job/data['attempt']/name
        if not p.is_file() or digest(p)!=expected:
            raise ValueError(f'Corrupt completed artifact: {p}; inspect before continuing')
    return True


def server_identity(base_url, model):
    def get(endpoint):
        response = requests.get(base_url.rstrip('/')+endpoint,timeout=30)
        response.raise_for_status()
        return response.json()
    matches = [m for m in get('/api/tags')['models'] if m.get('name')==model or m.get('model')==model]
    if len(matches)!=1 or not matches[0].get('digest'):
        raise RuntimeError(f'Model not available with a unique digest: {model}')
    return dict(model=model,digest=matches[0]['digest'],ollama_version=get('/api/version')['version'])


def hardware_info():
    try:
        result = subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],
                                capture_output=True,text=True,timeout=10,check=True)
        return result.stdout.strip()
    except (OSError,subprocess.SubprocessError):
        return None


def llm_diagnostics(path):
    """Read attempt-level timings/errors from the existing log, not new calls."""
    from collections import Counter
    counts, errors, phase_tokens = Counter(),Counter(),{}
    server_seconds = 0.
    for line in path.open(encoding='utf-8'):
        entry = json.loads(line); d=entry['data']
        if entry['kind']=='initialization_completed':
            attempts=d['attempts']
        elif entry['kind']=='interaction':
            r=d['record']; counts['exchange_'+r['status']]+=1; attempts=r['attempts']
        else:
            continue
        for a in attempts:
            phase=a.get('phase','P0'); counts['calls']+=1
            counts['calls_'+phase]+=1
            if a['error'] is not None:
                errors[a['error_type']]+=1
            if a['result'] is not None:
                result=a['result']; server_seconds+=result['total_time']
                p=phase_tokens.setdefault(phase,{'max_prompt_tokens':0,'max_generated_tokens':0,'max_combined_tokens':0})
                p['max_prompt_tokens']=max(p['max_prompt_tokens'],result['prompt_tokens'])
                p['max_generated_tokens']=max(p['max_generated_tokens'],result['generated_tokens'])
                p['max_combined_tokens']=max(p['max_combined_tokens'],result['prompt_tokens']+result['generated_tokens'])
    return dict(counts=dict(counts),errors=dict(errors),phase_tokens=phase_tokens,server_seconds=server_seconds)


def execute(root,data,b,c,base_url,client=None):
    job=job_dir(root,b,c); job.mkdir(parents=True,exist_ok=True)
    if complete(root,b,c):
        return False
    attempt=job/('attempt-'+uuid4().hex); attempt.mkdir()
    initial=StateSnapshot({int(k):v for k,v in b['initial'].items()})
    started=time.monotonic()
    meta=dict(block=b['id'],configuration=c,started=now(),python=platform.python_version(),
              packages={p:version(p) for p in ('numpy','networkx','requests')}, injected_client=client is not None)
    write(attempt/'attempt.json',meta)
    try:
        if c['model']=='llm':
            if client is None:
                identity=server_identity(base_url,data['inference']['model'])
                identity_path=root/'llm_identity.json'
                if identity_path.exists() and read(identity_path)!=identity:
                    raise RuntimeError('Ollama version or model digest changed; inspect before continuing')
                if not identity_path.exists(): write(identity_path,identity)
                meta['server']=identity
                meta['local_gpu']=hardware_info()
                write(attempt/'attempt.json',meta)
            raw=attempt/'raw.jsonl'
            cfg=SimulationConfig(InferenceConfig(**data['inference']),b['llm_seed'],data['horizon'],data['max_retries'])
            run_replica(initial,cfg,raw,client=client,base_url=base_url)
            simulation_seconds=time.monotonic()-started
            observed,steps,target=llm_steps(raw)
            if target!=data['horizon']: raise ValueError('Wrong target')
            export_numeric_trajectory(raw,attempt/'trajectory.csv')
            diag=llm_diagnostics(raw)
            diag['simulation_wall_seconds']=simulation_seconds
            diag['wall_seconds_per_call']=simulation_seconds/diag['counts']['calls']
            diag['raw_bytes']=raw.stat().st_size
            write(attempt/'diagnostics.json',diag)
            if diag['errors']:
                print(f"WARNING: {b['id']}/{c['id']} recorded errors {diag['errors']}; inspect diagnostics",flush=True)
        else:
            raw=attempt/'raw.json'
            dyn=(DeffuantDynamics(c['epsilon'],c['mu'],Random(b['classical_seed'])) if c['model']=='deffuant' else HKDynamics(c['epsilon']))
            scheduler=Scheduler(initial.opinions,Topology(initial.opinions),dyn)
            scheduler.run_until(data['horizon']); scheduler.save_events(raw)
            archive=EventCollector.load(raw)
            verify_completed_run(archive,data['horizon'],2 if c['model']=='deffuant' else data['n'])
            observed,steps=archive.initial_state,classical_steps(archive,c['model'])
        if observed!=initial: raise ValueError('Wrong initial state')
        result=summarize_windows(initial,steps,PolarizationMeasure(b['bandwidth'],data['alpha'],data['grid_size']),horizon=data['horizon'],width=data['width'])
        write(attempt/'metrics.json',dict(block=b['id'],configuration=c,**result))
        meta.update(finished=now(),wall_seconds=time.monotonic()-started)
        write(attempt/'attempt.json',meta)
        files={p.name:digest(p) for p in attempt.iterdir() if p.is_file()}
        write(job/'complete.json',dict(block=b['id'],configuration=c['id'],attempt=attempt.name,
                                       manifest_sha256=digest(root/'manifest.json'),files=files))
    except BaseException as exc:
        write(attempt/'failure.json',dict(time=now(),error_type=type(exc).__name__,error=str(exc)))
        raise
    return True


def run(root,model='all',limit=None,base_url='http://localhost:11434',client=None):
    data=load(root)
    if limit is not None and limit<=0: raise ValueError('Positive limit required')
    done=0
    for b,c in tasks(data,model):
        if complete(root,b,c): continue
        print(f"Starting {b['id']}/{c['id']}",flush=True)
        execute(root,data,b,c,base_url,client=client)
        done+=1
        print(f"Completed {b['id']}/{c['id']}",flush=True)
        if limit is not None and done>=limit: break
    return done


def status(root):
    data=load(root); counts={m:dict(total=0,complete=0,incomplete=0) for m in ('deffuant','hk','llm')}
    for b,c in tasks(data):
        row=counts[c['model']]; row['total']+=1
        if complete(root,b,c): row['complete']+=1
        elif job_dir(root,b,c).exists(): row['incomplete']+=1
    return counts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['plan','run','status']); p.add_argument('--root',required=True,type=Path)
    p.add_argument('--profile',choices=['campaign','pilot'],default='campaign'); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--model',choices=['all','classical','deffuant','hk','llm'],default='all')
    p.add_argument('--limit',type=int); p.add_argument('--base-url',default='http://localhost:11434')
    a=p.parse_args()
    if a.action=='plan': create(a.root,a.profile,a.seed)
    elif a.action=='run': run(a.root,a.model,a.limit,a.base_url)
    print(json.dumps(status(a.root),indent=2))


if __name__=='__main__': main()
