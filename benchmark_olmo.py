"""M15.8 preliminary feasibility check; run in the existing Colab runtime.
Requires requests, a running local Ollama server and the downloaded model.
No opinion dynamics simulations are executed here.
"""
import json
import platform
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

MODEL = 'olmo-3:7b-instruct-q4_K_M'
URL = 'http://127.0.0.1:11434'
OPTIONS = dict(temperature=0, seed=42, num_ctx=4096, num_predict=128)
PROMPT = 'Explain the difference between RAM and VRAM in three sentences.'
WARMUP = 3
REPEATS = 5


def command(*args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT, timeout=15).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return f'Unavailable: {exc}'


def benchmark(model: str, prompt: str) -> dict:
    payload = dict(model=model, messages=[dict(role='user', content=prompt)],
                   stream=False, keep_alive='30m', options=OPTIONS.copy())
    start = time.perf_counter()
    response = requests.post(URL + '/api/chat', json=payload, timeout=(10, 300))
    response.raise_for_status()
    data = response.json()
    wall = time.perf_counter() - start
    if not data.get('done') or data.get('error'):
        raise RuntimeError(f'Incomplete generation: {data}')
    def seconds(key):
        value = data.get(key)
        return None if value is None else value / 1e9
    n = data.get('eval_count', 0)
    duration = seconds('eval_duration')
    return dict(model=model, prompt=prompt, response=data['message']['content'],
                prompt_tokens=data.get('prompt_eval_count'),
                cached_prompt_tokens=data.get('prompt_eval_cached_count'),
                generated_tokens=n, load_time=seconds('load_duration'),
                prompt_eval_time=seconds('prompt_eval_duration'), generation_time=duration,
                total_time=seconds('total_duration'), wall_time=wall,
                tokens_per_second=n/duration if duration and n else None,
                done_reason=data.get('done_reason'), raw=data)


def main():
    version = requests.get(URL + '/api/version', timeout=10)
    version.raise_for_status()
    tags = requests.get(URL + '/api/tags', timeout=10)
    tags.raise_for_status()
    matches = [m for m in tags.json().get('models', []) if m.get('name') == MODEL or m.get('model') == MODEL]
    if not matches:
        raise RuntimeError('Model not installed. Run: ollama pull ' + MODEL)
    report = dict(timestamp=datetime.now(timezone.utc).isoformat(), model=MODEL,
                  model_metadata=matches[0], ollama_version=version.json(), python=platform.python_version(),
                  gpu=command('nvidia-smi'), modelfile=command('ollama', 'show', '--modelfile', MODEL),
                  options=OPTIONS, keep_alive='30m', warmup=[], measured=[], functional=[], failures=[])
    path = Path('benchmark_olmo_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '.json')
    def save():
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    def run(group, prompt):
        try:
            row = benchmark(MODEL, prompt)
            report[group].append(row)
            speed = row['tokens_per_second']
            print(f"{group} {len(report[group])}: {speed:.2f} tok/s" if speed is not None else f'{group}: throughput unavailable', flush=True)
            return row
        except (requests.RequestException, ValueError, KeyError, RuntimeError) as exc:
            report['failures'].append(dict(group=group, prompt=prompt, error=str(exc)))
            print(f'{group} failed: {exc}', flush=True)
            return None
        finally:
            save()
    save()
    for _ in range(WARMUP):
        run('warmup', PROMPT)
    for _ in range(REPEATS):
        run('measured', PROMPT)
    # Objective micro-probes, not social simulations; no constrained decoding.
    probes = [
        ('Return only a JSON object with the key "agent_id" and integer value 7.', {'agent_id': 7}),
        ('Your recorded position is 0.25. Agent B has position 0.80. Do not update either position. Return only a JSON object with keys "own_opinion" and "other_opinion", both numbers.', {'own_opinion': 0.25, 'other_opinion': 0.80}),
        ('Available interlocutor IDs are 2, 4 and 8. For this instruction-following test, return only a JSON object with key "selected_id" and integer value 4.', {'selected_id': 4}),
    ]
    for prompt, expected in probes:
        row = run('functional', prompt)
        if row is not None:
            try:
                parsed = json.loads(row['response'])
                row['passed'] = parsed == expected and isinstance(parsed, dict) and all(type(parsed[k]) is type(v) for k,v in expected.items()) and row['done_reason'] != 'length'
            except (ValueError, KeyError, TypeError):
                row['passed'] = False
            row['expected'] = expected
            print('  PASS' if row['passed'] else '  FAIL', row['response'], flush=True)
            save()
    rows = report['measured']
    speeds = [r['tokens_per_second'] for r in rows if r['tokens_per_second'] is not None]
    total_tokens = sum(r['generated_tokens'] for r in rows if r['tokens_per_second'] is not None)
    total_gen = sum(r['generation_time'] for r in rows if r['tokens_per_second'] is not None)
    report['summary'] = dict(measured_completed=len(rows), measured_expected=REPEATS,
        throughput_mean=statistics.mean(speeds) if speeds else None,
        throughput_median=statistics.median(speeds) if speeds else None,
        throughput_min=min(speeds) if speeds else None, throughput_max=max(speeds) if speeds else None,
        pooled_throughput=total_tokens/total_gen if total_gen else None,
        wall_time_mean=statistics.mean(r['wall_time'] for r in rows) if rows else None,
        exact_response_agreement=(len({r['response'] for r in rows}) == 1) if len(rows)==REPEATS else None,
        functional_passed=sum(r.get('passed', False) for r in report['functional']), functional_expected=len(probes),
        failures=len(report['failures']))
    report['ollama_ps_after'] = command('ollama', 'ps')
    report['gpu_after'] = command('nvidia-smi')
    save()
    print('\nSUMMARY\n' + json.dumps(report['summary'], indent=2))
    print(report['ollama_ps_after'])
    print(f'\nSaved: {path.resolve()}')


if __name__ == '__main__':
    main()
