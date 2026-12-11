"""M32.1: common observation windows and adapters for the existing logs."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path
from statistics import mean
from typing import Iterable

from opinion_dynamics.core.domain import StateSnapshot
from opinion_dynamics.classical.events import EventCollector
from opinion_dynamics.analysis.metrics import (PolarizationMeasure, network_metrics,
                                               opinion_metrics, selectivity)


@dataclass(frozen=True)
class ObservationStep:
    time: Fraction
    after: StateSnapshot
    scores: tuple[float, ...]
    edges: tuple[tuple[int,int], ...]
    empty_selections: int = 0
    failed_exchanges: int = 0


def classical_steps(log: EventCollector, model: str):
    if model not in ('deffuant','hk') or log.failed:
        raise ValueError('Expected successful classical archive with explicit model type')
    before = log.initial_state
    for e in log.events:
        if model == "deffuant" and (len(e.participants) != 2 or any(set(e.exposures[i]) != set(e.participants)-{i} for i in e.participants)):
            raise ValueError("Invalid Deffuant event")
        if model == "hk" and set(e.participants) != set(log.topology.agent_ids):
            raise ValueError("Invalid HK event")
        scores, edges, empty = [], set(), 0
        for i in e.participants:
            selected = e.exposures[i]
            s = selectivity(before, i, log.topology.neighbors(i), selected)
            if s is None:
                empty += 1
            else:
                scores.append(s)
            edges.update(tuple(sorted((i,j))) for j in selected)
        after = StateSnapshot({**before.opinions, **e.updates})
        yield ObservationStep(e.normalized_time, after, tuple(scores), tuple(sorted(edges)), empty)
        before = after


def _time(data):
    return Fraction(data['numerator'], data['denominator'])


def _state(data):
    return StateSnapshot({int(i): a['opinion'] for i,a in data['agents'].items()})


def llm_steps(path: str | Path):
    """Read a complete run. P1 selection counts even if subsequent phase fails.

    An undirected exchange is counted if P2 generated a valid reply (including
    P3 failure). P1/P2 failures without reply do not create an exchange edge.
    No attempt is counted twice due to retry. Candidate previews are not edges.
    """
    initial = None
    steps = []
    finished = None
    summary = False
    before = None
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            entry = json.loads(line)
            if entry['schema_version'] != 1:
                raise ValueError('Unknown log version')
            kind, data = entry['kind'], entry['data']
            if kind in ('run_aborted','initialization_failed'):
                raise ValueError('Cannot analyze incomplete run as a full replica')
            if kind == 'run_started':
                if initial is not None:
                    raise ValueError('Duplicate run_started')
                initial = before = _state(data['initial_state'])
            elif kind == 'interaction':
                r = data['record']
                if before is None or finished is not None or r['step'] != len(steps)+1 or _state(r['before']) != before:
                    raise ValueError('Invalid chronology or snapshot')
                i,j = r['initiator_id'],r['partner_id']
                if set(r['candidate_ids']) != set(before.opinions)-{i}:
                    raise ValueError('Unexpected opportunity set')
                s = selectivity(before,i,r['candidate_ids'],[] if j is None else [j])
                edges = (tuple(sorted((i,j))),) if j is not None and r['reply'] is not None else ()
                after = _state(r['after'])
                t = _time(r['normalized_time'])
                prev = steps[-1].time if steps else Fraction(0)
                if t-prev != Fraction(r['activations'],len(before.opinions)):
                    raise ValueError('Inconsistent activations')
                steps.append(ObservationStep(t,after,() if s is None else (s,),edges,
                                             int(s is None),int(r['status']!='completed')))
                before = after
            elif kind == 'run_finished':
                if not steps or finished is not None or _time(data['actual_time']) != steps[-1].time or _state(data['final_state']) != before or data['steps'] != len(steps):
                    raise ValueError('Inconsistent final state')
                finished = data
            elif kind == 'replica_summary':
                summary = True
    if initial is None or finished is None or not summary:
        raise ValueError('Incomplete LLM log')
    return initial, tuple(steps), _time(finished['target_time'])


def summarize_windows(initial: StateSnapshot, steps: Iterable[ObservationStep],
                      measure: PolarizationMeasure, *, horizon: int = 20,
                      width: int = 5) -> dict:
    """Assign whole events by completion to (start,end], no overlap.

    For a crossing event use the last snapshot at/before each intermediate
    boundary. A final overshoot of <=1/N belongs to the last window; report
    actual snapshot time rather than interpolate or truncate the event.
    """
    if type(horizon) is not int or type(width) is not int or width <= 0 or horizon <= 0 or horizon%width:
        raise ValueError('Positive integer horizon divisible by window width required')
    steps = tuple(steps)
    if not steps or not Fraction(horizon) <= steps[-1].time <= Fraction(horizon)+Fraction(1,len(initial.opinions)):
        raise ValueError('Run has not reached target horizon within overshoot tolerance')
    prev = Fraction(0)
    for s in steps:
        if prev >= horizon or s.time <= prev or s.after.opinions.keys()!=initial.opinions.keys():
            raise ValueError('Invalid chronology or population')
        prev = s.time
    rows, index, state, sample_time, all_scores = [], 0, initial, Fraction(0), []
    for end in range(width,horizon+1,width):
        start_time = sample_time
        scores, edges = [], Counter()
        empty = failed = count = 0
        while index < len(steps) and (steps[index].time <= end or end==horizon):
            s = steps[index]
            state,sample_time = s.after,s.time
            scores.extend(s.scores)
            edges.update(s.edges)
            empty += s.empty_selections
            failed += s.failed_exchanges
            count += 1
            index += 1
        all_scores.extend(scores)
        rows.append(dict(start=end-width,end=end,actual_snapshot_time=str(sample_time),
                         steps=count,actual_activations=str((sample_time-start_time)*len(initial.opinions)),
                         selection_count=len(scores),empty_selections=empty,
                         failed_exchanges=failed,selectivity=mean(scores) if scores else None,
                         **opinion_metrics(state,measure),**network_metrics(initial.opinions,edges,state)))
    return dict(initial=opinion_metrics(initial,measure), bandwidth=measure.bandwidth,
                alpha=measure.alpha,grid_size=measure.grid_size,windows=rows,
                selectivity=mean(all_scores) if all_scores else None)
