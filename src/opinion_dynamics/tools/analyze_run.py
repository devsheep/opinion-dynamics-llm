"""Analyze an existing, complete simulation log; never run new inferences."""
import argparse
import json
from pathlib import Path

from opinion_dynamics.analysis.metrics import PolarizationMeasure, scott_bandwidth
from opinion_dynamics.analysis.windows import classical_steps, llm_steps, summarize_windows
from opinion_dynamics.classical.events import EventCollector


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['deffuant','hk','llm'], required=True)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--horizon', type=int, default=20)
    p.add_argument('--width', type=int, default=5)
    p.add_argument('--bandwidth', type=float, help='Override initial Scott bandwidth for sensitivity checks')
    args = p.parse_args()
    if args.model=='llm':
        initial,steps,target = llm_steps(args.input)
        if target != args.horizon:
            p.error('Horizon differs from recorded target')
    else:
        log = EventCollector.load(args.input)
        initial,steps = log.initial_state, classical_steps(log,args.model)
    h = scott_bandwidth(initial) if args.bandwidth is None else args.bandwidth
    output = summarize_windows(initial,steps,PolarizationMeasure(h),horizon=args.horizon,width=args.width)
    with args.output.open('x',encoding='utf-8') as f:
        json.dump({'schema_version':1,'model':args.model, 'input':str(args.input),
                   'target_time':args.horizon,'window_width':args.width,**output},f,indent=2,allow_nan=False)
    print(args.output)


if __name__=='__main__':
    main()
