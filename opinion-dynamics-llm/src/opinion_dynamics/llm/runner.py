"""Run to a fixed social horizon without truncating the last exchange."""
from fractions import Fraction
from opinion_dynamics.llm.events import JSONLEventLog
from opinion_dynamics.llm.scheduler import LLMScheduler


def run_until(scheduler: LLMScheduler, horizon: int | Fraction,
              log: JSONLEventLog):
    """Fresh scheduler only. The horizon must correspond to integral activations.

    With step increments 1 or 2, the overshoot is at most one activation.
    Initialization calls are not part of this scheduler's inference counter.
    """
    if type(horizon) not in (int, Fraction) or horizon <= 0:
        raise ValueError('Expected a positive integer or Fraction horizon')
    target = Fraction(horizon)
    n = len(scheduler.initial_state.agents)
    budget = target * n
    if budget.denominator != 1:
        raise ValueError('Horizon must represent an integer number of activations')
    if scheduler.steps or scheduler.activations:
        raise ValueError('Expected a fresh scheduler; resume is not supported')
    log.write('run_started', {'target_time': target, 'target_activations': int(budget),
                              'initial_state': scheduler.initial_state})
    try:
        while scheduler.activations < budget:
            log.interaction(scheduler.step())
    except Exception as exc:
        # Preserve diagnostics when possible, and propagate the original error.
        try:
            log.write('run_aborted', {'error_type': type(exc).__name__, 'error': str(exc),
                        'steps': scheduler.steps, 'activations': scheduler.activations,
                        'state': scheduler.state, 'attempts': scheduler.attempts})
        except Exception:
            pass
        raise
    summary = {'target_time': target, 'actual_time': scheduler.normalized_time,
               'overshoot': scheduler.normalized_time - target,
               'steps': scheduler.steps, 'activations': scheduler.activations,
               'interaction_inference_calls': scheduler.inference_calls,
               'completed_interactions': scheduler.completed_interactions,
               'final_state': scheduler.state}
    log.write('run_finished', summary)
    return summary
