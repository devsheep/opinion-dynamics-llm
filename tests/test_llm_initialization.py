import pytest
from opinion_dynamics.core.domain import StateSnapshot, Topology
from opinion_dynamics.llm.client import InferenceResult, InferenceTimeoutError, InferenceIncompleteError
from opinion_dynamics.llm.initialization import initialize_population, InitializationError


class FakeClient:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = []

    def infer(self, prompt, seed, schema=None):
        self.calls.append((prompt, seed, schema))
        value = next(self.outputs)
        if isinstance(value, Exception):
            raise value
        return InferenceResult(value, 'fake', seed, 10, 5, 0, .1, .2, .3, 'stop')


def run(client, retries=1, initial=None, topology=None):
    return initialize_population(
        initial if initial is not None else StateSnapshot({1: .2, 2: .8}),
        topology if topology is not None else Topology([1, 2]), client,
        build_prompt=lambda i, x: f'Agent {i}, stance {x}',
        seed_for_attempt=lambda i, a: 100*i+a, max_retries=retries)


def test_complete_population_preserves_numeric_state_and_order():
    c = FakeClient(['{"opinion":"a"}', '{"opinion":"b"}'])
    out = run(c)
    assert out.snapshot.numeric_snapshot().opinions == {1: .2, 2: .8}
    assert out.snapshot[2].semantic_opinion == 'b'
    assert [a.seed for a in out.attempts] == [100, 200]
    assert all(a.error is None for a in out.attempts)
    assert c.calls[0][2]['additionalProperties'] is False


@pytest.mark.parametrize('invalid', ['not JSON', '{}', '[]', '{"opinion":" "}',
    '{"opinion":42}', '{"opinion":"a","stance":0.9}', '{"opinion":"a","opinion":"b"}'])
def test_invalid_output_retried_and_preserved(invalid):
    c = FakeClient([invalid, '{"opinion":"a"}', '{"opinion":"b"}'])
    out = run(c)
    assert out.attempts[0].result.content == invalid
    assert out.attempts[0].error
    assert c.calls[0][0] == c.calls[1][0]
    assert [a.seed for a in out.attempts] == [100, 101, 200]


def test_timeout_is_retried():
    out = run(FakeClient([InferenceTimeoutError('timeout'), '{"opinion":"a"}', '{"opinion":"b"}']))
    assert out.attempts[0].error_type == 'InferenceTimeoutError'
    assert out.attempts[0].result is None


def test_incomplete_response_diagnostics_retained():
    err = InferenceIncompleteError('length', response_data={'message': {'content': 'partial'}})
    out = run(FakeClient([err, '{"opinion":"a"}', '{"opinion":"b"}']))
    assert 'partial' in out.attempts[0].error_response


def test_exhausted_retries_abort_and_keep_partial_diagnostics():
    c = FakeClient(['{"opinion":"a"}', 'bad', 'bad', '{"opinion":"unused"}'])
    with pytest.raises(InitializationError) as e:
        run(c)
    assert e.value.failed_agent_id == 2
    assert [a.id for a in e.value.partial_agents] == [1]
    assert len(e.value.attempts) == 3 == len(c.calls)
    assert not hasattr(e.value, 'snapshot')


def test_zero_retries():
    c = FakeClient(['bad'])
    with pytest.raises(InitializationError) as e:
        run(c, retries=0)
    assert len(e.value.attempts) == 1 and not e.value.partial_agents


@pytest.mark.parametrize('bad', [-1, True, 1.5])
def test_bad_retry_limit_before_inference(bad):
    c = FakeClient([])
    with pytest.raises(ValueError):
        run(c, retries=bad)
    assert not c.calls


def test_topology_mismatch_before_inference():
    c = FakeClient([])
    with pytest.raises(ValueError):
        run(c, topology=Topology([1, 3]))
    assert not c.calls


def test_programming_errors_are_not_retried():
    c = FakeClient([ValueError('client bug')])
    with pytest.raises(ValueError, match='client bug'):
        run(c)
    assert len(c.calls) == 1
