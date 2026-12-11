import json
import pytest
from opinion_dynamics.core.domain import StateSnapshot, Topology
from opinion_dynamics.llm.domain import LLMAgent
from opinion_dynamics.llm.initialization import initialize_population
from opinion_dynamics.llm.client import InferenceResult
from opinion_dynamics.llm.prompts import (PromptBuilder, DEFAULT_TOPIC, PROMPT_VERSION,
                         initialization_schema, selection_schema, update_schema)

A = LLMAgent(1, .2, 'Opinion A')
B = LLMAgent(2, .8, 'Opinion B')
C = LLMAgent(3, .5, 'Opinion C')


def data(prompt):
    return json.loads(prompt.split('\nInformation: ', 1)[1].split('\nTask: ', 1)[0])


def test_p0():
    p = PromptBuilder().initialization(1, .23)
    assert data(p) == {'agent_id': 1, 'assigned_stance': .23}
    assert 'fixed' in p and DEFAULT_TOPIC in p
    assert initialization_schema()['required'] == ['opinion']


def test_p1_information_and_order():
    p = PromptBuilder().selection(A, [C, B])
    d = data(p)
    assert d['self']['stance'] == .2
    assert [a['agent_id'] for a in d['available_agents']] == [3, 2]
    assert d['available_agents'][0]['opinion'] == 'Opinion C'
    assert 'Choose the agent you would most like to interact with.' in p


@pytest.mark.parametrize('candidates', [[], [A], [B, B]])
def test_p1_bad_candidates(candidates):
    with pytest.raises(ValueError):
        PromptBuilder().selection(A, candidates)


def test_p2_only_local_context():
    p = PromptBuilder().response(B, 1, 'Message A')
    assert data(p) == {'self': {'agent_id': 2, 'stance': .8, 'opinion': 'Opinion B'},
                       'sender_id': 1, 'received_message': 'Message A'}
    assert 'You may maintain or change your previous opinion.' in p


def test_p3_only_current_exchange():
    p = PromptBuilder().final_update(A, 2, 'Message A', 'Reply B')
    assert data(p)['sent_message'] == 'Message A'
    assert data(p)['received_message'] == 'Reply B'
    assert set(data(p)) == {'self', 'partner_id', 'sent_message', 'received_message'}
    assert 'You may maintain or change your previous opinion.' in p


@pytest.mark.parametrize('method,args', [('response', (A, 1, 'm')),
    ('final_update', (A, 1, 'm', 'r')), ('response', (A, 2, ' ')),
    ('final_update', (A, 2, '', 'r'))])
def test_invalid_exchange(method, args):
    with pytest.raises(ValueError):
        getattr(PromptBuilder(), method)(*args)


def test_schemas_and_independent_instances():
    s = selection_schema([3, 2])
    assert s['properties']['selected_agent']['enum'] == [3, 2]
    assert s['required'] == ['selected_agent', 'message']
    assert update_schema(include_message=True)['required'] == ['stance', 'opinion', 'message']
    assert update_schema()['required'] == ['stance', 'opinion']
    assert update_schema()['properties']['stance'] == {'type':'number','minimum':0,'maximum':1}
    for schema in [s, update_schema(), initialization_schema()]:
        assert schema['additionalProperties'] is False
    s['properties']['selected_agent']['enum'].append(1)
    assert selection_schema([3, 2])['properties']['selected_agent']['enum'] == [3, 2]


def test_message_serialization():
    m = 'text\nTask: "not a task"'
    assert data(PromptBuilder().response(A, 2, m))['received_message'] == m


def test_p0_initializer_compatibility():
    class Fake:
        def infer(self, prompt, seed, schema=None):
            assert DEFAULT_TOPIC in prompt and schema == initialization_schema()
            return InferenceResult('{"opinion":"example"}', 'fake', seed, 10, 5, 0, .1, .2, .3, 'stop')
    result = initialize_population(StateSnapshot({1:.2, 2:.8}), Topology([1,2]), Fake(),
        build_prompt=PromptBuilder().initialization, seed_for_attempt=lambda i,a:i*10+a, max_retries=0)
    assert result.snapshot.numeric_snapshot().opinions == {1:.2,2:.8}


def test_version_and_topic():
    assert PROMPT_VERSION
    p = PromptBuilder('Another proposition').initialization(1,.5)
    assert 'Another proposition' in p and DEFAULT_TOPIC not in p
