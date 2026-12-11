"""Offline unit tests for the M22 inference transport."""
from unittest.mock import Mock

import pytest
import requests

from opinion_dynamics.llm.client import (
    InferenceConfig,
    InferenceCommunicationError,
    InferenceIncompleteError,
    InferenceProtocolError,
    InferenceTimeoutError,
    OllamaClient,
)


@pytest.fixture
def client():
    return OllamaClient(InferenceConfig("olmo-3:7b-instruct-q4_K_M", 0.7, 40, 0.9, 4096, 128, 120))


@pytest.fixture
def data():
    return {
        "model": "olmo-3:7b-instruct-q4_K_M",
        "message": {"role": "assistant", "content": '{"stance": 0.4}'},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 20,
        "eval_count": 10,
        "load_duration": 100_000_000,
        "prompt_eval_duration": 200_000_000,
        "eval_duration": 500_000_000,
        "total_duration": 900_000_000,
    }


@pytest.fixture
def post(monkeypatch, data):
    response = Mock()
    response.json.return_value = data
    post_mock = Mock(return_value=response)
    monkeypatch.setattr("opinion_dynamics.llm.client.requests.post", post_mock)
    return post_mock


def test_infer(client, post):
    schema = {"type": "object"}
    result = client.infer("hello", 42, schema)
    assert result.content == '{"stance": 0.4}'
    assert result.model == "olmo-3:7b-instruct-q4_K_M"
    assert result.seed == 42
    assert result.prompt_tokens == 20
    assert result.generated_tokens == 10
    assert (result.load_time, result.prompt_eval_time, result.generation_time, result.total_time) == (0.1, 0.2, 0.5, 0.9)
    assert result.done_reason == "stop"
    post.assert_called_once_with(
        "http://localhost:11434/api/chat",
        json={"model": result.model, "messages": [{"role": "user", "content": "hello"}],
              "stream": False, "keep_alive": "30m", "format": schema,
              "options": {"temperature": 0.7, "top_k": 40, "top_p": 0.9, "num_ctx": 4096,
                          "num_predict": 128, "seed": 42}},
        timeout=120,
    )


def test_no_shared_conversation_or_schema(client, post):
    client.infer("agent A", 1, {"type": "object"})
    client.infer("agent B", 2)
    payload = post.call_args.kwargs["json"]
    assert payload["messages"] == [{"role": "user", "content": "agent B"}]
    assert payload["options"]["seed"] == 2
    assert "format" not in payload


@pytest.mark.parametrize("error, expected", [
    (requests.Timeout("timeout"), InferenceTimeoutError),
    (requests.ConnectionError("offline"), InferenceCommunicationError),
])
def test_network_errors_no_retry(client, post, error, expected):
    post.side_effect = error
    with pytest.raises(expected):
        client.infer("test", 42)
    assert post.call_count == 1


def test_http_error(client, post):
    response = requests.Response()
    response.status_code = 503
    post.return_value.raise_for_status.side_effect = requests.HTTPError(response=response)
    with pytest.raises(InferenceCommunicationError, match="503"):
        client.infer("test", 42)
    assert post.call_count == 1


def test_invalid_json_envelope(client, post):
    post.return_value.json.side_effect = ValueError("bad JSON")
    with pytest.raises(InferenceProtocolError):
        client.infer("test", 42)


@pytest.mark.parametrize("field, value", [
    ("message", None), ("message", {"content": 5}), ("model", ""),
    ("done", "true"), ("eval_count", True), ("eval_duration", -1),
    ("total_duration", None), ("done_reason", 1),
])
def test_invalid_fields(client, post, data, field, value):
    data[field] = value
    with pytest.raises(InferenceProtocolError):
        client.infer("test", 42)


def test_missing_metric(client, post, data):
    del data["eval_duration"]
    with pytest.raises(InferenceProtocolError, match="eval_duration"):
        client.infer("test", 42)


@pytest.mark.parametrize("field, value", [("done", False), ("done_reason", "length")])
def test_incomplete_response(client, post, data, field, value):
    data[field] = value
    with pytest.raises(InferenceIncompleteError) as err:
        client.infer("test", 42)
    assert err.value.response_data == data
    assert post.call_count == 1


def test_preserve_invalid_social_content(client, post, data):
    data["message"]["content"] = '{"stance": 1.25}'
    assert client.infer("test", 42).content == '{"stance": 1.25}'


def test_optional_done_reason(client, post, data):
    del data["done_reason"]
    assert client.infer("test", 42).done_reason is None


def test_server_error_envelope(client, post):
    post.return_value.json.return_value = {"error": "model unavailable"}
    with pytest.raises(InferenceProtocolError, match="model unavailable"):
        client.infer("test", 42)
