"""M22: transport-only client for stateless Ollama chat inference.

Social decisions, JSON-content validation and retries belong to the caller.
All durations exposed by InferenceResult are in seconds.
"""
from dataclasses import dataclass
from typing import Protocol

import requests


@dataclass(frozen=True)
class InferenceConfig:
    model: str
    temperature: float
    top_k: int
    top_p: float
    num_ctx: int
    num_predict: int
    timeout: float


@dataclass(frozen=True)
class InferenceResult:
    content: str
    model: str
    seed: int
    prompt_tokens: int
    generated_tokens: int
    load_time: float
    prompt_eval_time: float
    generation_time: float
    total_time: float
    done_reason: str | None


class InferenceError(RuntimeError):
    """Base error for a failed inference request."""


class InferenceCommunicationError(InferenceError):
    """Connection or HTTP error."""


class InferenceTimeoutError(InferenceCommunicationError):
    """The HTTP request exceeded its configured timeout."""


class InferenceProtocolError(InferenceError):
    """The server response does not satisfy the expected API contract."""


class InferenceIncompleteError(InferenceError):
    """Generation did not complete successfully; retain diagnostic data."""

    def __init__(self, message: str, *, response_data: dict):
        super().__init__(message)
        self.response_data = response_data


class LLMClient(Protocol):
    def infer(
        self, prompt: str, seed: int, schema: dict | None = None
    ) -> InferenceResult:
        ...


class OllamaClient:
    def __init__(
        self,
        config: InferenceConfig,
        base_url: str = "http://localhost:11434",
    ):
        self._config = config
        self._base_url = base_url.rstrip("/")

    def _build_payload(
        self, prompt: str, seed: int, schema: dict | None = None
    ) -> dict:
        payload = {
            "model": self._config.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "keep_alive": "30m",
            "options": {
                "temperature": self._config.temperature,
                "top_k": self._config.top_k,
                "top_p": self._config.top_p,
                "num_ctx": self._config.num_ctx,
                "num_predict": self._config.num_predict,
                "seed": seed,
            },
        }
        if schema is not None:
            payload["format"] = schema
        return payload

    def infer(
        self, prompt: str, seed: int, schema: dict | None = None
    ) -> InferenceResult:
        payload = self._build_payload(prompt, seed, schema)
        try:
            response = requests.post(
                f"{self._base_url}/api/chat",
                json=payload,
                timeout=self._config.timeout,
            )
            response.raise_for_status()
        except requests.Timeout as exc:
            raise InferenceTimeoutError("Ollama request timed out") from exc
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "unknown"
            raise InferenceCommunicationError(f"Ollama HTTP error: {status}") from exc
        except requests.RequestException as exc:
            raise InferenceCommunicationError(f"Ollama request failed: {exc}") from exc

        try:
            data = response.json()
        except ValueError as exc:
            raise InferenceProtocolError("Ollama response is not valid JSON") from exc

        return self._parse_response(data, seed)

    @staticmethod
    def _parse_response(data: object, seed: int) -> InferenceResult:
        if not isinstance(data, dict):
            raise InferenceProtocolError("Expected an Ollama JSON object")
        if "error" in data:
            raise InferenceProtocolError(f"Ollama reported an error: {data['error']}")
        if type(data.get("done")) is not bool:
            raise InferenceProtocolError("Missing or invalid 'done' field")
        if not data["done"] or data.get("done_reason") == "length":
            raise InferenceIncompleteError(
                "Ollama generation incomplete or token limit reached",
                response_data=data,
            )

        def nonnegative_int(field: str) -> int:
            # bool is a subclass of int; reject it explicitly.
            value = data.get(field)
            if type(value) is not int or value < 0:
                raise InferenceProtocolError(f"Missing or invalid '{field}' field")
            return value

        def seconds(field: str) -> float:
            return nonnegative_int(field) / 1_000_000_000

        message = data.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise InferenceProtocolError("Missing or invalid 'message.content' field")
        model = data.get("model")
        if not isinstance(model, str) or not model.strip():
            raise InferenceProtocolError("Missing or invalid 'model' field")
        reason = data.get("done_reason")
        if reason is not None and not isinstance(reason, str):
            raise InferenceProtocolError("Invalid 'done_reason' field")

        # Keep the original content, even if it is not valid social-action JSON.
        return InferenceResult(
            content=message["content"],
            model=model,
            seed=seed,
            prompt_tokens=nonnegative_int("prompt_eval_count"),
            generated_tokens=nonnegative_int("eval_count"),
            load_time=seconds("load_duration"),
            prompt_eval_time=seconds("prompt_eval_duration"),
            generation_time=seconds("eval_duration"),
            total_time=seconds("total_duration"),
            done_reason=reason,
        )
