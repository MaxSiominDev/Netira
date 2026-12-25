import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    OpenAIError,
    pydantic_responses_function_tool,
)
from pydantic import BaseModel

from netira.ai.client import ModelRequest, ModelResponse, ToolCall
from netira.ai.errors import ModelError, TransientModelError


def _retry_after(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        delay = float(value)
    except ValueError:
        try:
            delay = (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds()
        except (ValueError, TypeError, OverflowError):
            return None
    return delay if math.isfinite(delay) and delay >= 0 else None


def _status_error(exc: APIStatusError) -> ModelError:
    status = exc.status_code
    if status in (401, 403):
        return ModelError("MODEL_CREDENTIALS")
    if (
        exc.code in ("insufficient_quota", "billing_hard_limit_reached")
        or exc.type == "insufficient_quota"
    ):
        return ModelError("MODEL_QUOTA")
    if exc.code == "context_length_exceeded" or exc.type == "context_length_exceeded":
        return ModelError("MODEL_CONTEXT_EXCEEDED")
    delay = _retry_after(exc.response.headers.get("retry-after"))
    if status == 408:
        return TransientModelError("MODEL_TIMEOUT", delay)
    if status == 429:
        return TransientModelError("MODEL_RATE_LIMIT", delay)
    if status >= 500:
        return TransientModelError("MODEL_SERVER_ERROR", delay)
    return ModelError("MODEL_REQUEST_REJECTED")


def strict_schema(model: type[BaseModel]) -> dict[str, object]:
    # The SDK exposes its strict schema conversion through the function tool helpers.
    schema = pydantic_responses_function_tool(model)["parameters"]
    assert schema is not None
    return schema


def model_response(
    read_output: Callable[[], str | ToolCall],
    input_tokens: int | None,
    output_tokens: int | None,
    model: str | None,
) -> ModelResponse:
    if model is not None and not isinstance(model, str):
        raise ModelError("MODEL_INVALID_RESPONSE")
    for tokens in (input_tokens, output_tokens):
        if tokens is not None and (type(tokens) is not int or tokens < 0):
            raise ModelError("MODEL_INVALID_RESPONSE")
    try:
        output = read_output()
    except ModelError as exc:
        exc.model = model
        exc.input_tokens = input_tokens
        exc.output_tokens = output_tokens
        raise
    return ModelResponse(output, input_tokens, output_tokens, model)


def tool_call(call_id: str, name: str, arguments: str) -> ToolCall:
    if not all(
        isinstance(value, str) and value.strip() for value in (call_id, name, arguments)
    ):
        raise ModelError("MODEL_INVALID_RESPONSE")
    return ToolCall(call_id, name, arguments)


class OpenAIClient(ABC):
    def __init__(self, sdk: AsyncOpenAI, model: str, max_output_tokens: int):
        self.sdk = sdk
        self.model = model
        self.max_output_tokens = max_output_tokens

    async def generate(self, request: ModelRequest) -> ModelResponse:
        try:
            return await self._generate(request)
        except APIStatusError as exc:
            raise _status_error(exc) from None
        except APITimeoutError:
            raise TransientModelError("MODEL_TIMEOUT") from None
        except APIConnectionError:
            raise TransientModelError("MODEL_CONNECTION") from None
        except (OpenAIError, AttributeError, ValueError, TypeError):
            # The SDK accepts partial and mistyped success payloads by default
            raise ModelError("MODEL_INVALID_RESPONSE") from None

    @abstractmethod
    async def _generate(self, request: ModelRequest) -> ModelResponse: ...
