from typing import cast

from openai import AsyncOpenAI, omit, pydantic_responses_function_tool
from openai.types.responses import Response, ResponseInputParam, ResponseOutputMessage

from netira.ai.client import ModelRequest, ModelResponse, ToolCall, ToolResult
from netira.ai.errors import ModelError, TransientModelError

from .common import OpenAIClient, model_response, strict_schema, tool_call


def _message_text(message: ResponseOutputMessage) -> str:
    if message.role != "assistant":
        raise ModelError("MODEL_INVALID_RESPONSE")
    parts = []
    for part in message.content:
        if part.type == "refusal":
            raise ModelError("MODEL_REFUSAL")
        if part.type != "output_text" or not isinstance(part.text, str):
            raise ModelError("MODEL_INVALID_RESPONSE")
        parts.append(part.text)
    return "".join(parts)


def _output(response: Response) -> str | ToolCall:
    if response.status == "incomplete":
        raise ModelError("MODEL_INCOMPLETE")
    if response.status == "failed" and response.error:
        code: str = response.error.code
        if code == "context_length_exceeded":
            raise ModelError("MODEL_CONTEXT_EXCEEDED")
        if code == "server_error":
            raise TransientModelError("MODEL_SERVER_ERROR")
        if code == "rate_limit_exceeded":
            raise TransientModelError("MODEL_RATE_LIMIT")
        raise ModelError("MODEL_REQUEST_REJECTED")
    if response.status != "completed" or response.error:
        raise ModelError("MODEL_INVALID_RESPONSE")
    call = None
    text = ""
    for item in response.output:
        if item.type not in ("function_call", "message", "reasoning"):
            raise ModelError("MODEL_INVALID_RESPONSE")
        if item.status not in (None, "completed"):
            raise ModelError("MODEL_INCOMPLETE")
        if item.type == "function_call":
            if call:
                raise ModelError("MODEL_MULTIPLE_CALLS")
            call = tool_call(item.call_id, item.name, item.arguments)
        elif item.type == "message":
            content = _message_text(item)
            if item.phase in (None, "final_answer"):
                text += content
    if call:
        return call
    if not text.strip():
        raise ModelError("MODEL_INVALID_RESPONSE")
    return text


class ResponsesClient(OpenAIClient):
    def __init__(self, sdk: AsyncOpenAI, model: str, max_output_tokens: int):
        super().__init__(sdk, model, max_output_tokens)
        self._history: ResponseInputParam = []

    async def _generate(self, request: ModelRequest) -> ModelResponse:
        items = self._history.copy()
        if not items:
            items.append({"role": "system", "content": request.instructions})
        if isinstance(request.input, ToolResult):
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": request.input.call_id,
                    "output": request.input.output,
                }
            )
        else:
            items.append({"role": "user", "content": request.input})

        response = await self.sdk.responses.create(
            model=self.model,
            input=items,
            store=False,
            include=["reasoning.encrypted_content"],
            max_output_tokens=self.max_output_tokens,
            tools=[
                pydantic_responses_function_tool(
                    tool.parameters, name=tool.name, description=tool.description
                )
                for tool in request.tools
            ]
            or omit,
            parallel_tool_calls=False if request.tools else omit,
            text={
                "format": {
                    "type": "json_schema",
                    "strict": True,
                    "name": request.output_type.__name__,
                    "schema": strict_schema(request.output_type),
                }
            },
        )
        result = model_response(
            lambda: _output(response),
            response.usage.input_tokens if response.usage else None,
            response.usage.output_tokens if response.usage else None,
            response.model,
        )
        items.extend(
            cast(ResponseInputParam, [item.to_dict() for item in response.output])
        )
        self._history = items
        return result
