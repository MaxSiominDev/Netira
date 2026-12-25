from typing import cast

from openai import AsyncOpenAI, omit, pydantic_function_tool
from openai.types.chat import ChatCompletion, ChatCompletionMessageParam

from netira.ai.client import ModelRequest, ModelResponse, ToolCall, ToolResult
from netira.ai.errors import ModelError

from .common import OpenAIClient, model_response, strict_schema, tool_call


def _output(response: ChatCompletion) -> str | ToolCall:
    if not isinstance(response.choices, list) or len(response.choices) != 1:
        raise ModelError("MODEL_INVALID_RESPONSE")
    choice = response.choices[0]
    message = choice.message
    if choice.finish_reason == "content_filter" or message.refusal:
        raise ModelError("MODEL_REFUSAL")
    if choice.finish_reason == "length":
        raise ModelError("MODEL_INCOMPLETE")
    if message.role != "assistant" or message.function_call:
        raise ModelError("MODEL_INVALID_RESPONSE")
    if message.tool_calls is not None and not isinstance(message.tool_calls, list):
        raise ModelError("MODEL_INVALID_RESPONSE")
    calls = message.tool_calls or []
    if len(calls) > 1:
        raise ModelError("MODEL_MULTIPLE_CALLS")
    if choice.finish_reason == "tool_calls" and calls and calls[0].type == "function":
        call = calls[0]
        return tool_call(call.id, call.function.name, call.function.arguments)
    if (
        choice.finish_reason == "stop"
        and not calls
        and message.content
        and message.content.strip()
    ):
        return message.content
    raise ModelError("MODEL_INVALID_RESPONSE")


class ChatCompletionsClient(OpenAIClient):
    def __init__(self, sdk: AsyncOpenAI, model: str, max_output_tokens: int):
        super().__init__(sdk, model, max_output_tokens)
        self._history: list[ChatCompletionMessageParam] = []

    async def _generate(self, request: ModelRequest) -> ModelResponse:
        messages = self._history.copy()
        if not messages:
            messages.append({"role": "system", "content": request.instructions})
        if isinstance(request.input, ToolResult):
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": request.input.call_id,
                    "content": request.input.output,
                }
            )
        else:
            messages.append({"role": "user", "content": request.input})

        response = await self.sdk.chat.completions.create(
            model=self.model,
            messages=messages,
            store=False,
            reasoning_effort="none" if self.model == "gpt-6-luna" else omit,
            max_completion_tokens=self.max_output_tokens,
            tools=[
                pydantic_function_tool(
                    tool.parameters, name=tool.name, description=tool.description
                )
                for tool in request.tools
            ]
            or omit,
            parallel_tool_calls=False if request.tools else omit,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": request.output_type.__name__,
                    "strict": True,
                    "schema": strict_schema(request.output_type),
                },
            },
        )
        result = model_response(
            lambda: _output(response),
            response.usage.prompt_tokens if response.usage else None,
            response.usage.completion_tokens if response.usage else None,
            response.model,
        )
        messages.append(
            cast(ChatCompletionMessageParam, response.choices[0].message.to_dict())
        )
        self._history = messages
        return result
