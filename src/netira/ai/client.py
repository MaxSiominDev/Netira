from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    parameters: type[BaseModel]


@dataclass(frozen=True, slots=True)
class ToolCall:
    call_id: str
    name: str
    arguments: str


@dataclass(frozen=True, slots=True)
class ToolResult:
    call_id: str
    output: str


@dataclass(frozen=True, slots=True)
class ModelRequest:
    instructions: str
    input: str | ToolResult
    tools: tuple[ToolSpec, ...]
    output_type: type[BaseModel]


@dataclass(frozen=True, slots=True)
class ModelResponse:
    output: str | ToolCall
    input_tokens: int | None = None
    output_tokens: int | None = None
    model: str | None = None


class LLMClient(Protocol):
    """One conversation. Advance history only after a successful turn."""

    @property
    def model(self) -> str: ...

    async def generate(self, request: ModelRequest) -> ModelResponse: ...
