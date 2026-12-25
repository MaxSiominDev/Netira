from collections.abc import Callable
from uuid import UUID

from pydantic import BaseModel, ValidationError

from .client import ToolCall, ToolResult, ToolSpec
from .errors import ModelError


class ToolRejectedError(ModelError):
    pass


class ToolRegistry:
    def __init__(self, run_id: UUID):
        self.run_id = run_id
        self._tools: dict[str, tuple[ToolSpec, Callable[[str], str]]] = {}

    @property
    def specs(self) -> tuple[ToolSpec, ...]:
        return tuple(spec for spec, _ in self._tools.values())

    def register[T: BaseModel](
        self,
        name: str,
        description: str,
        parameters: type[T],
        *,
        allowed: Callable[[T], bool],
        handler: Callable[[T], BaseModel],
    ) -> None:
        if name in self._tools:
            raise ValueError(f"Tool {name} already registered")
        if parameters.model_config.get("extra") != "forbid":
            raise ValueError("Tool parameters must forbid extra fields")

        def invoke(raw: str) -> str:
            try:
                arguments = parameters.model_validate_json(raw, strict=True)
            except ValidationError:
                raise ToolRejectedError("INVALID_ARGUMENTS") from None
            if not allowed(arguments):
                raise ToolRejectedError("NOT_ALLOWED")
            return handler(arguments).model_dump_json()

        self._tools[name] = ToolSpec(name, description, parameters), invoke

    def dispatch(self, call: ToolCall) -> ToolResult:
        tool = self._tools.get(call.name)
        if tool is None:
            raise ToolRejectedError("UNKNOWN_TOOL")
        _, invoke = tool
        return ToolResult(call.call_id, invoke(call.arguments))
