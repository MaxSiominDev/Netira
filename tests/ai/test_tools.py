from unittest.mock import Mock
from uuid import uuid4

import pytest
from pydantic import BaseModel

from netira.ai.client import ToolCall, ToolResult, ToolSpec
from netira.ai.tools import ToolRegistry, ToolRejectedError


class Lookup(BaseModel, extra="forbid"):
    evidence_id: str


class Evidence(BaseModel):
    excerpt: str


def registry_for(handler: Mock) -> ToolRegistry:
    tools = ToolRegistry(uuid4())
    tools.register(
        "get_evidence",
        "Read one reference",
        Lookup,
        allowed=lambda lookup: lookup.evidence_id == "E17",
        handler=handler,
    )
    return tools


def test_registration_exposes_schema_and_dispatch_correlates_by_call_id() -> None:
    handler = Mock(return_value=Evidence(excerpt="Read @news for details."))
    tools = registry_for(handler)
    assert tools.specs == (ToolSpec("get_evidence", "Read one reference", Lookup),)
    result = tools.dispatch(ToolCall("call_1", "get_evidence", '{"evidence_id":"E17"}'))
    handler.assert_called_once_with(Lookup(evidence_id="E17"))
    assert result == ToolResult("call_1", '{"excerpt":"Read @news for details."}')


@pytest.mark.parametrize(
    ("name", "arguments", "reason"),
    [
        ("other_tool", '{"evidence_id":"E17"}', "UNKNOWN_TOOL"),
        ("get_evidence", "{", "INVALID_ARGUMENTS"),
        ("get_evidence", "{}", "INVALID_ARGUMENTS"),
        ("get_evidence", '{"evidence_id":17}', "INVALID_ARGUMENTS"),
        ("get_evidence", '{"evidence_id":"E17","run_id":"other"}', "INVALID_ARGUMENTS"),
        ("get_evidence", '{"evidence_id":"E99"}', "NOT_ALLOWED"),
    ],
)
def test_rejected_calls_never_reach_handler(
    name: str, arguments: str, reason: str
) -> None:
    handler = Mock()
    with pytest.raises(ToolRejectedError, match=reason):
        registry_for(handler).dispatch(ToolCall("call_1", name, arguments))
    handler.assert_not_called()


def test_handler_failure_is_not_treated_as_an_invalid_argument() -> None:
    handler = Mock(side_effect=ValueError("broken local record"))
    with pytest.raises(ValueError, match="broken local record"):
        registry_for(handler).dispatch(
            ToolCall("call_1", "get_evidence", '{"evidence_id":"E17"}')
        )
    handler.assert_called_once()


def test_registry_rejects_duplicate_tools_and_open_arguments() -> None:
    tools = registry_for(Mock())
    with pytest.raises(ValueError, match="already registered"):
        tools.register("get_evidence", "Read", Lookup, allowed=Mock(), handler=Mock())
    with pytest.raises(ValueError, match="forbid"):
        tools.register("open", "Read", Evidence, allowed=Mock(), handler=Mock())


def test_reference_from_another_run_is_not_in_scope() -> None:
    handler = Mock()
    first = registry_for(handler)
    second = ToolRegistry(uuid4())
    second.register(
        "get_evidence",
        "Read one reference",
        Lookup,
        allowed=lambda lookup: lookup.evidence_id == "E99",
        handler=handler,
    )
    call = ToolCall("call_1", "get_evidence", '{"evidence_id":"E99"}')
    with pytest.raises(ToolRejectedError, match="NOT_ALLOWED"):
        first.dispatch(call)
    handler.assert_not_called()
    handler.return_value = Evidence(excerpt="Another run.")
    assert second.dispatch(call).output == '{"excerpt":"Another run."}'
    handler.assert_called_once_with(Lookup(evidence_id="E99"))
