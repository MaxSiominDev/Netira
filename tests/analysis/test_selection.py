import asyncio
import json
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock
from uuid import uuid4

import pytest

from netira.ai.agent import Agent
from netira.ai.client import ModelRequest, ModelResponse, ToolCall, ToolResult
from netira.ai.errors import ModelError
from netira.ai.executor import LLMRequestExecutor
from netira.analysis.selection import Selection, resolutions, select
from netira.domain import (
    ChannelSnapshot,
    MessageEntity,
    MessageSnapshot,
    PollSnapshot,
    PollText,
    PostSnapshot,
    RunStep,
    StepRole,
    StepStatus,
)
from netira.extraction import extract_candidates
from netira.taxonomy import load_taxonomy

NOW = datetime(2026, 1, 1, tzinfo=UTC)
SEED = ChannelSnapshot(
    67890,
    NOW,
    "Hidden title",
    description="@press",
    posts=(
        PostSnapshot((MessageSnapshot(3, NOW, "@press and @press"),)),
        PostSnapshot((MessageSnapshot(2, NOW + timedelta(hours=1), "Latest @press"),)),
        PostSnapshot(
            (MessageSnapshot(1, NOW, is_forwarded=True, forward_channel_id=34567),)
        ),
    ),
)


def lookup(*ids: str, cursor: str | None = None, call: str = "a") -> ToolCall:
    arguments = json.dumps({"candidate_ids": ids, "cursor": cursor})
    return ToolCall(call, "get_candidate_evidence", arguments)


def answer(*ids: str, twice: bool = False) -> str:
    item = {"candidate_id": "c1", "rationale": "Repeated mentions", "evidence_ids": ids}
    return json.dumps({"choices": [item, item] if twice else [item]})


class Script:
    model = "test"

    def __init__(self, *turns: ToolCall | str):
        self.turns = iter(turns)
        self.requests: list[ModelRequest] = []
        self.progress: list[Selection] = []

    async def generate(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        return ModelResponse(next(self.turns))

    def run(self, seed: ChannelSnapshot = SEED) -> Selection:
        store = Mock()
        store.get_run.return_value.llm_requests_used = 0
        store.get_run.return_value.llm_request_limit = 40
        store.reserve_llm_request.return_value = 1
        agent = Agent(LLMRequestExecutor(store, timeout_seconds=5), tool_round_limit=6)
        return asyncio.run(
            select(
                agent,
                self,
                uuid4(),
                load_taxonomy(),
                extract_candidates(seed),
                on_progress=self.progress.append,
            )
        )


def test_preview_and_paged_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("netira.analysis.selection.token_urlsafe", lambda _: "next")
    script = Script(
        lookup("c1", "c2"),
        lookup("c1", "c2", cursor="next", call="b"),
        answer("c1:r2", "c1:r3"),
    )
    selection = script.run()
    assert selection.discovered == 2
    assert selection.inspected_ids == ("c1", "c2")
    assert selection.choices[0].target == "press"
    evidence = selection.choices[0].evidence
    assert tuple(evidence) == ("c1:r2", "c1:r3")
    assert evidence["c1:r2"].message_id == 3
    assert evidence["c1:r3"].message_id == 2
    prompt, first, second = [r.input for r in script.requests]
    assert isinstance(prompt, str)
    assert all(value not in prompt for value in ("Hidden title", "67890", "34567"))
    press, forward = json.loads(prompt)["candidates"]
    assert press["preview"] == "Latest @press"
    assert press["reference_counts"] == {"mention": 4}
    assert press["distinct_posts"] == 2
    assert forward["preview"] is None
    assert forward["link_target"] is None
    assert isinstance(first, ToolResult) and isinstance(second, ToolResult)
    page = json.loads(first.output)
    assert page["next_cursor"] == "next"
    refs = page["references"]["c1"]
    assert [r["evidence_id"] for r in refs] == ["c1:r1", "c1:r3", "c1:r4"]
    assert refs[-1]["origin"] == "description"
    assert page["references"]["c2"][0]["kind"] == "forward"
    assert "34567" not in first.output
    last = json.loads(second.output)
    assert last["next_cursor"] is None
    assert last["references"]["c1"][0]["evidence_id"] == "c1:r2"


def test_mentions_in_the_same_excerpt_identify_their_own_candidate() -> None:
    text = "For ads @AdTeam. For evidence of hate crimes @monitor."
    seed = ChannelSnapshot(1, NOW, "Seed", description=text)
    script = Script(lookup("c1", "c2"), answer("c1:r1"))
    script.run(seed)
    prompt, result = [r.input for r in script.requests]
    assert isinstance(prompt, str) and isinstance(result, ToolResult)
    refs = json.loads(result.output)["references"]
    for candidate in json.loads(prompt)["candidates"]:
        ref = refs[candidate["candidate_id"]][0]
        assert ref["excerpt"] == candidate["preview"] == text
        assert ref["link_target"] == candidate["link_target"]
    assert {values[0]["link_target"] for values in refs.values()} == {
        "adteam",
        "monitor",
    }


def test_forwarded_poll_previews_question_without_disclosing_answers() -> None:
    question = "Did you witness a hate crime?"
    message = MessageSnapshot(
        1,
        NOW,
        is_forwarded=True,
        forward_channel_id=34567,
        poll=PollSnapshot(PollText(question), (PollText("private option"),)),
    )
    seed = ChannelSnapshot(1, NOW, "Seed", posts=(PostSnapshot((message,)),))
    assert extract_candidates(seed, rules_version=8)[0].references[0].excerpt is None
    script = Script(lookup("c1"), answer("c1:r1"))
    script.run(seed)
    prompt, result = [r.input for r in script.requests]
    assert isinstance(prompt, str) and isinstance(result, ToolResult)
    ref = json.loads(result.output)["references"]["c1"][0]
    assert ref["kind"] == "forward" and ref["origin"] == "poll_question"
    assert ref["excerpt"] == json.loads(prompt)["candidates"][0]["preview"] == question
    assert "private option" not in prompt + result.output
    assert "34567" not in prompt + result.output


def test_masked_link_shows_destination_alongside_label_without_hidden_query() -> None:
    url = "https://t.me/Actual/12?start=private-value"
    message = MessageSnapshot(
        1, NOW, "@wrong", entities=(MessageEntity("text_url", 0, 6, url),)
    )
    seed = ChannelSnapshot(1, NOW, "Seed", posts=(PostSnapshot((message,)),))
    script = Script(lookup("c1"), answer("c1:r1"))
    selection = script.run(seed)
    prompt, result = [r.input for r in script.requests]
    assert isinstance(prompt, str) and isinstance(result, ToolResult)
    assert "private-value" not in prompt + result.output
    (preview,) = json.loads(prompt)["candidates"]
    (reference,) = json.loads(result.output)["references"]["c1"]
    assert preview["preview"] == reference["excerpt"] == "@wrong"
    assert preview["link_target"] == reference["link_target"] == "actual"
    assert selection.choices[0].target == "actual"


@pytest.mark.parametrize(
    "invalid",
    [
        answer(),
        answer("c1:r1", "c1:r1"),
        answer("c1:r1", twice=True),
        answer("c1:r1", "c2:r1"),
        answer("c1:r2"),
        answer("c1:r999"),
    ],
)
def test_rejects_all_invalid_choices_after_one_correction(invalid: str) -> None:
    script = Script(lookup("c1", "c2"), invalid, invalid)
    with pytest.raises(ModelError, match="INVALID_OUTPUT|INVALID_EVIDENCE"):
        script.run()
    assert script.progress[-1] == Selection(
        discovered=2, inspected_ids=("c1", "c2"), choices=()
    )


@pytest.mark.parametrize(
    "invalid",
    [lookup(), lookup("c1", "c1"), lookup("c3"), lookup("c1", cursor="unknown")],
)
def test_bad_lookup_does_not_disclose_evidence(invalid: ToolCall) -> None:
    script = Script(invalid, answer("c1:r1"))
    with pytest.raises(ModelError, match="INVALID_EVIDENCE"):
        script.run()
    assert not script.progress[-1].inspected_ids


def test_cursor_cannot_be_reused_with_other_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("netira.analysis.selection.token_urlsafe", lambda _: "next")
    script = Script(
        lookup("c1"), lookup("c2", cursor="next", call="b"), '{"choices":[]}'
    )
    assert script.run().inspected_ids == ("c1",)
    correction = script.requests[-1].input
    assert isinstance(correction, ToolResult)
    assert json.loads(correction.output) == {"error": "NOT_ALLOWED"}


def test_no_candidates_skips_model() -> None:
    script = Script()
    assert not script.run(ChannelSnapshot(1, NOW, "Empty")).choices
    assert not script.requests


def test_identity_tracks_the_link_even_when_several_links_share_a_snapshot() -> None:
    run_id = uuid4()

    def step(
        number: int, target: str, channel: int | None, error: str | None = None
    ) -> RunStep:
        return RunStep(
            number,
            run_id,
            StepRole.SEED if number == 1 else StepRole.SELECTED,
            target,
            channel,
            StepStatus.FAILED if error else StepStatus.COMPLETED,
            1,
            NOW,
            NOW,
            error,
            None,
        )

    steps = (
        step(1, "seed", 1),
        step(2, "id:2", 2),
        step(3, "alias", 2),
        step(4, "oldseed", 1),
        step(5, "changed", 3, "CHANNEL_ID_CHANGED"),
        step(6, "missing", None, "NOT_FOUND"),
    )
    assert [(r.identity, r.outcome) for r in resolutions(steps)] == [
        ("verified", "included"),
        ("unverified", "duplicate"),
        ("unverified", "seed"),
        ("suspicious", "conflict"),
        (None, "unavailable"),
    ]
