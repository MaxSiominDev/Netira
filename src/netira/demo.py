"""Replay a saved two-channel investigation through the normal collection and analysis tools"""

import json
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from dataclasses import replace
from functools import partial
from importlib.resources import files
from itertools import batched
from typing import Self

from pydantic import BaseModel, TypeAdapter, ValidationError, model_validator

from netira.ai.client import (
    LLMClient,
    ModelRequest,
    ModelResponse,
    ToolCall,
    ToolResult,
)
from netira.analysis.classification import BatchResult
from netira.analysis.profile import Assessment
from netira.analysis.selection import Selection
from netira.config import ConfigurationError, OutputSettings, Settings
from netira.domain import Attempt, ChannelSnapshot
from netira.domain.candidate import is_handle
from netira.extraction import extract_candidates
from netira.metrics import post_has_text
from netira.reporting.synthesis import Observations
from netira.taxonomy import Taxonomy
from netira.telegram.reader import HistoryItem, HistoryPage

DEMO_DATA = files("netira") / "demo_data"


def demo_settings(language: str | None, *, live_llm: bool) -> Settings:
    if live_llm:
        model_settings = partial(
            Settings,
            telegram_api_id=None,
            telegram_api_hash=None,
            telegram_request_limit=Settings.model_fields[
                "telegram_request_limit"
            ].default,
        )
        settings = (
            model_settings()
            if language is None
            else model_settings(report_language=language)
        )
    else:
        output = (
            OutputSettings()
            if language is None
            else OutputSettings(report_language=language)
        )
        # Only the validated output options apply to the offline script.
        settings = Settings.model_construct(
            **output.model_dump(exclude_unset=True), llm_model="scripted"
        )
    settings.data_dir = settings.data_dir / "demo"
    return settings


class DemoChannel(BaseModel, extra="forbid"):
    snapshot: ChannelSnapshot
    classifications: BatchResult
    assessment: Assessment


class Scenario(BaseModel, extra="forbid"):
    taxonomy: Taxonomy
    channels: tuple[DemoChannel, DemoChannel]
    selection: Selection
    summary: Observations

    @model_validator(mode="after")
    def check_sample(self) -> Self:
        seed, source = (ch.snapshot for ch in self.channels)
        if (
            not seed.username
            or not is_handle(seed.username)
            or seed.channel_id == source.channel_id
        ):
            raise ValueError("Invalid demo channels")
        candidates = {
            f"c{i}": c.target for i, c in enumerate(extract_candidates(seed), 1)
        }
        (choice,) = self.selection.choices
        if (
            choice.target != f"id:{source.channel_id}"
            or candidates.get(choice.candidate_id) != choice.target
            or self.selection.discovered != len(candidates)
            or len(set(self.selection.inspected_ids))
            != len(self.selection.inspected_ids)
            or choice.candidate_id not in self.selection.inspected_ids
            or not set(self.selection.inspected_ids) <= candidates.keys()
        ):
            raise ValueError("Demo selection does not match the sample")
        for ch in self.channels:
            posts = [p.first_message_id for p in ch.snapshot.posts if post_has_text(p)]
            if not posts or posts != [p.post_id for p in ch.classifications.posts]:
                raise ValueError("Demo classifications do not match the sample")
        return self

    @classmethod
    def load(cls) -> Self:
        try:
            return cls.model_validate_json((DEMO_DATA / "scenario.json").read_bytes())
        except (OSError, ValidationError) as exc:
            raise ConfigurationError(
                "Cannot load the bundled demo sample (scenario.json)"
            ) from exc


def hebrew_translations() -> dict[str, str] | None:
    try:
        return TypeAdapter(dict[str, str]).validate_json(
            (DEMO_DATA / "he.json").read_bytes()
        )
    except (OSError, ValidationError):
        return None


class DemoReader:
    def __init__(self, scenario: Scenario):
        self.snapshots = {
            ch.snapshot.channel_id: ch.snapshot for ch in scenario.channels
        }

    async def resolve_channel(self, attempt: Attempt, target: str | int) -> int:
        for cid, snapshot in self.snapshots.items():
            if target == cid or target == (snapshot.username or "").casefold():
                return cid
        raise ConfigurationError("Channel outside the saved demo sample")

    async def get_channel_details(
        self, attempt: Attempt, channel_id: int
    ) -> ChannelSnapshot:
        return replace(self.snapshots[channel_id], posts=())

    async def get_history(
        self, attempt: Attempt, channel_id: int, offset_id: int
    ) -> HistoryPage:
        items = (
            HistoryItem(m.message_id, m, post.grouped_id)
            for post in self.snapshots[channel_id].posts
            for m in post.messages
            if not offset_id or m.message_id < offset_id
        )
        return HistoryPage(
            tuple(sorted(items, key=lambda x: -x.message_id)), complete=True
        )


class _SelectionReplay:
    model = "scripted-selection"

    def __init__(self, selection: Selection):
        (self.choice,) = selection.choices
        self.groups = batched(selection.inspected_ids, 5)
        self.group: tuple[str, ...] = ()
        self.pending = set(self.choice.evidence)
        self.calls = 0

    async def generate(self, request: ModelRequest) -> ModelResponse:
        cursor = None
        if isinstance(request.input, ToolResult):
            page = json.loads(request.input.output)
            if "error" in page:
                raise ConfigurationError("Demo candidate inspection failed")
            for ref in page["references"].get(self.choice.candidate_id, []):
                key = ref["evidence_id"]
                if key in self.pending:
                    if ref["post_id"] != self.choice.evidence[key].post_id:
                        raise ConfigurationError(
                            "Demo citation no longer matches the selected post"
                        )
                    self.pending.remove(key)
            if self.pending and self.choice.candidate_id in self.group:
                cursor = page["next_cursor"]
                if not cursor:
                    raise ConfigurationError("Missing demo selection evidence")
        elif self.calls:
            raise ConfigurationError("Invalid saved demo selection")

        if cursor is None:
            self.group = next(self.groups, ())
        if self.group:
            if not request.tools:
                raise ConfigurationError(
                    "The tool round limit is too low to replay the fixed demo selection"
                )
            self.calls += 1
            args = json.dumps({"candidate_ids": self.group, "cursor": cursor})
            return ModelResponse(
                ToolCall(str(self.calls), "get_candidate_evidence", args)
            )
        choice = {
            "candidate_id": self.choice.candidate_id,
            "rationale": self.choice.rationale,
            "evidence_ids": list(self.choice.evidence),
        }
        return ModelResponse(json.dumps({"choices": [choice]}))


class DemoReplayError(RuntimeError):
    """Saved answers could not be validated against the current sample."""


class _Reply:
    model = "scripted"

    def __init__(self, answer: BaseModel, call: ToolCall | None = None):
        self.answer = answer
        self.call = call
        self.started = False

    async def generate(self, request: ModelRequest) -> ModelResponse:
        if not self.started:
            self.started = True
            if self.call:
                return ModelResponse(self.call)
        elif not isinstance(request.input, ToolResult):
            raise DemoReplayError("Saved demo answer failed validation")
        return ModelResponse(self.answer.model_dump_json())


def _answers(scenario: Scenario) -> Iterator[_Reply]:
    for channel in scenario.channels:
        yield _Reply(channel.classifications, ToolCall("read", "get_posts", "{}"))
        terms = [t.term for t in channel.assessment.terms]
        check = ToolCall("terms", "check_terms", json.dumps({"terms": terms}))
        yield _Reply(channel.assessment, check if terms else None)
    yield _Reply(scenario.summary)


class Replay:
    def __init__(self, scenario: Scenario):
        self.selection = scenario.selection
        self.answers = _answers(scenario)

    @asynccontextmanager
    async def select(self, settings: Settings) -> AsyncIterator[LLMClient]:
        yield _SelectionReplay(self.selection)

    @asynccontextmanager
    async def analyze(self, settings: Settings) -> AsyncIterator[LLMClient]:
        reply = next(self.answers, None)
        if reply is None:
            raise DemoReplayError("No saved answer for this demo request")
        yield reply
