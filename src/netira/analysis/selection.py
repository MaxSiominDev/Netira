import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from secrets import token_urlsafe
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from netira.ai.agent import Agent
from netira.ai.client import LLMClient
from netira.ai.tools import ToolRegistry
from netira.domain import RunStep, StepRole, StepStatus
from netira.domain.candidate import Candidate, Reference, ReferenceOrigin
from netira.taxonomy import Taxonomy

from .evidence import Nonblank
from .prompts import load_prompt

_PAGE_SIZE = 3


class _Request(BaseModel, extra="forbid"):
    candidate_ids: tuple[str, ...] = Field(min_length=1, max_length=5)
    cursor: str | None


class _Proposal(BaseModel, extra="forbid"):
    candidate_id: str
    rationale: Nonblank
    evidence_ids: tuple[str, ...] = Field(min_length=1)


class _Answer(BaseModel, extra="forbid"):
    choices: tuple[_Proposal, ...] = Field(max_length=5)


class ReferenceLocation(BaseModel, extra="forbid"):
    kind: str
    origin: ReferenceOrigin
    post_id: int | None
    message_id: int | None
    answer_index: int | None


class Choice(BaseModel, extra="forbid"):
    candidate_id: str
    target: str
    rationale: Nonblank
    evidence: dict[str, ReferenceLocation] = Field(min_length=1)


class Selection(BaseModel, extra="forbid"):
    discovered: int
    inspected_ids: tuple[str, ...]
    choices: tuple[Choice, ...]


class _Evidence(BaseModel):
    evidence_id: str
    kind: str
    link_target: str | None
    origin: ReferenceOrigin
    post_id: int | None
    excerpt: str | None


class _Page(BaseModel):
    references: dict[str, list[_Evidence]]
    next_cursor: str | None


def _preview(candidate_id: str, candidate: Candidate) -> dict[str, object]:
    excerpts = (r for r in candidate.references if r.excerpt and r.excerpt.strip())
    latest = max(excerpts, key=lambda r: r.timestamp, default=None)
    return {
        "candidate_id": candidate_id,
        "link_target": candidate.target
        if latest and latest.kind != "forward"
        else None,
        "reference_counts": Counter(r.kind for r in candidate.references),
        "distinct_posts": candidate.distinct_post_count,
        "preview": latest.excerpt if latest else None,
    }


def _ordered_references(candidate: Candidate) -> list[tuple[int, Reference]]:
    first = []
    repeats = []
    seen = set()
    # Number before paging so citations index the original extraction order.
    for index, ref in enumerate(candidate.references, 1):
        if ref.post_id in seen:
            repeats.append((index, ref))
        else:
            seen.add(ref.post_id)
            first.append((index, ref))
    return first + repeats


class _Inspection:
    def __init__(
        self,
        candidates: tuple[Candidate, ...],
        on_progress: Callable[[Selection], None] | None,
    ):
        self.candidates = {f"c{i}": c for i, c in enumerate(candidates, 1)}
        self.delivered: dict[str, dict[str, ReferenceLocation]] = {}
        self.cursors: dict[str, tuple[tuple[str, ...], int]] = {}
        self.on_progress = on_progress

    def result(self, choices: tuple[Choice, ...] = ()) -> Selection:
        return Selection(
            discovered=len(self.candidates),
            inspected_ids=tuple(self.delivered),
            choices=choices,
        )

    def allowed(self, request: _Request) -> bool:
        ids = request.candidate_ids
        if len(set(ids)) != len(ids) or any(key not in self.candidates for key in ids):
            return False
        if request.cursor is None:
            return True
        page = self.cursors.get(request.cursor)
        return page is not None and page[0] == ids

    def page(self, request: _Request) -> _Page:
        start = self.cursors[request.cursor][1] if request.cursor is not None else 0
        stop = start + _PAGE_SIZE
        references: dict[str, list[_Evidence]] = {}
        more = False
        for key in request.candidate_ids:
            candidate = self.candidates[key]
            ordered = _ordered_references(candidate)
            more |= len(ordered) > stop
            references[key] = []
            delivered = self.delivered.setdefault(key, {})
            for index, ref in ordered[start:stop]:
                evidence_id = f"{key}:r{index}"
                delivered[evidence_id] = ReferenceLocation(
                    kind=ref.kind,
                    origin=ref.origin,
                    post_id=ref.post_id,
                    message_id=ref.message_id,
                    answer_index=ref.answer_index,
                )
                references[key].append(
                    _Evidence(
                        evidence_id=evidence_id,
                        kind=ref.kind,
                        link_target=candidate.target if ref.kind != "forward" else None,
                        origin=ref.origin,
                        post_id=ref.post_id,
                        excerpt=ref.excerpt,
                    )
                )
        cursor = None
        if more:
            cursor = token_urlsafe(9)
            self.cursors[cursor] = request.candidate_ids, stop
        if self.on_progress:
            self.on_progress(self.result())
        return _Page(references=references, next_cursor=cursor)

    def valid(self, answer: _Answer) -> bool:
        selected = set()
        for choice in answer.choices:
            key = choice.candidate_id
            ids = set(choice.evidence_ids)
            if (
                key in selected
                or key not in self.delivered
                or len(ids) != len(choice.evidence_ids)
                or not ids <= self.delivered[key].keys()
            ):
                return False
            selected.add(key)
        return True


async def select(
    agent: Agent,
    client: LLMClient,
    run_id: UUID,
    taxonomy: Taxonomy,
    candidates: tuple[Candidate, ...],
    *,
    on_progress: Callable[[Selection], None] | None = None,
) -> Selection:
    inspection = _Inspection(candidates, on_progress)
    if on_progress:
        on_progress(inspection.result())
    if not candidates:
        return inspection.result()
    tools = ToolRegistry(run_id)
    tools.register(
        "get_candidate_evidence",
        "Inspect one to five distinct candidates. Use null for the first cursor.",
        _Request,
        allowed=inspection.allowed,
        handler=inspection.page,
    )
    prompt = {
        "taxonomy": taxonomy.model_dump(mode="json"),
        "candidates": [
            _preview(key, candidate) for key, candidate in inspection.candidates.items()
        ],
    }
    answer = await agent.run(
        client,
        instructions=load_prompt("selection"),
        prompt=json.dumps(prompt, ensure_ascii=False),
        tools=tools,
        output_type=_Answer,
        validate=inspection.valid,
    )
    return inspection.result(
        tuple(
            Choice(
                target=inspection.candidates[item.candidate_id].target,
                candidate_id=item.candidate_id,
                rationale=item.rationale,
                evidence={
                    key: inspection.delivered[item.candidate_id][key]
                    for key in item.evidence_ids
                },
            )
            for item in answer.choices
        )
    )


@dataclass(frozen=True, slots=True)
class Resolution:
    step: RunStep
    identity: Literal["verified", "unverified", "suspicious"] | None
    outcome: Literal[
        "included", "duplicate", "seed", "conflict", "unavailable", "pending"
    ]


def resolutions(steps: tuple[RunStep, ...]) -> tuple[Resolution, ...]:
    seed = next(s.resolved_channel_id for s in steps if s.role == StepRole.SEED)
    included = set()
    results = []
    for step in steps:
        if step.role != StepRole.SELECTED:
            continue
        channel_id = step.resolved_channel_id
        numeric = step.target.startswith("id:")
        if step.error_code == "CHANNEL_ID_CHANGED" or (
            numeric and channel_id is not None and step.target != f"id:{channel_id}"
        ):
            results.append(Resolution(step, "suspicious", "conflict"))
        elif step.status == StepStatus.FAILED:
            results.append(Resolution(step, None, "unavailable"))
        elif step.status != StepStatus.COMPLETED or channel_id is None:
            results.append(Resolution(step, None, "pending"))
        else:
            identity: Literal["verified", "unverified"] = (
                "verified" if numeric else "unverified"
            )
            if channel_id == seed:
                results.append(Resolution(step, identity, "seed"))
            elif channel_id in included:
                results.append(Resolution(step, identity, "duplicate"))
            else:
                results.append(Resolution(step, identity, "included"))
                included.add(channel_id)
    return tuple(results)
