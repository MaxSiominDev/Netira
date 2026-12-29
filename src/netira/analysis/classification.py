import json
from collections import Counter
from collections.abc import Callable
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, JsonValue, OnErrorOmit, ValidationError

from netira.ai.agent import Agent
from netira.ai.client import LLMClient
from netira.ai.tools import ToolRegistry
from netira.domain import PostSnapshot
from netira.taxonomy import Taxonomy

from .evidence import Citation, Nonblank, Source, evidence_error, sources
from .prompts import load_prompt


class Finding(BaseModel, extra="forbid"):
    category_id: str
    stance: Literal["endorsement", "rejection", "reporting", "unclear"] | None
    rationale: Nonblank
    evidence: tuple[Citation, ...]


class PostClassification(BaseModel, extra="forbid"):
    post_id: int
    findings: tuple[Finding, ...]


class BatchResult(BaseModel, extra="forbid"):
    posts: tuple[PostClassification, ...]


def _batch_type(taxonomy: Taxonomy) -> type[BatchResult]:
    categories: list[JsonValue] = [
        c.id for c in taxonomy.categories if c.role == "narrative"
    ]

    class NarrativeFinding(Finding):
        category_id: str = Field(json_schema_extra={"enum": categories})

    class ClassifiedPost(PostClassification):
        findings: tuple[NarrativeFinding, ...]

    class ClassifiedBatch(BatchResult):
        posts: tuple[ClassifiedPost, ...]

    return ClassifiedBatch


class GetPosts(BaseModel, extra="forbid"):
    pass


class PostSources(BaseModel):
    post_id: int
    sources: tuple[Source, ...]


class BatchSources(BaseModel):
    posts: tuple[PostSources, ...]


class _InvalidPost(BaseModel):
    post_id: int


class _PartialBatch(BaseModel, extra="forbid"):
    posts: tuple[OnErrorOmit[PostClassification | _InvalidPost], ...]


class _Review:
    def __init__(
        self,
        taxonomy: Taxonomy,
        posts: tuple[PostSnapshot, ...],
        on_progress: Callable[[BatchResult], None] | None,
    ):
        self.index = {
            post.first_message_id: {s.source_id: s for s in sources(post)}
            for post in posts
        }
        if (
            not self.index
            or len(self.index) != len(posts)
            or not all(self.index.values())
        ):
            raise ValueError("Expected distinct text-bearing posts")
        self.categories = {c.id for c in taxonomy.categories if c.role == "narrative"}
        self.topic = taxonomy.analysis_mode == "topic"
        self.on_progress = on_progress
        self.accepted: dict[int, PostClassification] = {}
        self.delivered = False

    def get_posts(self, _: GetPosts) -> BatchSources:
        self.delivered = True
        return BatchSources(
            posts=tuple(
                PostSources(post_id=post_id, sources=tuple(fields.values()))
                for post_id, fields in self.index.items()
                if post_id not in self.accepted
            )
        )

    def _error(self, post: PostClassification | _InvalidPost) -> str | None:
        if isinstance(post, _InvalidPost):
            return "invalid post schema"
        fields = self.index[post.post_id]
        for finding in post.findings:
            if finding.category_id not in self.categories:
                return "use a narrative category or return empty findings"
            if (finding.stance is None) != self.topic:
                return "stance must be null" if self.topic else "stance is required"
            error = evidence_error(
                finding.evidence,
                fields,
                stance=finding.stance,
            )
            if error:
                return error
        return None

    def validate(self, batch: BatchResult | _PartialBatch) -> bool | str:
        if not self.delivered:
            return "Call get_posts before answering."
        counts = Counter(p.post_id for p in batch.posts)
        by_id = {p.post_id: p for p in batch.posts}
        errors = {}
        new = {}
        for pid in self.index:
            if pid in self.accepted:
                continue
            if pid not in by_id:
                errors[pid] = "missing post"
            elif counts[pid] > 1:
                errors[pid] = "duplicate post"
            elif error := self._error(by_id[pid]):
                errors[pid] = error
            else:
                new[pid] = PostClassification.model_validate(by_id[pid].model_dump())

        # A repair may repeat the full batch. Never replace a checkpointed finding
        unexpected = any(
            pid not in self.accepted
            or counts[pid] != 1
            or by_id[pid].model_dump() != self.accepted[pid].model_dump()
            for pid in by_id.keys() - new.keys()
        )
        if not errors and (isinstance(batch, _PartialBatch) or unexpected):
            pending = [pid for pid in self.index if pid not in self.accepted]
            return f"Unexpected post IDs. Return exactly these posts: {pending}."

        self.accepted.update(new)
        if not errors:
            return True
        if new and self.on_progress:
            self.on_progress(BatchResult(posts=tuple(new.values())))
        return "Return only these posts, each once. Errors by post_id: " + json.dumps(
            errors
        )

    def invalid_output(self, output: str) -> str | None:
        # Keep valid siblings when a single row fails schema validation.
        try:
            batch = _PartialBatch.model_validate_json(output, strict=True)
        except ValidationError:
            return None
        feedback = self.validate(batch)
        return feedback if isinstance(feedback, str) else None


async def classify(
    agent: Agent,
    client: LLMClient,
    run_id: UUID,
    taxonomy: Taxonomy,
    posts: tuple[PostSnapshot, ...],
    *,
    on_progress: Callable[[BatchResult], None] | None = None,
) -> BatchResult:
    review = _Review(taxonomy, posts, on_progress)
    tools = ToolRegistry(run_id)
    tools.register(
        "get_posts",
        "Read every text source in this batch.",
        GetPosts,
        allowed=lambda _: True,
        handler=review.get_posts,
    )
    await agent.run(
        client,
        instructions=load_prompt("classification"),
        prompt=json.dumps(
            {"taxonomy": taxonomy.model_dump(), "post_ids": list(review.index)},
            ensure_ascii=False,
        ),
        tools=tools,
        output_type=_batch_type(taxonomy),
        validate=review.validate,
        on_invalid_output=review.invalid_output,
    )
    return BatchResult(posts=tuple(review.accepted[pid] for pid in review.index))
