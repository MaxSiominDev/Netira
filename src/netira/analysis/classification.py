import json
from typing import Literal
from uuid import UUID

from pydantic import BaseModel

from netira.ai.agent import Agent
from netira.ai.client import LLMClient
from netira.ai.tools import ToolRegistry
from netira.domain import PostSnapshot
from netira.taxonomy import Taxonomy

from .evidence import Citation, Nonblank, Source, sources, verified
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


class GetPosts(BaseModel, extra="forbid"):
    pass


class PostSources(BaseModel):
    post_id: int
    sources: tuple[Source, ...]


class BatchSources(BaseModel):
    posts: tuple[PostSources, ...]


async def classify(
    agent: Agent,
    client: LLMClient,
    run_id: UUID,
    taxonomy: Taxonomy,
    posts: tuple[PostSnapshot, ...],
) -> BatchResult:
    index = {
        post.first_message_id: {s.source_id: s for s in sources(post)} for post in posts
    }
    if not index or len(index) != len(posts) or not all(index.values()):
        raise ValueError("Expected distinct text-bearing posts")
    categories = {c.id for c in taxonomy.categories if c.role == "narrative"}
    delivered = False

    def get_posts(_: GetPosts) -> BatchSources:
        nonlocal delivered
        delivered = True
        return BatchSources(
            posts=tuple(
                PostSources(post_id=post_id, sources=tuple(fields.values()))
                for post_id, fields in index.items()
            )
        )

    def validate(batch: BatchResult) -> bool:
        if not delivered or len(batch.posts) != len(index):
            return False
        if {post.post_id for post in batch.posts} != index.keys():
            return False
        return all(
            finding.category_id in categories
            and (finding.stance is None) == (taxonomy.analysis_mode == "topic")
            and verified(
                finding.evidence,
                index[post.post_id],
                endorsement=finding.stance == "endorsement",
            )
            for post in batch.posts
            for finding in post.findings
        )

    tools = ToolRegistry(run_id)
    tools.register(
        "get_posts",
        "Read every text source in this batch.",
        GetPosts,
        allowed=lambda _: True,
        handler=get_posts,
    )
    return await agent.run(
        client,
        instructions=load_prompt("classification"),
        prompt=json.dumps(
            {"taxonomy": taxonomy.model_dump(), "post_ids": list(index)},
            ensure_ascii=False,
        ),
        tools=tools,
        output_type=BatchResult,
        validate=validate,
    )
