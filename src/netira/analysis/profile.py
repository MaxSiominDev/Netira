import json
from typing import Literal
from uuid import UUID

from pydantic import BaseModel

from netira.ai.agent import Agent
from netira.ai.client import LLMClient
from netira.ai.tools import ToolRegistry
from netira.domain import PostSnapshot
from netira.metrics import post_has_text
from netira.taxonomy import Taxonomy

from .classification import BatchResult, PostClassification
from .evidence import Language, Nonblank
from .prompts import load_prompt
from .summary import Summary, summary_error, topic_excerpts
from .terms import CheckTerms, TermIndex, TermMatch, informative_term, normalized

type Status = Literal["classified", "unrelated", "insufficient_evidence"]


class ProposedTerm(BaseModel, extra="forbid"):
    term: Nonblank
    language: Language
    translation: Nonblank | None


class Assessment(BaseModel, extra="forbid"):
    classification_status: Status
    primary_category: str | None
    topic_post_ids: tuple[int, ...]
    supporting_post_ids: tuple[int, ...]
    summary: Summary
    terms: tuple[ProposedTerm, ...]
    shortfall_reason: Nonblank | None


class RecurringTerm(TermMatch):
    language: Language
    translation: str | None


class NarrativeStats(BaseModel):
    count: int
    share: float
    stance_counts: dict[str, int]
    qualifying_post_ids: tuple[int, ...]


class ChannelProfile(BaseModel):
    scope: Literal["text"] = "text"
    posts_analyzed: int
    posts_without_text: int
    classification_status: Status
    primary_category: str | None
    supporting_post_ids: tuple[int, ...]
    topic_post_ids: tuple[int, ...] = ()
    summary: Summary | None
    terms: tuple[RecurringTerm, ...]
    shortfall_reason: str | None
    narratives: dict[str, NarrativeStats]
    serious_findings: tuple[PostClassification, ...]
    needs_review: bool


def _fallback(taxonomy: Taxonomy, status: Status) -> str | None:
    return next((c.id for c in taxonomy.categories if c.role == status), None)


def textless_profile(
    taxonomy: Taxonomy, posts: tuple[PostSnapshot, ...]
) -> ChannelProfile:
    if any(post_has_text(post) for post in posts):
        raise ValueError("Expected a sample without text")
    return ChannelProfile(
        posts_analyzed=0,
        posts_without_text=len(posts),
        classification_status="insufficient_evidence",
        primary_category=_fallback(taxonomy, "insufficient_evidence"),
        supporting_post_ids=(),
        summary=None,
        terms=(),
        shortfall_reason="No text available for analysis.",
        narratives={},
        serious_findings=(),
        needs_review=True,
    )


def _aggregate(
    taxonomy: Taxonomy, classified: tuple[PostClassification, ...]
) -> dict[str, NarrativeStats]:
    stats = {}
    for category in taxonomy.categories:
        if category.role != "narrative":
            continue
        presence = set()
        stances: dict[str, set[int]] = {}
        for post in classified:
            for finding in post.findings:
                if finding.category_id != category.id:
                    continue
                presence.add(post.post_id)
                if finding.stance:
                    stances.setdefault(finding.stance, set()).add(post.post_id)
        qualifying = (
            presence
            if taxonomy.analysis_mode == "topic"
            else stances.get("endorsement", set())
        )
        stats[category.id] = NarrativeStats(
            count=len(presence),
            share=len(presence) / len(classified),
            stance_counts={stance: len(ids) for stance, ids in stances.items()},
            qualifying_post_ids=tuple(sorted(qualifying)),
        )
    return stats


def _vocabulary(
    assessment: Assessment, terms: TermIndex
) -> tuple[tuple[RecurringTerm, ...], str | None]:
    vocabulary = tuple(
        RecurringTerm(
            **terms.match(t.term).model_dump(),
            language=t.language,
            translation=t.translation,
        )
        for t in assessment.terms
        if informative_term(t.term, t.language)
    )
    shortfall = assessment.shortfall_reason
    if len(vocabulary) < 3 and len(vocabulary) < len(assessment.terms):
        shortfall = "Fewer than three proposed expressions remained after filtering."
    return vocabulary, shortfall


async def profile(
    agent: Agent,
    client: LLMClient,
    run_id: UUID,
    taxonomy: Taxonomy,
    posts: tuple[PostSnapshot, ...],
    results: tuple[BatchResult, ...],
) -> ChannelProfile:
    sample = tuple(post for post in posts if post_has_text(post))
    classified = tuple(post for batch in results for post in batch.posts)
    if len(classified) != len(sample) or {p.post_id for p in classified} != {
        post.first_message_id for post in sample
    }:
        raise ValueError("Incomplete or duplicate classifications")
    if not sample:
        return textless_profile(taxonomy, posts)

    terms = TermIndex(sample)
    stats = _aggregate(taxonomy, classified)
    eligible = {
        key: counts.qualifying_post_ids
        for key, counts in stats.items()
        if len(counts.qualifying_post_ids) >= 2
    }
    findings = {p.post_id: p for p in classified if p.findings}
    has_support = any(counts.qualifying_post_ids for counts in stats.values())

    excerpts = topic_excerpts(sample)

    def validate(assessment: Assessment) -> bool | str:
        topics = set(assessment.topic_post_ids)
        if (
            len(topics) != len(assessment.topic_post_ids)
            or not topics <= excerpts.keys()
        ):
            return "Use distinct topic_post_ids from topic_excerpts."
        if excerpts and not topics:
            return "Cite the post IDs from topic_excerpts that support the content description."

        ids = set(assessment.supporting_post_ids)
        if (
            len(ids) != len(assessment.supporting_post_ids)
            or not ids <= findings.keys()
        ):
            return "Use distinct supporting_post_ids from findings. Use [] without findings."
        if findings and not ids:
            return "Cite the findings behind the assessment even for a fallback status."

        primary = assessment.primary_category
        status = assessment.classification_status
        if status == "classified":
            if (
                primary not in eligible
                or len(ids) < 2
                or not ids.issubset(eligible[primary])
            ):
                return (
                    "Cite at least two qualifying posts for the same eligible category."
                )
        elif primary not in (None, _fallback(taxonomy, status)):
            return "Use null for primary_category when choosing a fallback."
        elif status == "unrelated" and has_support:
            return (
                "A qualifying post rules out unrelated. Review the qualifying_post_ids."
            )

        summary = assessment.summary
        if topics and (error := summary_error((summary.first,), topics)):
            return f"summary.first (topic_post_ids): {error}"
        if ids and (error := summary_error((summary.second,), ids)):
            return f"summary.second (supporting_post_ids): {error}"
        proposed = assessment.terms
        return (
            len(proposed) <= 5
            and (len(proposed) < 3) == bool(assessment.shortfall_reason)
            and len({normalized(t.term) for t in proposed}) == len(proposed)
            and all(terms.match(t.term).count >= 2 for t in proposed)
        )

    tools = ToolRegistry(run_id)
    tools.register(
        "check_terms",
        "Count distinct posts containing each original expression.",
        CheckTerms,
        allowed=lambda args: bool(args.terms),
        handler=terms.check,
    )
    assessment = await agent.run(
        client,
        instructions=load_prompt("profile"),
        prompt=json.dumps(
            {
                "taxonomy": taxonomy.model_dump(),
                "posts_analyzed": len(sample),
                "posts_without_text": len(posts) - len(sample),
                "findings": [p.model_dump() for p in findings.values()],
                "narratives": {key: value.model_dump() for key, value in stats.items()},
                "eligible": list(eligible),
                "topic_excerpts": [e.model_dump() for e in excerpts.values()],
                "term_candidates": terms.suggestions(),
            },
            ensure_ascii=False,
        ),
        tools=tools,
        output_type=Assessment,
        validate=validate,
    )
    flagged = {c.id for c in taxonomy.categories if c.flag_for_review}
    serious = []
    for post in findings.values():
        matches = tuple(f for f in post.findings if f.category_id in flagged)
        if matches:
            serious.append(PostClassification(post_id=post.post_id, findings=matches))
    status = assessment.classification_status
    summary = assessment.summary
    if not excerpts:
        summary = Summary(
            first="The available text does not establish a topic.",
            second=summary.second,
        )
    if not findings:
        status = "unrelated" if excerpts else "insufficient_evidence"
        summary = Summary(
            first=summary.first,
            second="The analysis found no evidence of the selected narratives in the sampled text."
            if excerpts
            else "There is too little information to assess the sampled posts.",
        )

    vocabulary, shortfall = _vocabulary(assessment, terms)
    return ChannelProfile(
        posts_analyzed=len(sample),
        posts_without_text=len(posts) - len(sample),
        classification_status=status,
        primary_category=(
            assessment.primary_category
            if status == "classified"
            else _fallback(taxonomy, status)
        ),
        topic_post_ids=assessment.topic_post_ids,
        supporting_post_ids=assessment.supporting_post_ids,
        summary=summary,
        terms=vocabulary,
        shortfall_reason=shortfall,
        narratives=stats,
        serious_findings=tuple(serious),
        needs_review=bool(serious) or status == "insufficient_evidence",
    )
