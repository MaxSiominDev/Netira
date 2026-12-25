import asyncio
import json
from datetime import UTC, datetime
from unittest.mock import Mock
from uuid import uuid4

import pytest

from netira.ai.agent import Agent
from netira.ai.client import ModelRequest, ModelResponse, ToolCall, ToolResult
from netira.ai.errors import ModelError
from netira.ai.executor import LLMRequestExecutor
from netira.analysis.classification import BatchResult, classify
from netira.analysis.profile import ChannelProfile, profile
from netira.analysis.terms import TermIndex
from netira.domain import MessageSnapshot, PollSnapshot, PollText, PostSnapshot
from netira.taxonomy import Category, Taxonomy, load_taxonomy

NOW = datetime(2026, 1, 1, tzinfo=UTC)
GET = ToolCall("call", "get_posts", "{}")
FOA = load_taxonomy()
ELECTION = Taxonomy(
    name="Election news",
    version="1",
    categories=(
        Category(
            id="closure",
            name="Station closure",
            description="A polling station is closing.",
        ),
    ),
)


class Script:
    model = "test"

    def __init__(self, *turns: str | ToolCall):
        self.turns = iter(turns)
        self.requests: list[ModelRequest] = []

    async def generate(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        return ModelResponse(next(self.turns))


@pytest.fixture
def agent() -> Agent:
    store = Mock()
    store.get_run.return_value.llm_requests_used = 0
    store.get_run.return_value.llm_request_limit = 40
    store.reserve_llm_request.return_value = 1
    return Agent(LLMRequestExecutor(store, timeout_seconds=5), tool_round_limit=6)


def post(i: int, text: str, *, forwarded: bool = False) -> PostSnapshot:
    return PostSnapshot((MessageSnapshot(i, NOW, text, is_forwarded=forwarded),))


def finding(
    source: str,
    quote: str,
    stance: str | None = "endorsement",
    category: str = "conspiracy_theories",
    language: str = "en",
) -> dict[str, object]:
    return {
        "category_id": category,
        "stance": stance,
        "rationale": "The passage presents the claim.",
        "evidence": [
            {
                "source_id": source,
                "quote": quote,
                "language": language,
                "translation": None,
            }
        ],
    }


def batch(*rows: tuple[int, list[dict[str, object]]]) -> str:
    return json.dumps(
        {"posts": [{"post_id": i, "findings": items} for i, items in rows]}
    )


def assessment(**changes: object) -> str:
    return json.dumps(
        {
            "classification_status": "insufficient_evidence",
            "primary_category": None,
            "supporting_post_ids": [],
            "terms": [],
            "shortfall_reason": "No recurring expressions.",
            "summary": {
                "first": "The sample mentions the topic.",
                "second": "Support is limited.",
            },
            **changes,
        }
    )


def term(value: str) -> dict[str, str | None]:
    return {"term": value, "language": "en", "translation": None}


def test_delivery_required_even_for_no_findings(agent: Agent) -> None:
    guess = batch((1, []))
    client = Script(guess, guess)
    with pytest.raises(ModelError, match="INVALID_EVIDENCE"):
        asyncio.run(classify(agent, client, uuid4(), FOA, (post(1, "Local news"),)))


@pytest.mark.parametrize(
    "invalid",
    [
        batch((1, [])),
        batch((1, []), (1, [])),
        batch((1, []), (9, [])),
        batch((1, [finding("2:message_text", "other")]), (2, [])),
        batch((1, [finding("1:message_text", "case")]), (2, [])),
        batch((1, [finding("1:message_text", "Case", None)]), (2, [])),
        batch(
            (1, [finding("1:message_text", "Case", category="unrelated_neutral")]),
            (2, []),
        ),
        batch((1, [finding("1:message_text", "Case", category="unknown")]), (2, [])),
        batch((1, []), (2, [finding("2:message_text", "other")])),
    ],
)
def test_reject_entire_invalid_batch(agent: Agent, invalid: str) -> None:
    posts = (post(1, "Case"), post(2, "other", forwarded=True))
    with pytest.raises(ModelError, match="INVALID_EVIDENCE"):
        asyncio.run(classify(agent, Script(GET, invalid, invalid), uuid4(), FOA, posts))


def test_album_and_repeated_poll_options_keep_source_identity(agent: Agent) -> None:
    poll = PollSnapshot(PollText("Which?"), (PollText("Option"), PollText("Option")))
    album = PostSnapshot(
        (
            MessageSnapshot(7, NOW, "left", views=777),
            MessageSnapshot(9, NOW, "right", poll=poll),
        ),
        grouped_id=11,
    )
    bad = batch((7, [finding("9:poll_answer:1", "Option")]))
    valid = batch((7, [finding("9:poll_answer:1", "Option", "unclear")]))
    script = Script(GET, bad, valid)
    saved = asyncio.run(classify(agent, script, uuid4(), FOA, (album,)))
    assert saved.posts[0].findings[0].stance == "unclear"
    message = script.requests[1].input
    assert isinstance(message, ToolResult)
    assert "777" not in message.output
    fields = json.loads(message.output)["posts"][0]["sources"]
    assert [s["source_id"] for s in fields] == [
        "7:message_text",
        "9:message_text",
        "9:poll_question",
        "9:poll_answer:0",
        "9:poll_answer:1",
    ]
    terms = TermIndex((album,))
    assert terms.match("left right").count == 0
    assert terms.match("Which? Option").count == 0
    assert terms.match("Option").post_ids == (7,)


def test_translations_cannot_replace_mixed_original_quotes(agent: Agent) -> None:
    text = "שלום Café"
    translated = finding("1:message_text", "Hello Cafe", "reporting")
    original = finding("1:message_text", text, "reporting", language="mul")
    client = Script(GET, batch((1, [translated])), batch((1, [original])))
    saved = asyncio.run(classify(agent, client, uuid4(), FOA, (post(1, text),)))
    citation = saved.posts[0].findings[0].evidence[0]
    assert (citation.quote, citation.language) == (text, "mul")


@pytest.mark.parametrize(
    ("text", "query", "expected", "method"),
    [
        ("wholehearted", "heart", 0, "whole_term"),
        ("tea\n  TIME", "Tea time", 1, "whole_term"),
        ("the tea-time", "tea time", 0, "whole_term"),
        ("straße", "STRASSE", 1, "whole_term"),
        ("مرحبا عالم", "عالم", 1, "whole_term"),
        ("cafe\u0301", "Café", 1, "whole_term"),
        ("اَلْعَرَبِيَّةُ", "ا", 0, "whole_term"),
        ("我是北京人", "北京", 1, "literal"),
        ("ภาษาไทย", "ไทย", 1, "literal"),
        ("中文foobar", "中文foo", 0, "literal"),
    ],
)
def test_term_boundaries(text: str, query: str, expected: int, method: str) -> None:
    actual = TermIndex((post(1, text),)).match(query)
    assert (actual.count, actual.method) == (expected, method)


def test_term_index_uses_distinct_text_bearing_posts() -> None:
    item = post(8, "Text")
    for posts in ((), (item, item), (post(2, " "),)):
        with pytest.raises(ValueError, match="text-bearing"):
            TermIndex(posts)
    with pytest.raises(ValueError, match="Empty term"):
        TermIndex((item,)).match(" ")


def test_multi_stance_distinct_counts_and_review_flags(agent: Agent) -> None:
    posts = (post(1, "Plot. Threat. More plot."), post(2, "Plot."), post(3, ""))
    first = batch(
        (
            1,
            [
                finding("1:message_text", "Plot."),
                finding("1:message_text", "More plot."),
                finding("1:message_text", "Threat.", "rejection", "violent_incitement"),
            ],
        )
    )
    second = batch((2, [finding("2:message_text", "Plot.", "reporting")]))
    results = (
        BatchResult.model_validate_json(first),
        BatchResult.model_validate_json(second),
    )
    bad = assessment(
        classification_status="classified",
        primary_category="conspiracy_theories",
        supporting_post_ids=[1, 2],
    )
    client = Script(bad, assessment(terms=[term("plot")], supporting_post_ids=[1]))
    saved = asyncio.run(profile(agent, client, uuid4(), FOA, posts, results))
    assert saved.posts_analyzed == 2 and saved.posts_without_text == 1
    assert saved.primary_category == "insufficient_evidence"
    assert saved.needs_review
    assert saved.terms[0].post_ids == (1, 2) and saved.terms[0].share == 1
    assert saved.serious_findings[0].findings[0].stance == "rejection"
    assert saved.serious_findings[0].findings[0].evidence[0].quote == "Threat."
    stats = saved.narratives["conspiracy_theories"]
    assert stats.count == 2 and stats.share == 1
    assert stats.qualifying_post_ids == (1,)
    assert stats.stance_counts == {"endorsement": 1, "reporting": 1}
    assert saved.narratives["violent_incitement"].share == 0.5
    assert ChannelProfile.model_validate_json(saved.model_dump_json()) == saved


@pytest.mark.parametrize(
    "bad",
    [
        assessment(terms=[term("post"), term("POST")]),
        assessment(terms=[term("translated term")]),
        assessment(terms=[term("post")] * 6),
        assessment(shortfall_reason=None),
        assessment(primary_category="unknown"),
        assessment(supporting_post_ids=[99]),
        assessment(summary={"first": "One.", "second": " "}),
    ],
)
def test_reject_invalid_profiles_without_term_tool(agent: Agent, bad: str) -> None:
    posts = (post(1, "Post."), post(2, "Post."))
    result = BatchResult.model_validate_json(batch((1, []), (2, [])))
    with pytest.raises(ModelError):
        asyncio.run(profile(agent, Script(bad, bad), uuid4(), FOA, posts, (result,)))


def test_partial_sample_cannot_produce_profile(agent: Agent) -> None:
    with pytest.raises(ValueError, match="Incomplete"):
        asyncio.run(profile(agent, Script(), uuid4(), FOA, (post(1, "Text"),), ()))


def test_custom_topic_profile_counts_coverage_across_positions(agent: Agent) -> None:
    claim = "Polling station closing"
    posts = (post(1, claim), post(2, f"False: {claim}"), post(3, claim, forwarded=True))
    answer = batch(
        *[
            (i, [finding(f"{i}:message_text", claim, None, "closure")])
            for i in (1, 2, 3)
        ]
    )
    client = Script(GET, answer)
    result = asyncio.run(classify(agent, client, uuid4(), ELECTION, posts))
    terms = [term(word) for word in claim.split()]
    check = ToolCall("check", "check_terms", '{"terms":["polling"]}')
    final = assessment(
        classification_status="classified",
        primary_category="closure",
        supporting_post_ids=[1, 2, 3],
        terms=terms,
        shortfall_reason=None,
    )
    profiler = Script(check, final)
    saved = asyncio.run(profile(agent, profiler, uuid4(), ELECTION, posts, (result,)))
    assert saved.primary_category == "closure"
    assert saved.narratives["closure"].stance_counts == {}
    assert saved.terms[0].post_ids == (1, 2, 3)
    report = profiler.requests[1].input
    assert isinstance(report, ToolResult)
    assert json.loads(report.output)["matches"][0]["count"] == 3
    for request in client.requests + profiler.requests:
        assert "antisemitism" not in request.instructions.lower()
        assert "conspiracy_theories" not in str(request.input)


def test_rebuttal_and_political_reporting_do_not_qualify(agent: Agent) -> None:
    rebuttal = "Our history lesson refutes Holocaust denial."
    posts = (
        post(1, rebuttal),
        post(2, "A court heard a case about Holocaust denial."),
        post(3, "We condemn the Israeli government's military action in Gaza."),
        post(4, "Holocaust denial in the news", forwarded=True),
    )
    category = "holocaust_denial_distortion"
    answer = batch(
        (1, [finding("1:message_text", rebuttal, "rejection", category)]),
        (2, [finding("2:message_text", "Holocaust denial", "reporting", category)]),
        (3, []),
        (4, [finding("4:message_text", "Holocaust denial", "unclear", category)]),
    )
    result = asyncio.run(classify(agent, Script(GET, answer), uuid4(), FOA, posts))
    neutral = assessment(
        classification_status="unrelated",
        supporting_post_ids=[1, 2],
        terms=[term("Holocaust denial")],
        shortfall_reason="Only one relevant expression recurs.",
        summary={
            "first": "These posts discuss Holocaust denial.",
            "second": "One rejects it and none show clear endorsement.",
        },
    )
    saved = asyncio.run(profile(agent, Script(neutral), uuid4(), FOA, posts, (result,)))
    assert saved.primary_category == "unrelated_neutral"
    assert saved.narratives[category].qualifying_post_ids == ()
    assert saved.narratives[category].count == 3
    assert saved.terms[0].count == 3
    assert not saved.needs_review


def test_two_endorsements_qualify_but_citations_must_support_choice(
    agent: Agent,
) -> None:
    claim = "The collective guilt claim"
    posts = (post(1, claim), post(2, claim), post(3, f"We reject: {claim}"))
    answer = batch(
        *[
            (i, [finding(f"{i}:message_text", claim, stance, "classic_tropes")])
            for i, stance in enumerate(("endorsement", "endorsement", "rejection"), 1)
        ]
    )
    result = asyncio.run(classify(agent, Script(GET, answer), uuid4(), FOA, posts))

    def choice(ids: list[int]) -> str:
        return assessment(
            classification_status="classified",
            primary_category="classic_tropes",
            supporting_post_ids=ids,
        )

    client = Script(choice([1, 3]), choice([1, 2]))
    saved = asyncio.run(profile(agent, client, uuid4(), FOA, posts, (result,)))
    assert saved.supporting_post_ids == (1, 2)
    assert saved.primary_category == "classic_tropes"
    assert saved.narratives["classic_tropes"].qualifying_post_ids == (1, 2)


def test_no_text_has_no_prose_or_model_calls(agent: Agent) -> None:
    saved = asyncio.run(
        profile(agent, Script(), uuid4(), ELECTION, (post(1, " "),), ())
    )
    assert saved.primary_category is None
    assert saved.classification_status == "insufficient_evidence"
    assert saved.summary is None and saved.terms == ()
    assert saved.posts_without_text == 1 and saved.posts_analyzed == 0


@pytest.mark.parametrize("taxonomy", [FOA, ELECTION])
def test_one_qualifying_post_precludes_neutral_assessment(
    agent: Agent, taxonomy: Taxonomy
) -> None:
    claim = "Sample claim"
    item = finding(
        "1:message_text",
        claim,
        "endorsement" if taxonomy.analysis_mode == "endorsement" else None,
        taxonomy.categories[0].id,
    )
    posts = (post(1, claim),)
    result = asyncio.run(
        classify(agent, Script(GET, batch((1, [item]))), uuid4(), taxonomy, posts)
    )
    client = Script(
        assessment(classification_status="unrelated"),
        assessment(supporting_post_ids=[1]),
    )
    saved = asyncio.run(profile(agent, client, uuid4(), taxonomy, posts, (result,)))
    assert saved.classification_status == "insufficient_evidence"
    assert saved.needs_review
    assert len(client.requests) == 2
