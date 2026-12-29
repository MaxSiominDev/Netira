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
from netira.analysis.terms import TermIndex, informative_term
from netira.domain import (
    MessageEntity,
    MessageSnapshot,
    PollSnapshot,
    PollText,
    PostSnapshot,
)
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
            "topic_post_ids": [1],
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
def test_reject_repeated_invalid_answer(agent: Agent, invalid: str) -> None:
    posts = (post(1, "Case"), post(2, "other", forwarded=True))
    with pytest.raises(ModelError, match="INVALID_EVIDENCE"):
        asyncio.run(classify(agent, Script(GET, invalid, invalid), uuid4(), FOA, posts))


def test_only_failed_posts_are_requested_again(agent: Agent) -> None:
    posts = (post(3, "Delta"), post(9, "Local"), post(1, "Map"))
    retained = finding("9:message_text", "Local")
    first = batch(
        (1, []),
        (9, [retained]),
        (3, [finding("3:message_text", "fabricated text")]),
    )
    correction = batch((3, [finding("3:message_text", "Delta")]))
    script = Script(GET, first, ToolCall("retry", "get_posts", "{}"), correction)
    saved: list[BatchResult] = []
    result = asyncio.run(
        classify(agent, script, uuid4(), FOA, posts, on_progress=saved.append)
    )

    assert saved == [BatchResult.model_validate_json(batch((9, [retained]), (1, [])))]
    assert [p.post_id for p in result.posts] == [3, 9, 1]
    assert result.posts[1:] == saved[0].posts
    feedback = script.requests[2].input
    assert isinstance(feedback, str)
    assert '"3"' in feedback and "verbatim" in feedback
    assert '"9"' not in feedback and "fabricated text" not in feedback
    tool_result = script.requests[3].input
    assert isinstance(tool_result, ToolResult)
    assert [p["post_id"] for p in json.loads(tool_result.output)["posts"]] == [3]


def test_two_partial_answers_save_only_new_posts(agent: Agent) -> None:
    posts = tuple(post(i, "News") for i in [3, 2, 1])
    first = batch((1, []), (2, []), (2, []))
    second = batch((2, []), (3, [finding("3:message_text", "invented")]))
    script = Script(GET, first, second)
    saved: list[BatchResult] = []
    with pytest.raises(ModelError, match="INVALID_EVIDENCE"):
        asyncio.run(
            classify(agent, script, uuid4(), FOA, posts, on_progress=saved.append)
        )
    assert [[p.post_id for p in result.posts] for result in saved] == [[1], [2]]
    feedback = script.requests[2].input
    assert isinstance(feedback, str)
    assert '"2": "duplicate post"' in feedback
    assert '"3": "missing post"' in feedback
    assert len(script.requests) == 3


def test_repair_can_repeat_a_saved_finding_once(agent: Agent) -> None:
    posts = (post(1, "News"), post(2, "Local"))
    retained = finding("1:message_text", "News")
    first = batch((1, [retained]))
    full = batch((1, [retained]), (2, []))
    saved: list[BatchResult] = []
    result = asyncio.run(
        classify(
            agent,
            Script(GET, first, full),
            uuid4(),
            FOA,
            posts,
            on_progress=saved.append,
        )
    )
    assert saved == [BatchResult.model_validate_json(first)]
    assert result == BatchResult.model_validate_json(full)


def test_repair_cannot_duplicate_a_saved_post(agent: Agent) -> None:
    posts = (post(1, "News"), post(2, "Local"))
    script = Script(GET, batch((1, [])), batch((1, []), (1, []), (2, [])))
    with pytest.raises(ModelError, match="INVALID_EVIDENCE"):
        asyncio.run(classify(agent, script, uuid4(), FOA, posts))


def test_repair_cannot_replace_a_saved_finding(agent: Agent) -> None:
    posts = (post(1, "News"), post(2, "Local"))
    first = batch((1, [finding("1:message_text", "News")]))
    script = Script(GET, first, batch((1, []), (2, [])))
    saved: list[BatchResult] = []
    with pytest.raises(ModelError, match="INVALID_EVIDENCE"):
        asyncio.run(
            classify(agent, script, uuid4(), FOA, posts, on_progress=saved.append)
        )
    assert saved == [BatchResult.model_validate_json(first)]


@pytest.mark.parametrize(
    ("bad", "reason"),
    [
        (
            {"post_id": 2, "findings": [{"private": "do not echo"}]},
            "invalid post schema",
        ),
        ({"post_id": "private", "findings": []}, "missing post"),
    ],
)
def test_bad_row_does_not_discard_valid_siblings(
    agent: Agent, bad: dict[str, object], reason: str
) -> None:
    first = json.dumps({"posts": [{"post_id": 1, "findings": []}, bad]})
    posts = (post(1, "News"), post(2, "Local"))
    script = Script(GET, first, batch((2, [])))
    saved: list[BatchResult] = []
    result = asyncio.run(
        classify(agent, script, uuid4(), FOA, posts, on_progress=saved.append)
    )
    assert saved == [BatchResult.model_validate_json(batch((1, [])))]
    assert result == BatchResult.model_validate_json(batch((1, []), (2, [])))
    feedback = script.requests[2].input
    assert isinstance(feedback, str)
    assert f'"2": "{reason}"' in feedback and "private" not in feedback


def test_extra_invalid_row_never_completes_the_batch(agent: Agent) -> None:
    invalid = '{"posts": [{"post_id": 1, "findings": []}, null]}'
    script = Script(GET, invalid, invalid)
    saved: list[BatchResult] = []
    with pytest.raises(ModelError, match="INVALID_OUTPUT"):
        asyncio.run(
            classify(
                agent,
                script,
                uuid4(),
                FOA,
                (post(1, "News"),),
                on_progress=saved.append,
            )
        )
    assert not saved


def test_malformed_correction_does_not_lose_valid_posts(agent: Agent) -> None:
    posts = (post(1, "News"), post(2, "Local"))
    script = Script(GET, batch((1, [])), "invalid json")
    saved: list[BatchResult] = []
    with pytest.raises(ModelError, match="INVALID_OUTPUT"):
        asyncio.run(
            classify(agent, script, uuid4(), FOA, posts, on_progress=saved.append)
        )
    assert saved == [BatchResult.model_validate_json(batch((1, [])))]


@pytest.mark.parametrize(
    ("bad", "reason"),
    [
        (finding("1:message_text", "News", category="private"), "narrative category"),
        (finding("1:message_text", "News", None), "stance is required"),
        (finding("2:message_text", "News"), "source_id"),
        (finding("1:message_text", "News"), "non-forwarded"),
        (finding("1:message_text", "News", "reporting"), "use unclear"),
        (finding("1:message_text", "News", "rejection"), "use unclear"),
        (dict(finding("1:message_text", "News"), evidence=[]), "missing evidence"),
    ],
)
def test_feedback_uses_local_reasons_only(
    agent: Agent, bad: dict[str, object], reason: str
) -> None:
    posts = (post(1, "News", forwarded=True),)
    script = Script(GET, batch((1, [bad])), batch((1, [])))
    saved: list[BatchResult] = []
    asyncio.run(classify(agent, script, uuid4(), FOA, posts, on_progress=saved.append))
    feedback = script.requests[2].input
    assert isinstance(feedback, str)
    assert reason in feedback and "private" not in feedback
    assert not saved


@pytest.mark.parametrize(
    ("text", "quote"),
    [
        ("https://example.org/station-closed", "https://example.org/station-closed"),
        ("Read https://example.org/news?ref=closed", "closed"),
        ("⚠️ https://example.org/closed", "⚠️ https://example.org/closed"),
        ("example.org/station-closed", "station-closed"),
        ("example.org:8080/station-closed", "station-closed"),
        ("例子.测试/station-closed", "station-closed"),
        ("xn--e1afmkfd.xn--p1ai/station-closed", "station-closed"),
        ("https://example.org/closed Station closed", "closed"),
        ("@station_closed", "station_closed"),
        ("@station_closed https://t.me/news", "@station_closed https://t.me/news"),
    ],
)
def test_identifiers_alone_cannot_support_a_finding(
    agent: Agent, text: str, quote: str
) -> None:
    item = finding("1:message_text", quote, None, "closure")
    client = Script(GET, batch((1, [item])), batch((1, [])))
    result = asyncio.run(classify(agent, client, uuid4(), ELECTION, (post(1, text),)))
    assert not result.posts[0].findings
    assert "outside URLs and handles" in str(client.requests[2].input)


@pytest.mark.parametrize(
    ("text", "quote"),
    [
        ("Station closed. https://example.org", "Station closed. https://example.org"),
        ("https://example.org/closed Station closed", "Station closed"),
        ("@news駅は閉鎖された", "駅は閉鎖された"),
        ("https://example.org。駅は閉鎖された。", "駅は閉鎖された"),
        ("@station reports a closure", "reports a closure"),
    ],
)
def test_captions_can_support_a_finding_alongside_links(
    agent: Agent, text: str, quote: str
) -> None:
    item = finding("1:message_text", quote, None, "closure")
    client = Script(GET, batch((1, [item])))
    result = asyncio.run(classify(agent, client, uuid4(), ELECTION, (post(1, text),)))
    assert result.posts[0].findings[0].evidence[0].quote == quote


def test_url_entity_ends_before_caption_without_whitespace(agent: Agent) -> None:
    text = "🚉https://example.org/route駅は閉鎖された"
    message = MessageSnapshot(
        1,
        NOW,
        text,
        entities=(MessageEntity("url", 2, len("https://example.org/route")),),
    )
    item = finding("1:message_text", "駅は閉鎖された", None, "closure")
    client = Script(GET, batch((1, [item])))
    result = asyncio.run(
        classify(agent, client, uuid4(), ELECTION, (PostSnapshot((message,)),))
    )
    assert result.posts[0].findings
    assert "entities" not in str(client.requests[1].input)


@pytest.mark.parametrize(
    ("text", "caption", "identifier", "entities"),
    [
        ("Staff Sgt.Tamir Nimrodi", "Sgt.Tamir", None, ()),
        ("היום.הסיפור הפיננסי שלו", "היום.הסיפור", None, ()),
        ("Contact:closed+tips@example.org", "Contact", "closed", ()),
        ("Contact news.closed@example.org", "Contact", "org", ()),
        ("Contact news'closed@example.org", "Contact", "news", ()),
        ("https://t.me/agenda،أخبار عاجلة", "أخبار", "agenda", ()),
        ("https://t.me/agenda）最新消息", "最新消息", "agenda", ()),
        ("https://t.me/agenda：最新消息", "最新消息", "agenda", ()),
        ("https://t.me/agenda；最新消息", "最新消息", "agenda", ()),
        ("https://t.me/agenda؟أخبار عاجلة", "أخبار", "agenda", ()),
        ("Contact example.org", "Contact", "example", ()),
        (
            "🚉Contact news'closed@example.org",
            "Contact",
            "news",
            (MessageEntity("email", 10, len("news'closed@example.org")),),
        ),
        ("Contact Sgt.Tamir", "Contact", "Tamir", (MessageEntity("url", 8, 9),)),
    ],
)
def test_terms_and_citations_separate_prose_from_addresses(
    agent: Agent,
    text: str,
    caption: str,
    identifier: str | None,
    entities: tuple[MessageEntity, ...],
) -> None:
    posts = (PostSnapshot((MessageSnapshot(1, NOW, text, entities=entities),)),)
    index = TermIndex(posts)
    assert index.match(caption).count == 1
    valid = batch((1, [finding("1:message_text", caption, None, "closure")]))
    if identifier:
        assert index.match(identifier).count == 0
        bad = batch((1, [finding("1:message_text", identifier, None, "closure")]))
        client = Script(GET, bad, valid)
    else:
        client = Script(GET, valid)
    result = asyncio.run(classify(agent, client, uuid4(), ELECTION, posts))
    assert result.posts[0].findings[0].evidence[0].quote == caption


@pytest.mark.parametrize(
    "caption",
    [
        '"Claim"\n\n@source\n@other',
        '"Claim".',
        "“Claim” https://example.org/article",
        "“Claim” - @source",
        "“Claim”\u00a0@source",
        "“Claim”\u202f.",
        "„Claim“",
        "‘Claim’",
        "\u00abClaim\u00bb",
        "「Claim」。",
        "『Claim』",
    ],
)
def test_standalone_quote_needs_separate_support_for_endorsement(
    agent: Agent, caption: str
) -> None:
    item = finding("1:message_text", "Claim")
    client = Script(GET, batch((1, [item])), batch((1, [dict(item, stance="unclear")])))
    result = asyncio.run(classify(agent, client, uuid4(), FOA, (post(1, caption),)))
    feedback = client.requests[2].input
    assert isinstance(feedback, str) and "standalone quote" in feedback
    assert result.posts[0].findings[0].stance == "unclear"


@pytest.mark.parametrize(
    "caption",
    ['I agree with "Claim"', '"Claim" is right', '"Claim" is "correct"', "“Claim” 👍"],
)
def test_commentary_can_support_a_quoted_claim(agent: Agent, caption: str) -> None:
    client = Script(GET, batch((1, [finding("1:message_text", caption)])))
    result = asyncio.run(classify(agent, client, uuid4(), FOA, (post(1, caption),)))
    assert result.posts[0].findings[0].stance == "endorsement"


@pytest.mark.parametrize("stance", ["endorsement", "reporting", "rejection"])
@pytest.mark.parametrize("prefix", ["", "📢 We reject this.\n"])
def test_telegram_blockquote_requires_citing_the_commentary(
    agent: Agent, stance: str, prefix: str
) -> None:
    claim = "Claim 📌 @source"
    text = prefix + claim
    offset = len(prefix.encode("utf-16-le")) // 2
    entities = (
        MessageEntity("blockquote", offset, len(claim.encode("utf-16-le")) // 2),
        MessageEntity("mention", offset + 9, 7),
    )
    sample = PostSnapshot((MessageSnapshot(1, NOW, text, entities=entities),))
    first = finding("1:message_text", claim, stance)
    repaired = finding("1:message_text", text, "rejection" if prefix else "unclear")
    client = Script(GET, batch((1, [first])), batch((1, [repaired])))
    result = asyncio.run(classify(agent, client, uuid4(), FOA, (sample,)))
    assert len(client.requests) == 3
    assert result.posts[0].findings[0].stance == repaired["stance"]
    tool = client.requests[1].input
    assert isinstance(tool, ToolResult)
    source = json.loads(tool.output)["posts"][0]["sources"][0]
    assert source["blockquote_ranges"] == [[len(prefix), len(text)]]


@pytest.mark.parametrize(
    ("caption", "quote"),
    [
        (
            "We reject the claim “The station will close tomorrow.”",
            "The station will close tomorrow.",
        ),
        ('הכתב אמר "צה"ל דוחה את ההודעה"', 'צה"ל דוחה את ההודעה'),
        ("They deny ‘It’s a false allegation.’", "It’s a false allegation."),
    ],
)
def test_uncited_commentary_does_not_establish_the_publishers_stance(
    agent: Agent, caption: str, quote: str
) -> None:
    item = finding("1:message_text", quote)
    repair = finding("1:message_text", caption, "rejection")
    client = Script(GET, batch((1, [item])), batch((1, [repair])))
    result = asyncio.run(classify(agent, client, uuid4(), FOA, (post(1, caption),)))
    assert result.posts[0].findings[0].stance == "rejection"


def test_hebrew_abbreviations_do_not_quote_the_words_between_them(agent: Agent) -> None:
    caption = 'צה"ל מכחיש את הדיווח על פגיעה בת"א'
    item = finding(
        "1:message_text", "מכחיש את הדיווח על פגיעה", "rejection", language="he"
    )
    client = Script(GET, batch((1, [item])))
    result = asyncio.run(classify(agent, client, uuid4(), FOA, (post(1, caption),)))
    assert result.posts[0].findings[0].stance == "rejection"


def test_album_can_support_a_quote_with_a_separate_caption(agent: Agent) -> None:
    album = PostSnapshot(
        (MessageSnapshot(1, NOW, '"Claim"'), MessageSnapshot(2, NOW, "I agree")),
        grouped_id=11,
    )
    item = finding("1:message_text", "Claim")
    item["evidence"] = [
        {"source_id": key, "quote": value, "language": "en", "translation": None}
        for key, value in (("1:message_text", "Claim"), ("2:message_text", "I agree"))
    ]
    client = Script(GET, batch((1, [item])))
    result = asyncio.run(classify(agent, client, uuid4(), FOA, (album,)))
    assert result.posts[0].findings[0].stance == "endorsement"


def test_nonforwarded_handle_cannot_establish_endorsement(agent: Agent) -> None:
    album = PostSnapshot(
        (
            MessageSnapshot(1, NOW, "Claim", is_forwarded=True),
            MessageSnapshot(2, NOW, "@news"),
        ),
        grouped_id=11,
    )
    item = finding("1:message_text", "Claim")
    item["evidence"] = [
        {"source_id": key, "quote": value, "language": "en", "translation": None}
        for key, value in (("1:message_text", "Claim"), ("2:message_text", "@news"))
    ]
    client = Script(GET, batch((1, [item])), batch((1, [dict(item, stance="unclear")])))
    result = asyncio.run(classify(agent, client, uuid4(), FOA, (album,)))
    assert result.posts[0].findings[0].stance == "unclear"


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


@pytest.mark.parametrize(
    "identifier",
    ["https://example.org/closed", "example.org?ref=closed", "@closed"],
)
def test_terms_do_not_match_inside_or_across_identifiers(identifier: str) -> None:
    posts = (
        post(1, f"North {identifier}\n gate"),
        post(2, f"{identifier} Closed."),
        post(3, identifier),
    )
    index = TermIndex(posts)
    assert index.match("North gate").count == 0
    assert index.match("closed").post_ids == (2,)
    assert index.match("closed").share == 1 / 3
    legacy = TermIndex(posts, rules_version=2)
    assert legacy.match("closed").post_ids == (1, 2, 3)


def test_terms_use_visible_poll_and_album_text_with_original_sources() -> None:
    poll = PollSnapshot(
        PollText("🚉route", (MessageEntity("url", 2, 5),)),
        (
            PollText("https://example.org/closed"),
            PollText(
                "Closed", (MessageEntity("text_url", 0, 6, "https://example.org"),)
            ),
        ),
    )
    album = PostSnapshot(
        (
            MessageSnapshot(7, NOW, "@closed", poll=poll),
            MessageSnapshot(8, NOW, "https://example.org/route North gate"),
        ),
        grouped_id=11,
    )
    index = TermIndex((album,))
    assert index.match("route").count == 0
    assert index.matching_sources("closed")[7].source_id == "7:poll_answer:1"
    assert index.matching_sources("North gate")[7].text == album.messages[1].text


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
        assessment(primary_category="unrelated_neutral"),
        assessment(
            classification_status="unrelated", primary_category="classic_tropes"
        ),
        assessment(supporting_post_ids=[99]),
        assessment(summary={"first": "One.", "second": " "}),
    ],
)
def test_reject_invalid_profiles_without_term_tool(agent: Agent, bad: str) -> None:
    posts = (post(1, "Post."), post(2, "Post."))
    result = BatchResult.model_validate_json(batch((1, []), (2, [])))
    with pytest.raises(ModelError):
        asyncio.run(profile(agent, Script(bad, bad), uuid4(), FOA, posts, (result,)))


def test_recurring_vocabulary_without_narrative_findings(agent: Agent) -> None:
    poll = PollSnapshot(PollText("Library hours"), (PollText("Saturday"),))
    posts = (
        post(1, "Library hours and Saturday book club"),
        post(2, " "),
        PostSnapshot((MessageSnapshot(3, NOW, "Book club", poll=poll),)),
    )
    result = BatchResult.model_validate_json(batch((1, []), (3, [])))
    words = ["Library hours", "Saturday", "book club"]
    client = Script(
        ToolCall("check", "check_terms", json.dumps({"terms": words})),
        assessment(
            classification_status="unrelated",
            terms=[term(word) for word in words],
            shortfall_reason=None,
        ),
    )
    saved = asyncio.run(profile(agent, client, uuid4(), FOA, posts, (result,)))

    prompt = client.requests[0].input
    assert isinstance(prompt, str)
    data = json.loads(prompt)
    assert data["findings"] == []
    assert data["topic_excerpts"] == [
        {
            "post_id": 1,
            "source_id": "1:message_text",
            "text": "Library hours and Saturday book club",
        },
        {"post_id": 3, "source_id": "3:poll_question", "text": "Library hours"},
    ]
    assert "Saturday" in data["term_candidates"]
    assert saved.primary_category == "unrelated_neutral"
    assert saved.topic_post_ids == (1,)
    assert not saved.supporting_post_ids
    assert [t.term for t in saved.terms] == words
    assert all(t.post_ids == (1, 3) for t in saved.terms)


def test_vocabulary_excerpts_are_bounded_but_term_counts_use_all_posts(
    agent: Agent,
) -> None:
    posts = tuple(post(i, f"{i:03d} " + "x" * 200 + " local") for i in range(1, 100))
    result = BatchResult.model_validate_json(batch(*[(i, []) for i in range(1, 100)]))
    client = Script(
        assessment(
            terms=[term("local")],
            shortfall_reason="Only one recurring word.",
        )
    )
    saved = asyncio.run(profile(agent, client, uuid4(), FOA, posts, (result,)))

    prompt = client.requests[0].input
    assert isinstance(prompt, str)
    excerpts = [e["text"] for e in json.loads(prompt)["topic_excerpts"]]
    assert [int(text[:3]) for text in excerpts] == list(range(1, 100, 2))
    assert all(len(text) == 200 and "local" not in text for text in excerpts)
    assert saved.terms[0].count == 99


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
        assessment(classification_status="unrelated", supporting_post_ids=[1]),
        assessment(supporting_post_ids=[1]),
    )
    saved = asyncio.run(profile(agent, client, uuid4(), taxonomy, posts, (result,)))
    assert saved.classification_status == "insufficient_evidence"
    assert saved.needs_review
    assert len(client.requests) == 2


@pytest.mark.parametrize(
    ("taxonomy", "fallback"), [(FOA, "unrelated_neutral"), (ELECTION, None)]
)
def test_complete_sample_without_findings_is_neutral(
    agent: Agent, taxonomy: Taxonomy, fallback: str | None
) -> None:
    posts = (post(1, "Local news"), post(2, " "), post(3, "Local elections"))
    result = BatchResult.model_validate_json(batch((1, []), (3, [])))
    client = Script(
        assessment(terms=[term("local")], shortfall_reason="Only one match.")
    )
    saved = asyncio.run(profile(agent, client, uuid4(), taxonomy, posts, (result,)))

    assert saved.posts_analyzed == 2 and saved.posts_without_text == 1
    assert saved.classification_status == "unrelated"
    assert saved.primary_category == fallback
    assert not saved.needs_review and saved.topic_post_ids == (1,)
    assert not saved.supporting_post_ids
    assert saved.summary is not None
    assert saved.summary.first == "The sample mentions the topic."
    assert "no evidence" in saved.summary.second
    assert "sample" in saved.summary.second
    assert saved.terms[0].post_ids == (1, 3)
    assert saved.shortfall_reason == "Only one match."


@pytest.mark.parametrize(
    ("text", "language", "keep"),
    [
        ("the", "en", False),
        ("the", "eng", False),
        ("всех", "rus", False),
        ("שֶׁל", "heb", False),
        ("فِي", "ara", False),
        ("FOR", "en-US", False),
        ("for the", "en", False),
        ("этом", "ru", False),
        ("всех", "ru-RU", False),
        ("Я", "und", False),
        ("I", "mul", False),
        ("של", "he", False),
        ("في", "ar", False),
        ("Strait of Hormuz", "en", True),
        ("AI", "en", True),
        ("US", "en", True),
        ("על הסף", "he", True),
        ("在", "zh", True),
        ("die", "en", True),
        ("or", "fr", True),
    ],
)
def test_informative_term(text: str, language: str, keep: bool) -> None:
    assert informative_term(text, language) is keep


@pytest.mark.parametrize(
    "retained", [[], ["Strait of Hormuz"], ["Strait of Hormuz", "AI", "news"]]
)
def test_filtered_vocabulary_reports_shortfall_only_below_three_terms(
    agent: Agent, retained: list[str]
) -> None:
    text = "News for the Strait of Hormuz and AI"
    posts = (post(1, text), post(2, text))
    result = BatchResult.model_validate_json(batch((1, []), (2, [])))
    words = ["the", "for", *retained] if retained else ["the", "for", "and"]
    client = Script(
        assessment(terms=[term(word) for word in words], shortfall_reason=None)
    )
    saved = asyncio.run(profile(agent, client, uuid4(), FOA, posts, (result,)))

    assert [t.term for t in saved.terms] == retained
    assert all(t.count == 2 for t in saved.terms)
    assert bool(saved.shortfall_reason) == (len(retained) < 3)
    assert TermIndex(posts).match("the").count == 2


@pytest.mark.parametrize(
    ("status", "primary"),
    [
        ("unrelated", "unrelated_neutral"),
        ("insufficient_evidence", "insufficient_evidence"),
    ],
)
def test_explicit_fallback_is_resolved_against_final_status(
    agent: Agent, status: str, primary: str
) -> None:
    result = BatchResult.model_validate_json(batch((1, [])))
    client = Script(assessment(classification_status=status, primary_category=primary))
    saved = asyncio.run(
        profile(agent, client, uuid4(), FOA, (post(1, "News"),), (result,))
    )
    assert saved.classification_status == "unrelated"
    assert saved.primary_category == "unrelated_neutral"
    assert len(client.requests) == 1


@pytest.mark.parametrize("status", ["unrelated", "insufficient_evidence"])
def test_fallback_requires_evidence_when_findings_exist(
    agent: Agent, status: str
) -> None:
    result = BatchResult.model_validate_json(
        batch((1, [finding("1:message_text", "News", "reporting")]), (2, []))
    )
    client = Script(
        assessment(classification_status=status, supporting_post_ids=[]),
        assessment(classification_status=status, supporting_post_ids=[1]),
    )
    saved = asyncio.run(
        profile(
            agent, client, uuid4(), FOA, (post(1, "News"), post(2, "Other")), (result,)
        )
    )
    assert saved.supporting_post_ids == (1,)
    assert "Cite the findings" in str(client.requests[1].input)


@pytest.mark.parametrize("bad_ids", [[], [2], [3], [1, 1]])
def test_neutral_topic_uses_only_visible_excerpts(
    agent: Agent, bad_ids: list[int]
) -> None:
    posts = (post(1, "Weather forecast"), post(2, "@forecast"), post(3, "t.me/weather"))
    result = BatchResult.model_validate_json(batch((1, []), (2, []), (3, [])))
    client = Script(
        assessment(topic_post_ids=bad_ids),
        assessment(
            topic_post_ids=[1],
            summary={
                "first": "One post gives the weather forecast.",
                "second": "Incorrect verdict.",
            },
        ),
    )
    saved = asyncio.run(profile(agent, client, uuid4(), FOA, posts, (result,)))
    assert (
        saved.summary and saved.summary.first == "One post gives the weather forecast."
    )
    assert saved.topic_post_ids == (1,)
    assert not saved.supporting_post_ids
    assert "no evidence" in saved.summary.second
    assert "topic_excerpts" in str(client.requests[1].input)


@pytest.mark.parametrize("text", ["https://t.me/Weather", "@Weather", "💬"])
def test_missing_topic_cannot_justify_a_neutral_rating(agent: Agent, text: str) -> None:
    posts = (post(1, text),)
    result = BatchResult.model_validate_json(batch((1, [])))
    client = Script(assessment(classification_status="unrelated", topic_post_ids=[]))
    saved = asyncio.run(profile(agent, client, uuid4(), FOA, posts, (result,)))
    assert saved.summary and "does not establish a topic" in saved.summary.first
    assert not saved.supporting_post_ids
    assert (
        saved.classification_status == saved.primary_category == "insufficient_evidence"
    )
    assert saved.needs_review


@pytest.mark.parametrize("field", ["first", "second"])
@pytest.mark.parametrize(
    "extra",
    [
        "One sentence. Another sentence.",
        "The channel covers the U.S. Markets continue to fall.",
    ],
)
def test_summary_gets_one_correction_for_an_extra_sentence(
    agent: Agent, field: str, extra: str
) -> None:
    result = BatchResult.model_validate_json(
        batch((1, [finding("1:message_text", "News", "reporting")]))
    )
    summary = {
        "first": "The post reports a claim.",
        "second": "The author takes no position.",
    }
    summary[field] = extra
    bad = assessment(summary=summary, supporting_post_ids=[1])
    client = Script(bad, assessment(supporting_post_ids=[1]))
    saved = asyncio.run(
        profile(agent, client, uuid4(), FOA, (post(1, "News"),), (result,))
    )
    assert saved.summary and saved.summary.first == "The sample mentions the topic."
    assert "one complete sentence" in str(client.requests[1].input)
    with pytest.raises(ModelError, match="INVALID_EVIDENCE"):
        asyncio.run(
            profile(
                agent,
                Script(bad, bad),
                uuid4(),
                FOA,
                (post(1, "News"),),
                (result,),
            )
        )


@pytest.mark.parametrize(
    "sentence",
    [
        "Post 999 reports a flood.",
        "Post No. 999 covers buses.",
        "Post IDs 1 and 999 cover buses.",
        "Posts 1-999 cover flooding.",
        "In post №999, the channel mentions floods.",
    ],
)
def test_summary_cannot_name_an_uncited_post(agent: Agent, sentence: str) -> None:
    result = BatchResult.model_validate_json(batch((1, [])))
    client = Script(
        assessment(summary={"first": sentence, "second": "Review."}),
        assessment(summary={"first": "Post 1 reports a flood.", "second": "Review."}),
    )
    saved = asyncio.run(
        profile(agent, client, uuid4(), FOA, (post(1, "Flood warning"),), (result,))
    )
    assert saved.summary and saved.summary.first == "Post 1 reports a flood."
    assert "topic_post_ids" in str(client.requests[1].input)


@pytest.mark.parametrize(
    ("bad", "field"),
    [
        ({"topic_post_ids": []}, "topic_excerpts"),
        ({"topic_post_ids": [99]}, "topic_post_ids"),
        ({"topic_post_ids": [1, 1]}, "topic_post_ids"),
        ({"supporting_post_ids": [1]}, "supporting_post_ids"),
        ({"supporting_post_ids": []}, "Cite the findings"),
        (
            {"summary": {"first": "Post 50 covers buses.", "second": "A rebuttal."}},
            "topic_post_ids",
        ),
        (
            {"summary": {"first": "Bus notices.", "second": "Post 1 rejects it."}},
            "supporting_post_ids",
        ),
    ],
)
def test_topic_and_assessment_use_separate_sources(
    agent: Agent, bad: dict[str, object], field: str
) -> None:
    posts = tuple(post(i, f"Bus route {i} is closed.") for i in range(1, 50)) + (
        post(50, "The mayor refutes a conspiracy theory."),
    )
    result = BatchResult.model_validate_json(
        batch(
            *((i, []) for i in range(1, 50)),
            (
                50,
                [
                    finding(
                        "50:message_text", "refutes a conspiracy theory", "rejection"
                    )
                ],
            ),
        )
    )
    answer = {
        "classification_status": "unrelated",
        "topic_post_ids": [1, 2],
        "supporting_post_ids": [50],
        "summary": {
            "first": "Posts 1 and 2 announce bus closures.",
            "second": "Post 50 reports a rebuttal.",
        },
    }
    client = Script(assessment(**(answer | bad)), assessment(**answer))
    saved = asyncio.run(profile(agent, client, uuid4(), FOA, posts, (result,)))
    prompt = client.requests[0].input
    assert isinstance(prompt, str)
    assert [p["post_id"] for p in json.loads(prompt)["topic_excerpts"]] == list(
        range(1, 51)
    )
    assert field in str(client.requests[1].input)
    assert saved.topic_post_ids == (1, 2)
    assert saved.supporting_post_ids == (50,)
    assert saved.classification_status == "unrelated"


@pytest.mark.parametrize("stance", ["endorsement", "reporting", "rejection"])
@pytest.mark.parametrize("comment", [None, ".", "@news"])
def test_mixed_album_requires_a_cited_publisher_statement(
    agent: Agent, stance: str, comment: str | None
) -> None:
    album = PostSnapshot(
        (
            MessageSnapshot(1, NOW, "Claim", is_forwarded=True),
            MessageSnapshot(
                2, NOW, "@news" if comment == "@news" else "Next update at noon."
            ),
        ),
        grouped_id=11,
    )
    item = finding("1:message_text", "Claim", stance)
    if comment:
        item["evidence"] = [
            {"source_id": key, "quote": value, "language": "en", "translation": None}
            for key, value in (("1:message_text", "Claim"), ("2:message_text", comment))
        ]
    client = Script(GET, batch((1, [item])), batch((1, [dict(item, stance="unclear")])))
    result = asyncio.run(classify(agent, client, uuid4(), FOA, (album,)))
    assert result.posts[0].findings[0].stance == "unclear"
