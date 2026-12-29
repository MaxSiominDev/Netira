from datetime import UTC, datetime, timedelta

import pytest

from netira.domain import ChannelSnapshot, MessageEntity, MessageSnapshot, PostSnapshot
from netira.domain.candidate import is_handle
from netira.domain.post import PollSnapshot, PollText
from netira.extraction import extract_candidates

OBSERVED = datetime(2026, 12, 4, tzinfo=UTC)
PUBLISHED = OBSERVED - timedelta(days=1)


def channel(*posts: PostSnapshot, description: str | None = None) -> ChannelSnapshot:
    return ChannelSnapshot(
        123, OBSERVED, "Seed", username="Seed", description=description, posts=posts
    )


def test_group_by_handle_keep_source_evidence_and_count_albums_once() -> None:
    album = PostSnapshot(
        (
            MessageSnapshot(13, PUBLISHED, text="Via @News and @news"),
            MessageSnapshot(12, PUBLISHED, text="More at https://t.me/NEWS/123?single"),
        ),
        grouped_id=8,
    )
    post = PostSnapshot((MessageSnapshot(11, PUBLISHED, text="@news"),))
    snapshot = channel(album, post, description="See t.me/s/News.")

    (candidate,) = extract_candidates(snapshot)

    assert candidate.target == "news"
    assert candidate.reference_count == 5
    assert candidate.distinct_post_count == 2
    first, second, link, other, description = candidate.references
    assert first.kind == "mention"
    assert first.origin == "message"
    assert first.value == "@News"
    assert first.excerpt == "Via @News and @news"
    assert first.timestamp == PUBLISHED
    assert first.source_channel_id == snapshot.channel_id
    assert first.post_id == second.post_id == link.post_id == 12
    assert first.message_id == second.message_id == 13
    assert link.value == "https://t.me/NEWS/123?single"
    assert link.kind == "link"
    assert link.message_id == 12
    assert other.post_id == 11
    assert description.origin == "description"
    assert description.timestamp == OBSERVED
    assert description.message_id is description.post_id is None


def test_keep_forward_channel_id_separate_from_historical_handle() -> None:
    posts = (
        PostSnapshot(
            (
                MessageSnapshot(
                    5,
                    PUBLISHED,
                    text="@News",
                    is_forwarded=True,
                    forward_channel_id=456,
                    forward_name="News",
                ),
            )
        ),
        PostSnapshot(
            (MessageSnapshot(4, PUBLISHED, is_forwarded=True, forward_channel_id=456),)
        ),
        PostSnapshot(
            (MessageSnapshot(3, PUBLISHED, is_forwarded=True, forward_name="@unknown"),)
        ),
        PostSnapshot(
            (MessageSnapshot(2, PUBLISHED, is_forwarded=True, forward_channel_id=123),)
        ),
    )
    by_id, by_name = extract_candidates(channel(*posts))
    assert by_id.target == "id:456"
    assert by_id.reference_count == by_id.distinct_post_count == 2
    assert by_id.references[0].kind == "forward"
    assert by_id.references[0].value == 456
    assert by_id.references[1].message_id == 4
    assert by_name.target == "news"


def test_entity_targets_override_labels_and_do_not_duplicate_plain_text() -> None:
    message = MessageSnapshot(
        8,
        PUBLISHED,
        text="📢 @wrong @right t.me/Mixed @extra",
        entities=(
            MessageEntity("bold", 0, 34),
            MessageEntity("text_url", 3, 6, "https://t.me/Actual/12"),
            MessageEntity("mention", 10, 6),
            MessageEntity("url", 17, 10),
        ),
    )
    candidates = extract_candidates(channel(PostSnapshot((message,))))
    assert [item.target for item in candidates] == ["actual", "right", "mixed", "extra"]
    assert all(item.reference_count == 1 for item in candidates)
    assert candidates[0].references[0].value == "https://t.me/Actual/12"
    assert candidates[0].references[0].excerpt == message.text


def test_bad_entity_boundaries_do_not_create_false_evidence() -> None:
    message = MessageSnapshot(
        1,
        PUBLISHED,
        text="📢 read @real",
        entities=tuple(
            MessageEntity("text_url", offset, length, "https://t.me/bogus")
            for offset, length in [(-1, 2), (1, 3), (0, 1), (0, 0), (3, 500)]
        ),
    )
    (candidate,) = extract_candidates(channel(PostSnapshot((message,))))
    assert candidate.target == "real"


def test_ignore_non_channel_entities_even_when_label_looks_public() -> None:
    message = MessageSnapshot(
        1,
        PUBLISHED,
        text="@person t.me/false",
        entities=(
            MessageEntity("mention_name", 0, 7),
            MessageEntity("text_url", 8, 10, "https://example.org"),
        ),
    )
    assert extract_candidates(channel(PostSnapshot((message,)))) == ()


def test_poll_references_have_distinct_origins() -> None:
    poll = PollSnapshot(
        PollText("Read @source?"),
        (
            PollText("No"),
            PollText("Yes", (MessageEntity("text_url", 0, 3, "t.me/source"),)),
        ),
    )
    message = MessageSnapshot(3, PUBLISHED, poll=poll)
    (candidate,) = extract_candidates(channel(PostSnapshot((message,))))
    question, answer = candidate.references
    assert question.origin == "poll_question"
    assert question.excerpt == poll.question.text
    assert answer.origin == "poll_answer"
    assert answer.answer_index == 1
    assert answer.excerpt == "Yes"
    assert candidate.distinct_post_count == 1


@pytest.mark.parametrize(
    "text",
    [
        "mail@example.org, mail@sample, x@t.me/other, @@repeat",
        "t.me/c/123/456 t.me/+invite t.me/joinchat/invite",
        "t.me/addstickers/pack t.me/share/url?url=t.me/other t.me/proxy?server=host",
        "t.me/oauth t.me/s/ t.me/12345 t.me/s/Example/no",
        "not.me/other example.t.me/other https://t.me.example.org/news",
        "https://example.org/t.me/other https://example.org/@news",
        "tg://resolve?domain=@other example.org?url=t.me/other",
        "t.me/bad-name @bad-name @mixedЖ @1invalid @" + "a" * 33,
        "t.me/SeEd/123 @seed",
    ],
)
def test_skip_false_candidates(text: str) -> None:
    assert extract_candidates(channel(description=text)) == ()


def test_description_only_and_public_previews() -> None:
    snapshot = channel(
        description="(@First), HTTPS://T.ME/s/second/55. t.me/Third_name"
    )
    candidates = extract_candidates(snapshot)
    assert [item.target for item in candidates] == ["first", "second", "third_name"]
    assert all(item.distinct_post_count == 0 for item in candidates)


@pytest.mark.parametrize(
    "separator", [",", ";", "،", "؛", "，", "、", "。", "…", "|", "✅", "📢", "🇺🇸"]
)
def test_adjacent_links_in_descriptions(separator: str) -> None:
    links = ["t.me/alpha", "HTTPS://T.ME/s/Bravo/123", "t.me/Charlie/4/5"]
    text = separator.join(links) + separator
    candidates = extract_candidates(channel(description=text))
    assert [c.target for c in candidates] == ["alpha", "bravo", "charlie"]
    assert [c.references[0].value for c in candidates] == links
    assert all(c.references[0].excerpt == text for c in candidates)


def test_quoted_and_decorated_public_links_keep_verbatim_evidence() -> None:
    text = "“https://t.me/alpha” ‘t.me/bravo/12?single’ https://t.me/news✅"
    candidates = extract_candidates(channel(description=text))
    assert [c.references[0].value for c in candidates] == [
        "https://t.me/alpha",
        "t.me/bravo/12?single",
        "https://t.me/news",
    ]
    assert all(c.references[0].excerpt == text for c in candidates)


@pytest.mark.parametrize(
    "text",
    [
        "(https://t.me/alpha),@bravo",
        "(https://t.me/alpha\u200f),@bravo",
        "https://t.me/alpha\u200f🇺🇸@bravo",
        "[https://t.me/alpha]،@bravo",
        "https://t.me/alpha🇺🇸@bravo",
    ],
)
def test_plain_link_boundaries_preserve_the_adjacent_mention(text: str) -> None:
    snapshot = channel(description=text)
    link, mention = extract_candidates(snapshot)
    assert link.references[0].value == "https://t.me/alpha"
    assert mention.references[0].value == "@bravo"
    assert link.references[0].excerpt == mention.references[0].excerpt == text
    assert not extract_candidates(snapshot, rules_version=7)


@pytest.mark.parametrize("mark", ["\u200e", "\u200f", "\u061c"])
def test_direction_marks_after_links(mark: str) -> None:
    text = f"https://t.me/alpha{mark} t.me/bravo/123?single{mark}"
    snapshot = channel(description=text)
    links = extract_candidates(snapshot)
    assert [c.references[0].value for c in links] == [
        "https://t.me/alpha",
        "t.me/bravo/123?single",
    ]
    (old,) = extract_candidates(snapshot, rules_version=7)
    assert old.references[0].value == f"t.me/bravo/123?single{mark}"


def test_punctuation_and_adjacent_mentions_around_entities() -> None:
    text = "t.me/one，@two t.me/three؟"
    message = MessageSnapshot(
        1, PUBLISHED, text, entities=(MessageEntity("mention", 9, 4),)
    )
    candidates = extract_candidates(channel(PostSnapshot((message,))))
    assert [c.target for c in candidates] == ["one", "two", "three"]
    assert candidates[-1].references[0].value == "t.me/three"


@pytest.mark.parametrize(
    "text",
    [
        "https://example.org/t.me/nested,t.me/hidden",
        "https://example.org/?next=t.me/nested،t.me/hidden",
        "tg://resolve?domain=hidden,t.me/hidden",
        "t.me/share/url?url=t.me/nested，@hidden",
        "t.me/c/123/456?url=t.me/nested,t.me/hidden",
        "https://example.org/t.me/nested|t.me/hidden",
        "t.me/c/123/456?url=t.me/nested✅t.me/hidden",
        "t.me/+invite✅ t.me/c/123/456” t.me/bad-name✅",
        "https://example.org/?url=(https://t.me/nested),@hidden",
        "t.me/share/url?url=t.me/nested🇺🇸t.me/hidden",
        "t.me/+invite🇺🇸 t.me/c/123/456\u200f t.me/bad-name🇺🇸",
    ],
)
def test_nested_links_stay_inside_their_url(text: str) -> None:
    assert not extract_candidates(channel(description=text))


def test_query_and_fragment_do_not_introduce_a_second_candidate() -> None:
    text = "t.me/real?url=t.me/nested,t.me/other t.me/real#x،@hidden t.me/real#x|t.me/other"
    (candidate,) = extract_candidates(channel(description=text))
    assert candidate.target == "real"
    assert [r.value for r in candidate.references] == text.split()


def test_legacy_replay_preserves_candidate_numbering() -> None:
    seed = channel(
        description="t.me/alpha,t.me/bravo t.me/news。 t.me/read|t.me/more @listed"
    )
    (old,) = extract_candidates(seed, rules_version=5)
    assert old.target == "listed"
    assert [c.target for c in extract_candidates(seed, rules_version=6)] == [
        "alpha",
        "bravo",
        "news",
        "listed",
    ]
    assert [c.target for c in extract_candidates(seed)] == [
        "alpha",
        "bravo",
        "news",
        "read",
        "more",
        "listed",
    ]


def test_bare_handle_validation() -> None:
    assert is_handle("Name_123")
    assert is_handle("a" * 32)
    assert not any(
        is_handle(name) for name in ("", "@news", "id:1", "3rd", "a" * 33, "héllo")
    )


def test_forward_references_prefer_the_album_caption_without_moving_links() -> None:
    photo = MessageSnapshot(15, PUBLISHED, is_forwarded=True, forward_channel_id=456)
    caption = MessageSnapshot(
        14,
        PUBLISHED,
        "Weekly bulletin from @station",
        is_forwarded=True,
        forward_channel_id=456,
        forward_published_at=PUBLISHED,
    )
    older = MessageSnapshot(
        13,
        PUBLISHED,
        "Earlier bulletin",
        is_forwarded=True,
        forward_channel_id=456,
        forward_message_id=8,
    )
    snapshot = channel(
        PostSnapshot((photo, caption), grouped_id=7), PostSnapshot((older,))
    )
    forwarded, mention = extract_candidates(snapshot)
    assert [r.message_id for r in forwarded.references] == [14, 15, 13]
    assert forwarded.references[0].excerpt == caption.text
    assert mention.references[0].message_id == 14
    legacy, _ = extract_candidates(snapshot, rules_version=8)
    assert [r.message_id for r in legacy.references] == [15, 14, 13]


def test_forward_priority_is_local_to_each_source_and_preserves_mentions() -> None:
    def member(mid: int, source: int, original: int | None = None) -> MessageSnapshot:
        return MessageSnapshot(
            mid,
            PUBLISHED,
            f"Part {mid} from @station",
            is_forwarded=True,
            forward_channel_id=source,
            forward_message_id=original,
            forward_published_at=PUBLISHED,
        )

    post = PostSnapshot(
        (member(4, 456), member(3, 789), member(2, 456, 8), member(1, 789)),
        grouped_id=7,
    )
    candidates = extract_candidates(channel(post))
    assert [(c.target, [r.message_id for r in c.references]) for c in candidates] == [
        ("id:456", [2, 4]),
        ("station", [4, 3, 2, 1]),
        ("id:789", [3, 1]),
    ]


def test_multilingual_punctuation_keeps_the_older_candidate_order_on_replay() -> None:
    seed = channel(
        description="https://t.me/agenda：最新消息 t.me/read؟أخبار عاجلة t.me/extra；重要 @listed"
    )
    assert [c.target for c in extract_candidates(seed, rules_version=8)] == ["listed"]
    assert [c.target for c in extract_candidates(seed)] == [
        "agenda",
        "read",
        "extra",
        "listed",
    ]
