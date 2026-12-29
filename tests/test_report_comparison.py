from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from netira.analysis import RULES_VERSION
from netira.domain import ChannelSnapshot, MessageSnapshot, PostSnapshot
from netira.domain.post import PollSnapshot, PollText
from netira.reporting.comparison import channel_names, compare_posts, forwarding_counts

NOW = datetime(2026, 1, 1, tzinfo=UTC)
type Record = dict[str, Any]


def test_counts_overlap_by_post_within_each_direction() -> None:
    channels = [{"channel_id": 1, "posts": [1, 2, 3]}, {"channel_id": 2, "posts": [1]}]
    evidence = {
        f"E{i}": {
            "channel_id": channel,
            "target_channel_id": target,
            "post_id": post,
            "kind": kind,
        }
        for i, (channel, target, post, kind) in enumerate(
            [
                (1, 2, 1, "forward"),
                (1, 2, 1, "forward"),
                (1, 2, 1, "link"),
                (1, 2, 1, "link"),
                (1, 2, 2, "forward"),
                (1, 2, 2, "mention"),
                (1, 2, 3, "link"),
                (1, 2, None, "link"),
                (2, 1, 1, "forward"),
                (1, 3, 1, "forward"),
                (2, 2, 1, "forward"),
            ],
            1,
        )
    }
    main, other = forwarding_counts(channels, evidence)
    assert main == {
        "channel_id": 1,
        "target_channel_id": 2,
        "posts": 2,
        "total": 3,
        "links": 1,
        "mentions": 1,
        "evidence_ids": ["E1", "E5", "E3", "E6"],
    }
    assert other == {
        "channel_id": 2,
        "target_channel_id": 1,
        "posts": 1,
        "total": 1,
        "links": 0,
        "mentions": 0,
        "evidence_ids": ["E9"],
    }


def post(pid: int, category: str | None = None, *, status: str = "analyzed") -> Record:
    return {
        "post_id": pid,
        "classification_status": status,
        "findings": [
            {"category_id": category, "evidence_ids": ["E2"], "stance": "endorsement"}
        ]
        if category
        else [],
    }


def compared(
    forward: PostSnapshot,
    sources: tuple[PostSnapshot, ...],
    *,
    status: str = "analyzed",
    category: str | None = None,
    rules_version: int = RULES_VERSION,
) -> tuple[Record, Record, list[Record]]:
    a = post(forward.first_message_id, category, status=status)
    if a["findings"]:
        a["findings"][0].update(stance="unclear", evidence_ids=["E3"])
    b = [post(p.first_message_id, "claim") for p in sources]
    matches = compare_posts(
        [
            ChannelSnapshot(1, NOW, "Main", posts=(forward,)),
            ChannelSnapshot(2, NOW, "News", posts=sources),
        ],
        [{"channel_id": 1, "posts": [a]}, {"channel_id": 2, "posts": b}],
        {
            f"E{i}": {
                "kind": "forward",
                "channel_id": 1,
                "post_id": forward.first_message_id,
                "message_id": message.message_id,
            }
            for i, message in enumerate(forward.messages, 1)
        },
        rules_version=rules_version,
    )
    return a, b[0], matches


FORWARD = PostSnapshot(
    (MessageSnapshot(1, NOW, "Message", is_forwarded=True, forward_channel_id=2),)
)
SOURCE = PostSnapshot((MessageSnapshot(1, NOW - timedelta(seconds=17), "Message"),))


@pytest.mark.parametrize("category", [None, "other"])
def test_disagreement_flags_both_posts_without_rewriting_findings(
    category: str | None,
) -> None:
    a, b, matches = compared(FORWARD, (SOURCE,), category=category)
    assert a["review_peers"] == [{"channel_id": 2, "post_id": 1}]
    assert b["review_peers"] == [{"channel_id": 1, "post_id": 1}]
    if category is None:
        assert not a["findings"]
    assert b["findings"][0]["category_id"] == "claim"
    assert matches[0]["delay_seconds"] == 17
    assert matches[0]["shared_categories"] == []
    assert matches[0]["evidence_ids"] == ["E1"]


def test_stance_difference_alone_is_expected() -> None:
    a, b, matches = compared(FORWARD, (SOURCE,), category="claim")
    assert "review_peers" not in a and "review_peers" not in b
    assert matches == [
        {
            "channel_id": 1,
            "post_id": 1,
            "target_channel_id": 2,
            "target_post_id": 1,
            "delay_seconds": 17,
            "shared_categories": ["claim"],
            "evidence_ids": ["E1", "E3", "E2"],
        }
    ]


def test_failed_classification_is_not_a_negative() -> None:
    a, b, _ = compared(FORWARD, (SOURCE,), status="failed")
    assert "review_peers" not in a and "review_peers" not in b


def test_identical_text_does_not_identify_ambiguous_or_later_source() -> None:
    repeated = PostSnapshot((MessageSnapshot(2, NOW, "Message"),))
    later = PostSnapshot((MessageSnapshot(2, NOW + timedelta(seconds=4), "Message"),))
    assert not compared(FORWARD, (SOURCE, repeated))[2]
    assert not compared(FORWARD, (later,))[2]
    assert not compared(repeated, (SOURCE,))[2]


def test_poll_and_extra_caption_do_not_match_plain_text() -> None:
    poll = PollSnapshot(PollText("Message"), ())
    album = PostSnapshot(
        (*FORWARD.messages, MessageSnapshot(2, NOW, "Comment")), grouped_id=1
    )
    for source in (PostSnapshot((MessageSnapshot(2, NOW, poll=poll),)), album):
        a, b, matches = compared(FORWARD, (source,))
        assert not matches and "review_peers" not in a and "review_peers" not in b


def relay_message(
    original_id: int | None, published: datetime | None, *, message_id: int = 14
) -> MessageSnapshot:
    return MessageSnapshot(
        message_id,
        NOW,
        "Message" if message_id == 14 else None,
        is_forwarded=True,
        forward_channel_id=2,
        forward_message_id=original_id,
        forward_published_at=published,
    )


def test_known_original_outside_the_sample_is_not_replaced_by_a_copy() -> None:
    earlier = NOW - timedelta(seconds=900)
    copy = PostSnapshot((MessageSnapshot(8, NOW - timedelta(seconds=60), "Message"),))
    for header in (
        relay_message(7, earlier),
        relay_message(7, None),
        relay_message(None, earlier),
    ):
        assert not compared(PostSnapshot((header,)), (copy,))[2]


def test_header_disambiguates_repeated_text_in_the_same_source() -> None:
    earlier = NOW - timedelta(seconds=900)
    original = PostSnapshot((MessageSnapshot(7, earlier, "Message"),))
    copy = PostSnapshot((MessageSnapshot(8, NOW - timedelta(seconds=60), "Message"),))
    relay = PostSnapshot((relay_message(7, earlier),))
    for sources in ((copy, original), (original, copy)):
        (match,) = compared(relay, sources)[2]
        assert match["target_post_id"] == 7
        assert match["delay_seconds"] == 900
    assert not compared(PostSnapshot((relay_message(7, NOW),)), (original,))[2]


def test_forward_header_can_identify_a_noninitial_album_member() -> None:
    earlier = NOW - timedelta(seconds=900)
    album = PostSnapshot(
        (MessageSnapshot(6, earlier, "Message"), MessageSnapshot(7, earlier)),
        grouped_id=1,
    )
    relay = PostSnapshot((relay_message(7, earlier),))
    (match,) = compared(relay, (album,))[2]
    assert match["target_post_id"] == 6
    other = PostSnapshot((MessageSnapshot(8, earlier, "Message"),))
    mixed = PostSnapshot(
        (relay_message(7, earlier), relay_message(8, earlier, message_id=15)),
        grouped_id=2,
    )
    assert not compared(mixed, (album, other))[2]
    assert not compared(mixed, (album,))[2]


@pytest.mark.parametrize(
    ("original", "with_timestamp"), [(9, True), (9, False), (None, True)]
)
def test_forward_must_not_predate_the_referenced_album_member(
    original: int | None, with_timestamp: bool
) -> None:
    future = NOW + timedelta(seconds=10)
    album = PostSnapshot(
        (
            MessageSnapshot(8, NOW - timedelta(seconds=70)),
            MessageSnapshot(9, future, "Message"),
        ),
        grouped_id=1,
    )
    relay = PostSnapshot((relay_message(original, future if with_timestamp else None),))
    assert not compared(relay, (album,))[2]


def test_album_cites_the_forward_with_the_known_source_message() -> None:
    earlier = SOURCE.messages[0].published_at
    caption = relay_message(1, earlier)
    photo = relay_message(None, None, message_id=15)
    album = PostSnapshot((caption, photo), grouped_id=7)
    (match,) = compared(album, (SOURCE,))[2]
    assert match["evidence_ids"] == ["E1"]


def test_without_headers_the_saved_album_reference_stays_stable() -> None:
    album = PostSnapshot(
        (relay_message(None, None), relay_message(None, None, message_id=15)),
        grouped_id=7,
    )
    (match,) = compared(album, (SOURCE,))[2]
    assert match["evidence_ids"] == ["E2"]


def test_album_cites_dated_caption_when_source_id_is_missing() -> None:
    earlier = SOURCE.messages[0].published_at
    caption = relay_message(None, earlier)
    for date in (None, earlier):
        photo = relay_message(None, date, message_id=15)
        album = PostSnapshot((caption, photo), grouped_id=7)
        (match,) = compared(album, (SOURCE,))[2]
        assert match["evidence_ids"] == ["E1"]


@pytest.mark.parametrize("original_id", [None, 10])
def test_forward_cannot_precede_a_caption_on_another_album_member(
    original_id: int | None,
) -> None:
    earlier = NOW - timedelta(seconds=45)
    relay = PostSnapshot(
        (relay_message(original_id, earlier if original_id else None),)
    )
    for offset in (0, 30):
        album = PostSnapshot(
            (
                MessageSnapshot(10, earlier),
                MessageSnapshot(11, NOW + timedelta(seconds=offset), "Message"),
            ),
            grouped_id=7,
        )
        matches = compared(relay, (album,))[2]
        assert bool(matches) == (offset == 0)
        if original_id is None:
            (legacy,) = compared(relay, (album,), rules_version=8)[2]
            assert legacy["delay_seconds"] == 45


def test_matching_text_is_checked_against_each_relay_member_time() -> None:
    source = PostSnapshot(
        (
            MessageSnapshot(10, NOW - timedelta(seconds=60), "First"),
            MessageSnapshot(11, NOW, "Second"),
        ),
        grouped_id=7,
    )
    relay = PostSnapshot(
        tuple(
            MessageSnapshot(
                mid,
                NOW - timedelta(seconds=10),
                text,
                is_forwarded=True,
                forward_channel_id=2,
            )
            for mid, text in [(20, "First"), (21, "Second")]
        ),
        grouped_id=8,
    )
    assert not compared(relay, (source,))[2]


def test_title_can_already_contain_another_channels_id() -> None:
    names = channel_names(
        [
            {"channel_id": 1, "title": "News"},
            {"channel_id": 2, "title": "News"},
            {"channel_id": 3, "title": "News (1)"},
        ]
    )
    assert len(set(names.values())) == 3
