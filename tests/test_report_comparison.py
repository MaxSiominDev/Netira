from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from netira.domain import ChannelSnapshot, MessageSnapshot, PostSnapshot
from netira.domain.post import PollSnapshot, PollText
from netira.reporting.comparison import compare_posts, forwarding_counts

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
            "E1": {
                "kind": "forward",
                "channel_id": 1,
                "post_id": forward.first_message_id,
            }
        },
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
