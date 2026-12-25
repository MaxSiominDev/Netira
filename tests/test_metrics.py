from datetime import UTC, date, datetime, timedelta, timezone

from netira.domain import ChannelSnapshot, MessageSnapshot, PostSnapshot
from netira.domain.post import PollSnapshot, PollText
from netira.metrics import calculate_metrics

OBSERVED = datetime(2026, 12, 4, tzinfo=UTC)


def test_activity_across_four_calendar_days() -> None:
    first = datetime(2026, 12, 2, 1, tzinfo=timezone(timedelta(hours=3)))
    album = PostSnapshot(
        (
            MessageSnapshot(3, OBSERVED, views=300, forwards=5, is_forwarded=True),
            MessageSnapshot(
                2, first, text="Caption", views=295, forwards=6, is_forwarded=True
            ),
        ),
        grouped_id=7,
    )
    poll = PollSnapshot(PollText("A or B?"), (PollText("A"), PollText("B")))
    posts = (
        PostSnapshot((MessageSnapshot(5, OBSERVED, text="A", views=100, forwards=2),)),
        PostSnapshot((MessageSnapshot(4, OBSERVED, views=0, forwards=0, poll=poll),)),
        album,
        PostSnapshot((MessageSnapshot(1, OBSERVED, forwards=4, is_forwarded=True),)),
    )
    result = calculate_metrics(ChannelSnapshot(1, OBSERVED, "Events", posts=posts))

    assert result.posts_collected == 4
    assert result.observation_start == date(2026, 12, 1)
    assert result.observation_end == date(2026, 12, 4)
    assert result.observation_days == 4
    assert result.average_posts_per_day == 1
    assert result.posts_with_known_views == 3
    assert result.mean_views == 400 / 3
    assert result.median_views == 100
    assert result.forwarded_posts == 2
    assert result.forwarded_post_share == 0.5
    assert result.posts_with_known_forwarding_metrics == 2
    assert result.forwards_per_1000_views == 20
    assert result.posts_with_text == 3
    assert result.text_coverage == 0.75


def test_empty_snapshot_has_zero_counts_and_undefined_rates() -> None:
    result = calculate_metrics(ChannelSnapshot(1, OBSERVED, "Events"))
    assert result.posts_collected == result.observation_days == 0
    assert result.observation_start is None
    assert result.observation_end == OBSERVED.date()
    assert result.average_posts_per_day is None
    assert result.mean_views is result.median_views is None
    assert result.forwarded_post_share is result.forwards_per_1000_views is None
    assert result.text_coverage is None
    assert (
        result.posts_with_known_views == result.posts_with_known_forwarding_metrics == 0
    )


def test_clock_skew_cannot_produce_a_negative_rate() -> None:
    future = MessageSnapshot(1, OBSERVED + timedelta(days=2))
    snapshot = ChannelSnapshot(1, OBSERVED, "Events", posts=(PostSnapshot((future,)),))
    result = calculate_metrics(snapshot)
    assert result.observation_days == 0
    assert result.average_posts_per_day is None


def test_missing_counters_do_not_count_as_zero() -> None:
    messages = (
        MessageSnapshot(1, OBSERVED, text=" "),
        MessageSnapshot(2, OBSERVED, forwards=8),
    )
    post = PostSnapshot(messages, grouped_id=6)
    result = calculate_metrics(ChannelSnapshot(1, OBSERVED, "Events", posts=(post,)))
    assert result.average_posts_per_day == 1
    assert result.mean_views is result.median_views is None
    assert result.posts_with_known_views == 0
    assert result.forwards_per_1000_views is None
    assert result.forwarded_post_share == result.text_coverage == 0


def test_onward_rate_uses_matched_counters_and_totals() -> None:
    posts = tuple(
        PostSnapshot((MessageSnapshot(i, OBSERVED, views=views, forwards=forwards),))
        for i, (views, forwards) in enumerate(
            [(100, 0), (400, 4), (0, 7), (1000, None)], start=1
        )
    )
    result = calculate_metrics(ChannelSnapshot(1, OBSERVED, "Events", posts=posts))
    assert result.median_views == 250
    assert result.posts_with_known_forwarding_metrics == 2
    assert result.forwards_per_1000_views == 8
