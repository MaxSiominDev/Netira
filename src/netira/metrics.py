from datetime import UTC
from statistics import mean, median

from netira.domain import ChannelSnapshot, MessageSnapshot, PostSnapshot
from netira.domain.metrics import ChannelMetrics


def _has_text(message: MessageSnapshot) -> bool:
    if message.text and message.text.strip():
        return True
    poll = message.poll
    return poll is not None and any(
        field.text.strip() for field in (poll.question, *poll.answers)
    )


def post_has_text(post: PostSnapshot) -> bool:
    return any(_has_text(message) for message in post.messages)


def calculate_metrics(snapshot: ChannelSnapshot) -> ChannelMetrics:
    count = len(snapshot.posts)
    end = snapshot.observed_at.astimezone(UTC).date()
    start = min(
        (
            m.published_at.astimezone(UTC).date()
            for p in snapshot.posts
            for m in p.messages
        ),
        default=None,
    )
    days = (end - start).days + 1 if start is not None and start <= end else 0

    views: list[int] = []
    forwarded = 0
    with_text = 0
    eligible = 0
    total_views = 0
    total_forwards = 0
    for post in snapshot.posts:
        if any(m.is_forwarded for m in post.messages):
            forwarded += 1
        if post_has_text(post):
            with_text += 1

        # Album components can share the same audience
        post_views = max(
            (m.views for m in post.messages if m.views is not None), default=None
        )
        if post_views is None:
            continue
        views.append(post_views)
        post_forwards = max(
            (m.forwards for m in post.messages if m.forwards is not None), default=None
        )
        if post_views > 0 and post_forwards is not None:
            eligible += 1
            total_views += post_views
            total_forwards += post_forwards

    return ChannelMetrics(
        posts_collected=count,
        observation_start=start,
        observation_end=end,
        observation_days=days,
        average_posts_per_day=count / days if days else None,
        posts_with_known_views=len(views),
        mean_views=mean(views) if views else None,
        median_views=median(views) if views else None,
        forwarded_posts=forwarded,
        forwarded_post_share=forwarded / count if count else None,
        posts_with_known_forwarding_metrics=eligible,
        forwards_per_1000_views=1000 * total_forwards / total_views
        if total_views
        else None,
        posts_with_text=with_text,
        text_coverage=with_text / count if count else None,
    )
