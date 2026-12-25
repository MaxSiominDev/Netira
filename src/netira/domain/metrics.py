from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True, slots=True)
class ChannelMetrics:
    posts_collected: int
    observation_start: date | None
    observation_end: date
    observation_days: int
    average_posts_per_day: float | None
    posts_with_known_views: int
    mean_views: float | None
    median_views: float | None
    forwarded_posts: int
    forwarded_post_share: float | None
    posts_with_known_forwarding_metrics: int
    forwards_per_1000_views: float | None
    posts_with_text: int
    text_coverage: float | None
