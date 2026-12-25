from dataclasses import dataclass
from datetime import datetime

from .identifiers import validate_channel_id
from .post import PostSnapshot


@dataclass(frozen=True, slots=True)
class ChannelSnapshot:
    channel_id: int
    observed_at: datetime
    title: str
    username: str | None = None
    description: str | None = None
    subscribers: int | None = None
    posts: tuple[PostSnapshot, ...] = ()

    def __post_init__(self) -> None:
        validate_channel_id(self.channel_id)
        if self.observed_at.utcoffset() is None:
            raise ValueError("Observation time requires a timezone")
        if self.subscribers is not None and self.subscribers < 0:
            raise ValueError("Subscriber count cannot be negative")
        groups: set[int] = set()
        messages: set[int] = set()
        for post in self.posts:
            if post.grouped_id is not None:
                if post.grouped_id in groups:
                    raise ValueError("An album cannot span multiple posts")
                groups.add(post.grouped_id)
            for message in post.messages:
                if message.message_id in messages:
                    raise ValueError("Duplicate message ID in channel snapshot")
                messages.add(message.message_id)
