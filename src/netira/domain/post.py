from dataclasses import dataclass
from datetime import datetime

from .identifiers import validate_channel_id


@dataclass(frozen=True, slots=True)
class MessageEntity:
    kind: str
    offset: int
    length: int
    url: str | None = None


@dataclass(frozen=True, slots=True)
class PollText:
    text: str
    entities: tuple[MessageEntity, ...] = ()


@dataclass(frozen=True, slots=True)
class PollSnapshot:
    question: PollText
    answers: tuple[PollText, ...]


@dataclass(frozen=True, slots=True)
class MessageSnapshot:
    message_id: int
    published_at: datetime
    text: str | None = None
    views: int | None = None
    forwards: int | None = None
    is_forwarded: bool = False
    forward_channel_id: int | None = None
    forward_name: str | None = None
    entities: tuple[MessageEntity, ...] = ()
    poll: PollSnapshot | None = None
    media_type: str | None = None
    forward_message_id: int | None = None
    forward_published_at: datetime | None = None

    def __post_init__(self) -> None:
        if type(self.message_id) is not int or self.message_id <= 0:
            raise ValueError("Message ID must be positive")
        if self.forward_channel_id is not None:
            validate_channel_id(self.forward_channel_id)
        if self.forward_message_id is not None:
            if self.forward_channel_id is None:
                raise ValueError("A forwarded message ID requires a source channel")
            if type(self.forward_message_id) is not int or self.forward_message_id <= 0:
                raise ValueError("Forwarded message ID must be positive")
        if self.published_at.utcoffset() is None:
            raise ValueError("Publication time requires a timezone")
        if (
            self.forward_published_at is not None
            and self.forward_published_at.utcoffset() is None
        ):
            raise ValueError("Original publication time requires a timezone")
        if self.views is not None and self.views < 0:
            raise ValueError("Views cannot be negative")
        if self.forwards is not None and self.forwards < 0:
            raise ValueError("Forward count cannot be negative")
        if not self.is_forwarded and (
            self.forward_channel_id is not None
            or self.forward_name is not None
            or self.forward_published_at is not None
        ):
            raise ValueError("Only forwarded messages can have a forward source")

    @property
    def forward_evidence_rank(self) -> tuple[bool, ...]:
        if self.forward_message_id is None and self.forward_published_at is None:
            return ()
        return (
            self.forward_message_id is not None,
            self.forward_published_at is not None,
            bool(self.text or self.poll),
        )


@dataclass(frozen=True, slots=True)
class PostSnapshot:
    messages: tuple[MessageSnapshot, ...]
    grouped_id: int | None = None

    def __post_init__(self) -> None:
        if not self.messages:
            raise ValueError("A post requires at least one message")
        if len(self.messages) > 1 and self.grouped_id is None:
            raise ValueError("An album requires a group ID")

    @property
    def first_message_id(self) -> int:
        return min(message.message_id for message in self.messages)
