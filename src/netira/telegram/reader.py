from dataclasses import dataclass
from typing import Protocol

from netira.domain import Attempt, ChannelSnapshot, MessageSnapshot


@dataclass(frozen=True, slots=True)
class HistoryItem:
    """A raw ID advances pagination even when a service event has no publication"""

    message_id: int
    message: MessageSnapshot | None = None
    grouped_id: int | None = None


@dataclass(frozen=True, slots=True)
class HistoryPage:
    items: tuple[HistoryItem, ...]
    complete: bool = False


class TelegramReader(Protocol):
    async def resolve_channel(self, attempt: Attempt, target: str | int) -> int: ...

    async def get_channel_details(
        self, attempt: Attempt, channel_id: int
    ) -> ChannelSnapshot: ...

    async def get_history(
        self, attempt: Attempt, channel_id: int, offset_id: int
    ) -> HistoryPage: ...
