import re
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

type ReferenceOrigin = Literal["description", "message", "poll_question", "poll_answer"]


def is_handle(value: str) -> bool:
    return re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,31}", value) is not None


@dataclass(frozen=True, slots=True)
class Reference:
    kind: Literal["mention", "link", "forward"]
    origin: ReferenceOrigin
    value: str | int
    source_channel_id: int
    timestamp: datetime
    post_id: int | None
    message_id: int | None
    excerpt: str | None
    answer_index: int | None = None


@dataclass(frozen=True, slots=True)
class Candidate:
    target: str
    references: tuple[Reference, ...]

    @property
    def reference_count(self) -> int:
        return len(self.references)

    @property
    def distinct_post_count(self) -> int:
        return len({r.post_id for r in self.references if r.post_id is not None})
