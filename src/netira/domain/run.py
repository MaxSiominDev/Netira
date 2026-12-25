from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum, auto
from uuid import UUID


class RunStatus(StrEnum):
    RUNNING = auto()
    INTERRUPTED = auto()
    COMPLETED = auto()
    PARTIAL = auto()
    FAILED = auto()


class StepRole(StrEnum):
    SEED = auto()
    SELECTED = auto()


class StepStatus(StrEnum):
    PENDING = auto()
    RUNNING = auto()
    COMPLETED = auto()
    FAILED = auto()


@dataclass(frozen=True, slots=True)
class Run:
    id: UUID
    seed: str
    seed_step_id: int
    post_limit: int
    status: RunStatus
    created_at: datetime
    telegram_request_limit: int
    telegram_requests_used: int
    llm_request_limit: int
    llm_requests_used: int


@dataclass(frozen=True, slots=True)
class RunStep:
    id: int
    run_id: UUID
    role: StepRole
    target: str
    resolved_channel_id: int | None
    status: StepStatus
    attempt_count: int
    started_at: datetime | None
    finished_at: datetime | None
    error_code: str | None
    retry_after_utc: datetime | None


@dataclass(frozen=True, slots=True)
class Attempt:
    step_id: int
    number: int
