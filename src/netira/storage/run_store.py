from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from threading import Lock
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import Engine, select, update
from sqlalchemy.orm import Session, selectinload, sessionmaker

from netira.domain import (
    Attempt,
    ChannelSnapshot,
    Run,
    RunStatus,
    RunStep,
    StepRole,
    StepStatus,
)
from netira.domain.identifiers import validate_channel_id

from .errors import BudgetExhaustedError, NotFoundError, StateError
from .mapping import snapshot_row, to_run, to_snapshot, to_step
from .models import (
    AnalysisConfigRow,
    ChannelRow,
    PostRow,
    ProfileRow,
    RunRow,
    SelectionRow,
    SnapshotRow,
    StepRow,
    SynthesisRow,
    TelegramCooldownRow,
)

if TYPE_CHECKING:
    from netira.analysis.config import AnalysisConfig

_SESSION_ID = "telegram.session"


def _target(value: str) -> str:
    name = value.strip().removeprefix("@").casefold()
    if not name:
        raise ValueError("A channel target is required")
    return name


def _get_run(session: Session, run_id: UUID) -> RunRow:
    run = session.get(RunRow, run_id)
    if run is None:
        raise NotFoundError(f"Unknown run {run_id}")
    return run


def _running(session: Session, run_id: UUID) -> RunRow:
    run = _get_run(session, run_id)
    if run.status != RunStatus.RUNNING:
        raise StateError(f"Run {run_id} is {run.status}")
    return run


def _steps(session: Session, run_id: UUID) -> list[StepRow]:
    query = select(StepRow).where(StepRow.run_id == run_id).order_by(StepRow.id)
    return list(session.scalars(query))


def _unfinished_analysis(session: Session, run_id: UUID) -> bool:
    synthesis = session.get(SynthesisRow, run_id)
    if synthesis and synthesis.status != StepStatus.COMPLETED:
        return True
    selection = session.get(SelectionRow, run_id)
    if selection is None:
        return False
    if selection.status != StepStatus.COMPLETED:
        return True
    pending = (
        select(SnapshotRow.id)
        .outerjoin(ProfileRow)
        .where(
            SnapshotRow.run_id == run_id,
            ProfileRow.status.is_distinct_from(StepStatus.COMPLETED),
        )
        .limit(1)
    )
    return session.scalar(pending) is not None


def _get_step(session: Session, step_id: int) -> StepRow:
    step = session.get(StepRow, step_id)
    if step is None:
        raise NotFoundError(f"Unknown step {step_id}")
    return step


def _active_step(session: Session, attempt: Attempt) -> StepRow:
    step = _get_step(session, attempt.step_id)
    _running(session, step.run_id)
    if step.status != StepStatus.RUNNING or step.attempt_count != attempt.number:
        raise StateError(
            f"Attempt {attempt.number} of step {step.id} is no longer active"
        )
    return step


def _snapshot(session: Session, run_id: UUID, channel_id: int) -> SnapshotRow:
    validate_channel_id(channel_id)
    row = session.scalar(
        select(SnapshotRow)
        .filter_by(run_id=run_id, channel_id=channel_id)
        .options(selectinload(SnapshotRow.posts).selectinload(PostRow.messages))
    )
    if row is None:
        raise NotFoundError(f"No snapshot for channel {channel_id} in run {run_id}")
    return row


def _has_snapshot(session: Session, run_id: UUID, channel_id: int) -> bool:
    query = select(SnapshotRow.id).filter_by(run_id=run_id, channel_id=channel_id)
    return session.scalar(query) is not None


def _complete(step: StepRow) -> None:
    step.status = StepStatus.COMPLETED
    step.finished_at = datetime.now(UTC)


def _fail(step: StepRow, error_code: str, deadline: datetime | None = None) -> None:
    step.status = StepStatus.FAILED
    step.error_code = error_code
    step.retry_after_utc = deadline
    step.finished_at = datetime.now(UTC)


def _extend_cooldown(session: Session, method: str, deadline: datetime) -> datetime:
    if deadline.utcoffset() is None:
        raise ValueError("Retry deadline requires a timezone")
    deadline = deadline.astimezone(UTC)
    row = session.get(TelegramCooldownRow, (_SESSION_ID, method))
    if row is None:
        row = TelegramCooldownRow(
            session_id=_SESSION_ID, method=method, retry_after_utc=deadline
        )
        session.add(row)
    elif row.retry_after_utc < deadline:
        row.retry_after_utc = deadline
    return row.retry_after_utc


class RunStore:
    def __init__(self, engine: Engine):
        from .analysis_store import AnalysisStore

        self.analysis = AnalysisStore(self)
        self._sessions = sessionmaker(engine)
        self._lock = Lock()
        self._closed = False

    @contextmanager
    def _transaction(self) -> Iterator[Session]:
        with self._lock:
            if self._closed:
                raise StateError("Store is closed")
            with self._sessions.begin() as session:
                yield session

    def _close(self) -> None:
        with self._lock:
            self._closed = True

    def _recover(self) -> None:
        with self._transaction() as session:
            session.execute(
                update(RunRow)
                .where(RunRow.status == RunStatus.RUNNING)
                .values(status=RunStatus.INTERRUPTED)
            )

    def create_run(
        self,
        seed: str,
        post_limit: int = 50,
        *,
        telegram_request_limit: int = 60,
        llm_request_limit: int = 40,
        analysis_config: "AnalysisConfig | None" = None,
    ) -> Run:
        target = _target(seed)
        if type(post_limit) is not int or post_limit <= 0:
            raise ValueError("Post limit must be a positive integer")
        if type(telegram_request_limit) is not int or telegram_request_limit <= 0:
            raise ValueError("Telegram request limit must be a positive integer")
        if type(llm_request_limit) is not int or llm_request_limit <= 0:
            raise ValueError("LLM request limit must be a positive integer")
        with self._transaction() as session:
            run = RunRow(
                id=uuid4(),
                seed_input=seed,
                post_limit=post_limit,
                telegram_request_limit=telegram_request_limit,
                telegram_requests_used=0,
                llm_request_limit=llm_request_limit,
                llm_requests_used=0,
                status=RunStatus.RUNNING,
                created_at=datetime.now(UTC),
            )
            session.add(run)
            session.flush()
            step = StepRow(
                run_id=run.id,
                role=StepRole.SEED,
                target=target,
                status=StepStatus.PENDING,
            )
            session.add(step)
            if analysis_config is not None:
                session.add(
                    AnalysisConfigRow(
                        run_id=run.id, config=analysis_config.model_dump(mode="json")
                    )
                )
                session.add(SelectionRow(run_id=run.id, status=StepStatus.PENDING))
            session.flush()
            return to_run(run, step.id)

    def get_run(self, run_id: UUID) -> Run:
        with self._transaction() as session:
            run = _get_run(session, run_id)
            seed_id = session.scalars(
                select(StepRow.id).filter_by(run_id=run_id, role=StepRole.SEED)
            ).one()
            return to_run(run, seed_id)

    def list_steps(self, run_id: UUID) -> tuple[RunStep, ...]:
        with self._transaction() as session:
            _get_run(session, run_id)
            return tuple(to_step(step) for step in _steps(session, run_id))

    def get_step(self, step_id: int) -> RunStep:
        with self._transaction() as session:
            return to_step(_get_step(session, step_id))

    def resume_run(self, run_id: UUID) -> Run:
        with self._transaction() as session:
            run = _get_run(session, run_id)
            if run.status == RunStatus.RUNNING:
                raise StateError("Run is already active")
            steps = _steps(session, run_id)
            seed = next(step for step in steps if step.role == StepRole.SEED)
            if run.status == RunStatus.COMPLETED:
                return to_run(run, seed.id)
            if (
                run.status in (RunStatus.FAILED, RunStatus.PARTIAL)
                and all(step.status == StepStatus.COMPLETED for step in steps)
                and not _unfinished_analysis(session, run_id)
            ):
                raise StateError("No outstanding work")
            for step in steps:
                if step.status == StepStatus.RUNNING:
                    step.status = StepStatus.PENDING
                    step.started_at = None
            run.status = RunStatus.RUNNING
            return to_run(run, seed.id)

    def add_selected_step(self, run_id: UUID, target: str) -> RunStep:
        target = _target(target)
        with self._transaction() as session:
            _running(session, run_id)
            if session.get(SelectionRow, run_id) is not None:
                raise StateError("Save the validated selection with its steps")
            selected = [
                step
                for step in _steps(session, run_id)
                if step.role == StepRole.SELECTED
            ]
            for step in selected:
                if step.target == target:
                    return to_step(step)
            if len(selected) >= 5:
                raise StateError("A run can select at most five targets")
            step = StepRow(
                run_id=run_id,
                role=StepRole.SELECTED,
                target=target,
                status=StepStatus.PENDING,
            )
            session.add(step)
            session.flush()
            return to_step(step)

    def start_step(self, step_id: int) -> Attempt:
        with self._transaction() as session:
            step = _get_step(session, step_id)
            _running(session, step.run_id)
            if step.status not in (StepStatus.PENDING, StepStatus.FAILED):
                raise StateError(f"Cannot start a {step.status} step")
            now = datetime.now(UTC)
            if step.retry_after_utc is not None and step.retry_after_utc > now:
                raise StateError(f"Retry blocked until {step.retry_after_utc}")
            step.status = StepStatus.RUNNING
            step.attempt_count += 1
            step.started_at = now
            step.finished_at = None
            step.error_code = None
            step.retry_after_utc = None
            return Attempt(step.id, step.attempt_count)

    def reserve_telegram_request(self, attempt: Attempt) -> int:
        with self._transaction() as session:
            step = _active_step(session, attempt)
            used: int | None = session.scalar(
                update(RunRow)
                .where(
                    RunRow.id == step.run_id,
                    RunRow.telegram_requests_used < RunRow.telegram_request_limit,
                )
                .values(telegram_requests_used=RunRow.telegram_requests_used + 1)
                .returning(RunRow.telegram_requests_used)
            )
            if used is None:
                raise BudgetExhaustedError("Telegram request budget exhausted")
            return used

    def reserve_llm_request(self, run_id: UUID) -> int:
        return self._reserve_model_request(run_id, (RunStatus.RUNNING,))

    def reserve_translation_request(self, run_id: UUID) -> int:
        return self._reserve_model_request(
            run_id, (RunStatus.COMPLETED, RunStatus.PARTIAL)
        )

    def _reserve_model_request(
        self, run_id: UUID, allowed: tuple[RunStatus, ...]
    ) -> int:
        with self._transaction() as session:
            used: int | None = session.scalar(
                update(RunRow)
                .where(
                    RunRow.id == run_id,
                    RunRow.status.in_(allowed),
                    RunRow.llm_requests_used < RunRow.llm_request_limit,
                )
                .values(llm_requests_used=RunRow.llm_requests_used + 1)
                .returning(RunRow.llm_requests_used)
            )
            if used is None:
                run = _get_run(session, run_id)
                if run.status not in allowed:
                    raise StateError(f"Run {run_id} is {run.status}")
                raise BudgetExhaustedError("LLM request budget exhausted")
            return used

    def exhaust_budget(self, attempt: Attempt) -> None:
        with self._transaction() as session:
            step = _active_step(session, attempt)
            run = _get_run(session, step.run_id)
            if run.telegram_requests_used < run.telegram_request_limit:
                raise StateError("Telegram request budget remains")
            run.status = RunStatus.FAILED
            for target in _steps(session, run.id):
                if target.status in (StepStatus.PENDING, StepStatus.RUNNING):
                    _fail(target, "BUDGET_EXHAUSTED")
                elif (
                    target.role == StepRole.SEED
                    and target.status == StepStatus.COMPLETED
                ):
                    # A Telegram cap does not prevent profiling saved samples.
                    run.status = (
                        RunStatus.RUNNING
                        if session.get(SelectionRow, run.id) is not None
                        else RunStatus.PARTIAL
                    )

    def get_cooldown(self, method: str) -> datetime | None:
        with self._transaction() as session:
            row = session.get(TelegramCooldownRow, (_SESSION_ID, method))
            return row.retry_after_utc if row else None

    def record_cooldown(self, method: str, retry_after_utc: datetime) -> None:
        with self._transaction() as session:
            _extend_cooldown(session, method, retry_after_utc)

    def interrupt_for_flood(
        self, attempt: Attempt, method: str, retry_after_utc: datetime
    ) -> None:
        with self._transaction() as session:
            step = _active_step(session, attempt)
            deadline = _extend_cooldown(session, method, retry_after_utc)
            _fail(step, "FLOOD_WAIT", deadline)
            _get_run(session, step.run_id).status = RunStatus.INTERRUPTED

    def bind_channel(self, attempt: Attempt, channel_id: int) -> RunStep:
        validate_channel_id(channel_id)
        with self._transaction() as session:
            step = _active_step(session, attempt)
            if step.resolved_channel_id not in (None, channel_id):
                raise StateError("Resolved channel ID changed")
            if session.get(ChannelRow, channel_id) is None:
                session.add(ChannelRow(id=channel_id))
                session.flush()
            step.resolved_channel_id = channel_id
            if _has_snapshot(session, step.run_id, channel_id):
                _complete(step)
            return to_step(step)

    def complete_collection(
        self, attempt: Attempt, snapshot: ChannelSnapshot
    ) -> RunStep:
        with self._transaction() as session:
            step = _active_step(session, attempt)
            if step.resolved_channel_id != snapshot.channel_id:
                raise StateError("Snapshot does not match the resolved channel")
            run = _get_run(session, step.run_id)
            if len(snapshot.posts) > run.post_limit:
                raise ValueError("Snapshot exceeds the post limit")
            if not _has_snapshot(session, step.run_id, snapshot.channel_id):
                session.add(snapshot_row(step.run_id, snapshot))
            _complete(step)
            return to_step(step)

    def fail_collection(
        self,
        attempt: Attempt,
        error_code: str,
        retry_after_utc: datetime | None = None,
    ) -> RunStep:
        if not error_code.strip():
            raise ValueError("A failure requires an error code")
        if retry_after_utc is not None:
            if retry_after_utc.utcoffset() is None:
                raise ValueError("Retry deadline requires a timezone")
            retry_after_utc = retry_after_utc.astimezone(UTC)
        with self._transaction() as session:
            step = _active_step(session, attempt)
            _fail(step, error_code, retry_after_utc)
            return to_step(step)

    def load_channel_snapshot(self, run_id: UUID, channel_id: int) -> ChannelSnapshot:
        with self._transaction() as session:
            return to_snapshot(_snapshot(session, run_id, channel_id))

    def finish_run(self, run_id: UUID, outcome: RunStatus | None = None) -> Run:
        if outcome is not None and not isinstance(outcome, RunStatus):
            raise TypeError("Run outcome must be a RunStatus")
        with self._transaction() as session:
            run = _running(session, run_id)
            steps = _steps(session, run_id)
            seed = next(step for step in steps if step.role == StepRole.SEED)
            statuses = {step.status for step in steps}
            incomplete = _unfinished_analysis(session, run_id)
            if outcome is None:
                if seed.status != StepStatus.COMPLETED:
                    outcome = RunStatus.FAILED
                elif incomplete or statuses != {StepStatus.COMPLETED}:
                    outcome = RunStatus.PARTIAL
                else:
                    outcome = RunStatus.COMPLETED
            if outcome == RunStatus.RUNNING:
                raise StateError("Running is not a final outcome")
            if outcome == RunStatus.COMPLETED and (
                incomplete or statuses != {StepStatus.COMPLETED}
            ):
                raise StateError("Cannot complete a run with unfinished work")
            if outcome == RunStatus.PARTIAL and (
                seed.status != StepStatus.COMPLETED
                or (
                    not incomplete
                    and statuses != {StepStatus.COMPLETED, StepStatus.FAILED}
                )
            ):
                raise StateError(
                    "A partial run requires a complete seed and unfinished work"
                )
            run.status = outcome
            return to_run(run, seed.id)
