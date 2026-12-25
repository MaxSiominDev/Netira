from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from threading import Lock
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

from .errors import NotFoundError, StateError
from .mapping import snapshot_row, to_run, to_snapshot, to_step
from .models import ChannelRow, PostRow, RunRow, SnapshotRow, StepRow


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


def _get_step(session: Session, step_id: int) -> StepRow:
    step = session.get(StepRow, step_id)
    if step is None:
        raise NotFoundError(f"Unknown step {step_id}")
    _running(session, step.run_id)
    return step


def _active_step(session: Session, attempt: Attempt) -> StepRow:
    step = _get_step(session, attempt.step_id)
    if step.status != StepStatus.RUNNING or step.attempt_count != attempt.number:
        raise StateError(
            f"Attempt {attempt.number} of step {step.id} is no longer active"
        )
    return step


def _has_snapshot(session: Session, run_id: UUID, channel_id: int) -> bool:
    query = select(SnapshotRow.id).filter_by(run_id=run_id, channel_id=channel_id)
    return session.scalar(query) is not None


def _complete(step: StepRow) -> None:
    step.status = StepStatus.COMPLETED
    step.finished_at = datetime.now(UTC)


class RunStore:
    def __init__(self, engine: Engine):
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

    def create_run(self, seed: str, post_limit: int = 50) -> Run:
        target = _target(seed)
        if type(post_limit) is not int or post_limit <= 0:
            raise ValueError("Post limit must be a positive integer")
        with self._transaction() as session:
            run = RunRow(
                id=uuid4(),
                seed_input=seed,
                post_limit=post_limit,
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

    def resume_run(self, run_id: UUID) -> Run:
        with self._transaction() as session:
            run = _get_run(session, run_id)
            if run.status == RunStatus.RUNNING:
                raise StateError("Run is already active")
            steps = _steps(session, run_id)
            seed = next(step for step in steps if step.role == StepRole.SEED)
            if run.status == RunStatus.COMPLETED:
                return to_run(run, seed.id)
            if run.status in (RunStatus.FAILED, RunStatus.PARTIAL) and all(
                step.status == StepStatus.COMPLETED for step in steps
            ):
                raise StateError("No outstanding collection work")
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
            step = session.scalar(
                select(StepRow).filter_by(
                    run_id=run_id, role=StepRole.SELECTED, target=target
                )
            )
            if step is None:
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
            step.status = StepStatus.FAILED
            step.error_code = error_code
            step.retry_after_utc = retry_after_utc
            step.finished_at = datetime.now(UTC)
            return to_step(step)

    def load_channel_snapshot(self, run_id: UUID, channel_id: int) -> ChannelSnapshot:
        validate_channel_id(channel_id)
        with self._transaction() as session:
            row = session.scalar(
                select(SnapshotRow)
                .filter_by(run_id=run_id, channel_id=channel_id)
                .options(selectinload(SnapshotRow.posts).selectinload(PostRow.messages))
            )
            if row is None:
                raise NotFoundError(
                    f"No snapshot for channel {channel_id} in run {run_id}"
                )
            return to_snapshot(row)

    def finish_run(self, run_id: UUID, outcome: RunStatus) -> Run:
        if not isinstance(outcome, RunStatus):
            raise TypeError("Run outcome must be a RunStatus")
        with self._transaction() as session:
            run = _running(session, run_id)
            steps = _steps(session, run_id)
            seed = next(step for step in steps if step.role == StepRole.SEED)
            statuses = {step.status for step in steps}
            if outcome == RunStatus.RUNNING:
                raise StateError("Running is not a final outcome")
            if outcome == RunStatus.COMPLETED and statuses != {StepStatus.COMPLETED}:
                raise StateError("Cannot complete a run with unfinished work")
            if outcome == RunStatus.PARTIAL and (
                seed.status != StepStatus.COMPLETED
                or statuses != {StepStatus.COMPLETED, StepStatus.FAILED}
            ):
                raise StateError(
                    "A partial run requires a complete seed and failed targets"
                )
            run.status = outcome
            return to_run(run, seed.id)
