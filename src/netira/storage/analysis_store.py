from itertools import batched
from typing import NamedTuple
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from netira.analysis.classification import BatchResult
from netira.analysis.config import AnalysisConfig
from netira.analysis.profile import ChannelProfile
from netira.analysis.selection import Selection
from netira.domain import ChannelSnapshot, StepRole, StepStatus
from netira.domain.identifiers import validate_channel_id
from netira.metrics import post_has_text

from .errors import NotFoundError, StateError
from .mapping import to_snapshot
from .models import (
    AnalysisConfigRow,
    BatchRow,
    ClassificationRow,
    EvidenceRow,
    FindingRow,
    ProfileRow,
    SelectionRow,
    SnapshotRow,
    StepRow,
)
from .run_store import RunStore, _get_run, _running, _snapshot, _target

_BATCH_POSTS = (
    selectinload(BatchRow.posts)
    .selectinload(ClassificationRow.findings)
    .selectinload(FindingRow.evidence)
)


class PlannedBatch(NamedTuple):
    post_ids: tuple[int, ...]
    result: BatchResult | None
    error_code: str | None

    @property
    def pending_ids(self) -> tuple[int, ...]:
        if self.result is None:
            return self.post_ids
        saved = {post.post_id for post in self.result.posts}
        return tuple(pid for pid in self.post_ids if pid not in saved)


def _snapshot_id(session: Session, run_id: UUID, channel_id: int) -> int:
    validate_channel_id(channel_id)
    snapshot_id = session.scalar(
        select(SnapshotRow.id).filter_by(run_id=run_id, channel_id=channel_id)
    )
    if snapshot_id is None:
        raise NotFoundError(f"No snapshot for channel {channel_id} in run {run_id}")
    return snapshot_id


def _writable[T: (SelectionRow, BatchRow, ProfileRow)](row: T | None) -> T:
    if row is None:
        raise StateError("Analysis task was not planned")
    if row.status == StepStatus.COMPLETED:
        raise StateError("Analysis task is already complete")
    return row


def _fail(row: SelectionRow | BatchRow | ProfileRow, code: str) -> None:
    if not code.strip():
        raise ValueError("A failure requires an error code")
    row.status = StepStatus.FAILED
    row.error_code = code


def _post_rows(
    result: BatchResult, positions: dict[int, int]
) -> list[ClassificationRow]:
    return [
        ClassificationRow(
            post_id=post.post_id,
            position=positions[post.post_id],
            findings=[
                FindingRow(
                    category_id=finding.category_id,
                    stance=finding.stance,
                    rationale=finding.rationale,
                    evidence=[
                        EvidenceRow(**item.model_dump()) for item in finding.evidence
                    ],
                )
                for finding in post.findings
            ],
        )
        for post in result.posts
        if post.post_id in positions
    ]


def _load_batches(session: Session, snapshot_id: int) -> tuple[PlannedBatch, ...]:
    saved = session.scalars(
        select(BatchRow)
        .filter_by(channel_snapshot_id=snapshot_id)
        .order_by(BatchRow.number)
        .options(_BATCH_POSTS)
    ).all()
    return tuple(
        PlannedBatch(
            tuple(row.post_ids),
            BatchResult.model_validate(row, from_attributes=True)
            if row.posts
            else None,
            row.error_code,
        )
        for row in saved
    )


class AnalysisStore:
    def __init__(self, store: RunStore):
        self._transaction = store._transaction

    def load_config(self, run_id: UUID) -> AnalysisConfig | None:
        with self._transaction() as session:
            _get_run(session, run_id)
            row = session.get(AnalysisConfigRow, run_id)
            return AnalysisConfig.model_validate(row.config) if row else None

    def load_selection(
        self, run_id: UUID, *, include_progress: bool = False
    ) -> Selection | None:
        with self._transaction() as session:
            row = session.get(SelectionRow, run_id)
            if row is None or (
                row.status != StepStatus.COMPLETED and not include_progress
            ):
                return None
            return Selection.model_validate(row.result) if row.result else None

    def selection_error(self, run_id: UUID) -> str | None:
        with self._transaction() as session:
            return session.scalar(
                select(SelectionRow.error_code).filter_by(run_id=run_id)
            )

    def save_selection(self, run_id: UUID, result: Selection) -> None:
        targets = [_target(choice.target) for choice in result.choices]
        if len(targets) > 5 or len(set(targets)) != len(targets):
            raise StateError("A selection requires at most five distinct targets")
        with self._transaction() as session:
            _running(session, run_id)
            row = _writable(session.get(SelectionRow, run_id))
            seed = session.scalar(
                select(StepRow).filter_by(run_id=run_id, role=StepRole.SEED)
            )
            if not seed or seed.status != StepStatus.COMPLETED:
                raise StateError("Selection requires a completed seed")
            for target in targets:
                session.add(
                    StepRow(
                        run_id=run_id,
                        role=StepRole.SELECTED,
                        target=target,
                        status=StepStatus.PENDING,
                    )
                )
            row.result = result.model_dump(mode="json")
            row.status = StepStatus.COMPLETED
            row.error_code = None

    def fail_selection(
        self, run_id: UUID, code: str, progress: Selection | None = None
    ) -> None:
        with self._transaction() as session:
            _running(session, run_id)
            row = _writable(session.get(SelectionRow, run_id))
            _fail(row, code)
            if progress is not None:
                row.result = progress.model_dump(mode="json")

    def plan_batches(
        self, run_id: UUID, channel_id: int
    ) -> tuple[ChannelSnapshot, tuple[PlannedBatch, ...]]:
        with self._transaction() as session:
            _running(session, run_id)
            source = _snapshot(session, run_id, channel_id)
            snapshot = to_snapshot(source)
            snapshot_id = source.id
            if session.get(ProfileRow, snapshot_id) is None:
                config = session.get(AnalysisConfigRow, run_id)
                if config is None:
                    raise StateError("A collection-only run cannot be analyzed")
                eligible = (
                    p.first_message_id for p in snapshot.posts if post_has_text(p)
                )
                size = min(config.config["batch_size"], len(snapshot.posts) or 1)
                batches = tuple(batched(eligible, size))
                session.add(
                    ProfileRow(
                        channel_snapshot_id=snapshot_id, status=StepStatus.PENDING
                    )
                )
                for number, posts in enumerate(batches):
                    session.add(
                        BatchRow(
                            channel_snapshot_id=snapshot_id,
                            number=number,
                            post_ids=list(posts),
                            status=StepStatus.PENDING,
                        )
                    )
                return snapshot, tuple(PlannedBatch(ids, None, None) for ids in batches)

            return snapshot, _load_batches(session, snapshot_id)

    def load_batches(self, run_id: UUID, channel_id: int) -> tuple[PlannedBatch, ...]:
        with self._transaction() as session:
            return _load_batches(session, _snapshot_id(session, run_id, channel_id))

    def save_batch(
        self,
        run_id: UUID,
        channel_id: int,
        number: int,
        result: BatchResult,
        *,
        partial: bool = False,
    ) -> BatchResult:
        with self._transaction() as session:
            _running(session, run_id)
            key = (_snapshot_id(session, run_id, channel_id), number)
            row = _writable(session.get(BatchRow, key, options=[_BATCH_POSTS]))
            saved = BatchResult.model_validate(row, from_attributes=True)
            posts = {post.post_id: post for post in saved.posts}
            positions = {
                pid: i for i, pid in enumerate(row.post_ids) if pid not in posts
            }
            incoming = {post.post_id: post for post in result.posts}
            unexpected = incoming.keys() - set(row.post_ids)
            if unexpected or len(incoming) != len(result.posts):
                raise StateError("Unexpected or duplicate post in classification")
            for pid in posts.keys() & incoming.keys():
                if posts[pid] != incoming[pid]:
                    raise StateError("Cannot replace a validated classification")
            posts.update(incoming)
            if partial and len(posts) == len(row.post_ids):
                raise StateError("A partial classification must have pending posts")
            if not partial and len(posts) != len(row.post_ids):
                raise StateError(
                    "Classification must cover the planned posts exactly once"
                )
            row.posts.extend(_post_rows(result, positions))
            row.status = StepStatus.PENDING if partial else StepStatus.COMPLETED
            row.error_code = None
            return BatchResult(
                posts=tuple(posts[i] for i in row.post_ids if i in posts)
            )

    def fail_batch(self, run_id: UUID, channel_id: int, number: int, code: str) -> None:
        with self._transaction() as session:
            _running(session, run_id)
            key = (_snapshot_id(session, run_id, channel_id), number)
            _fail(_writable(session.get(BatchRow, key)), code)

    def load_profile(self, run_id: UUID, channel_id: int) -> ChannelProfile | None:
        with self._transaction() as session:
            key = _snapshot_id(session, run_id, channel_id)
            row = session.get(ProfileRow, key)
            if row is None or row.status != StepStatus.COMPLETED:
                return None
            return ChannelProfile.model_validate(row.result)

    def profile_error(self, run_id: UUID, channel_id: int) -> str | None:
        with self._transaction() as session:
            key = _snapshot_id(session, run_id, channel_id)
            return session.scalar(
                select(ProfileRow.error_code).filter_by(channel_snapshot_id=key)
            )

    def save_profile(
        self, run_id: UUID, channel_id: int, profile: ChannelProfile
    ) -> None:
        with self._transaction() as session:
            _running(session, run_id)
            key = _snapshot_id(session, run_id, channel_id)
            row = _writable(session.get(ProfileRow, key))
            unfinished = session.scalar(
                select(BatchRow.number).where(
                    BatchRow.channel_snapshot_id == key,
                    BatchRow.status != StepStatus.COMPLETED,
                )
            )
            if unfinished is not None:
                raise StateError("Cannot profile an incomplete sample")
            row.result = profile.model_dump(mode="json")
            row.status = StepStatus.COMPLETED
            row.error_code = None

    def fail_profile(self, run_id: UUID, channel_id: int, code: str) -> None:
        with self._transaction() as session:
            _running(session, run_id)
            key = _snapshot_id(session, run_id, channel_id)
            _fail(_writable(session.get(ProfileRow, key)), code)
