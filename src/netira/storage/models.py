from datetime import UTC, datetime
from typing import Any, ClassVar
from uuid import UUID

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    TypeDecorator,
    UniqueConstraint,
)
from sqlalchemy.engine import Dialect
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from netira.domain import RunStatus, StepRole, StepStatus


class UTCDateTime(TypeDecorator[datetime]):
    impl = DateTime
    cache_ok = True

    def process_bind_param(
        self, value: datetime | None, dialect: Dialect
    ) -> datetime | None:
        if value is None:
            return None
        if value.utcoffset() is None:
            raise ValueError("A timestamp requires a timezone")
        return value.astimezone(UTC).replace(tzinfo=None)

    def process_result_value(
        self, value: datetime | None, dialect: Dialect
    ) -> datetime | None:
        return value.replace(tzinfo=UTC) if value is not None else None


class Base(DeclarativeBase):
    type_annotation_map: ClassVar = {datetime: UTCDateTime}


class RunRow(Base):
    __tablename__ = "runs"
    __table_args__ = (
        CheckConstraint("post_limit > 0"),
        CheckConstraint("telegram_request_limit > 0"),
        CheckConstraint("telegram_requests_used BETWEEN 0 AND telegram_request_limit"),
        CheckConstraint("llm_request_limit > 0"),
        CheckConstraint("llm_requests_used BETWEEN 0 AND llm_request_limit"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    seed_input: Mapped[str]
    post_limit: Mapped[int]
    status: Mapped[RunStatus]
    created_at: Mapped[datetime]
    telegram_request_limit: Mapped[int] = mapped_column(server_default="60")
    telegram_requests_used: Mapped[int] = mapped_column(server_default="0")
    llm_request_limit: Mapped[int] = mapped_column(server_default="40")
    llm_requests_used: Mapped[int] = mapped_column(server_default="0")


class TelegramCooldownRow(Base):
    __tablename__ = "telegram_cooldowns"

    session_id: Mapped[str] = mapped_column(primary_key=True)
    method: Mapped[str] = mapped_column(primary_key=True)
    retry_after_utc: Mapped[datetime]


class ChannelRow(Base):
    __tablename__ = "channels"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=False)


class StepRow(Base):
    __tablename__ = "run_steps"
    __table_args__ = (
        UniqueConstraint("run_id", "role", "target"),
        CheckConstraint("attempt_count >= 0"),
        CheckConstraint("status != 'COMPLETED' OR resolved_channel_id IS NOT NULL"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[UUID] = mapped_column(ForeignKey("runs.id"))
    role: Mapped[StepRole]
    target: Mapped[str]
    resolved_channel_id: Mapped[int | None] = mapped_column(ForeignKey("channels.id"))
    status: Mapped[StepStatus]
    attempt_count: Mapped[int] = mapped_column(default=0)
    started_at: Mapped[datetime | None]
    finished_at: Mapped[datetime | None]
    error_code: Mapped[str | None]
    retry_after_utc: Mapped[datetime | None]


class SnapshotRow(Base):
    __tablename__ = "channel_snapshots"
    __table_args__ = (UniqueConstraint("run_id", "channel_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[UUID] = mapped_column(ForeignKey("runs.id"))
    channel_id: Mapped[int] = mapped_column(ForeignKey("channels.id"))
    observed_at: Mapped[datetime]
    title: Mapped[str]
    username: Mapped[str | None]
    description: Mapped[str | None]
    subscribers: Mapped[int | None]
    posts: Mapped[list["PostRow"]] = relationship(order_by=lambda: PostRow.position)


class PostRow(Base):
    __tablename__ = "post_snapshots"
    __table_args__ = (UniqueConstraint("channel_snapshot_id", "grouped_id"),)

    channel_snapshot_id: Mapped[int] = mapped_column(
        ForeignKey("channel_snapshots.id"), primary_key=True
    )
    first_message_id: Mapped[int] = mapped_column(primary_key=True)
    position: Mapped[int]
    grouped_id: Mapped[int | None]
    messages: Mapped[list["MessageRow"]] = relationship(
        order_by=lambda: MessageRow.position
    )


class MessageRow(Base):
    __tablename__ = "message_snapshots"
    __table_args__ = (
        ForeignKeyConstraint(
            ["channel_snapshot_id", "first_message_id"],
            ["post_snapshots.channel_snapshot_id", "post_snapshots.first_message_id"],
        ),
    )

    channel_snapshot_id: Mapped[int] = mapped_column(primary_key=True)
    message_id: Mapped[int] = mapped_column(primary_key=True)
    first_message_id: Mapped[int]
    position: Mapped[int]
    published_at: Mapped[datetime]
    text: Mapped[str | None]
    views: Mapped[int | None]
    forwards: Mapped[int | None]
    is_forwarded: Mapped[bool]
    forward_channel_id: Mapped[int | None]
    forward_message_id: Mapped[int | None]
    forward_published_at: Mapped[datetime | None]
    forward_name: Mapped[str | None]
    entities: Mapped[list[dict[str, Any]]] = mapped_column(JSON)
    poll: Mapped[dict[str, Any] | None] = mapped_column(JSON(none_as_null=True))
    media_type: Mapped[str | None]


class AnalysisConfigRow(Base):
    __tablename__ = "analysis_configs"

    run_id: Mapped[UUID] = mapped_column(ForeignKey("runs.id"), primary_key=True)
    config: Mapped[dict[str, Any]] = mapped_column(JSON)


class SelectionRow(Base):
    __tablename__ = "channel_selections"

    run_id: Mapped[UUID] = mapped_column(ForeignKey("runs.id"), primary_key=True)
    status: Mapped[StepStatus]
    error_code: Mapped[str | None]
    result: Mapped[dict[str, Any] | None] = mapped_column(JSON(none_as_null=True))


class ProfileRow(Base):
    __tablename__ = "channel_profiles"

    channel_snapshot_id: Mapped[int] = mapped_column(
        ForeignKey("channel_snapshots.id"), primary_key=True
    )
    status: Mapped[StepStatus]
    error_code: Mapped[str | None]
    result: Mapped[dict[str, Any] | None] = mapped_column(JSON(none_as_null=True))


class BatchRow(Base):
    __tablename__ = "classification_batches"

    channel_snapshot_id: Mapped[int] = mapped_column(
        ForeignKey("channel_snapshots.id"), primary_key=True
    )
    number: Mapped[int] = mapped_column(primary_key=True)
    post_ids: Mapped[list[int]] = mapped_column(JSON)
    status: Mapped[StepStatus]
    error_code: Mapped[str | None]
    posts: Mapped[list["ClassificationRow"]] = relationship(
        order_by=lambda: ClassificationRow.position
    )


class ClassificationRow(Base):
    __tablename__ = "post_classifications"
    __table_args__ = (
        ForeignKeyConstraint(
            ["channel_snapshot_id", "first_message_id"],
            ["post_snapshots.channel_snapshot_id", "post_snapshots.first_message_id"],
        ),
        ForeignKeyConstraint(
            ["channel_snapshot_id", "batch_number"],
            [
                "classification_batches.channel_snapshot_id",
                "classification_batches.number",
            ],
        ),
    )

    channel_snapshot_id: Mapped[int] = mapped_column(primary_key=True)
    post_id: Mapped[int] = mapped_column("first_message_id", primary_key=True)
    batch_number: Mapped[int]
    position: Mapped[int]
    findings: Mapped[list["FindingRow"]] = relationship(order_by=lambda: FindingRow.id)


class FindingRow(Base):
    __tablename__ = "post_findings"
    __table_args__ = (
        ForeignKeyConstraint(
            ["channel_snapshot_id", "first_message_id"],
            [
                "post_classifications.channel_snapshot_id",
                "post_classifications.first_message_id",
            ],
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    channel_snapshot_id: Mapped[int]
    first_message_id: Mapped[int]
    category_id: Mapped[str]
    stance: Mapped[str | None]
    rationale: Mapped[str]
    evidence: Mapped[list["EvidenceRow"]] = relationship(
        order_by=lambda: EvidenceRow.id
    )


class EvidenceRow(Base):
    __tablename__ = "finding_evidence"

    id: Mapped[int] = mapped_column(primary_key=True)
    finding_id: Mapped[int] = mapped_column(ForeignKey("post_findings.id"))
    source_id: Mapped[str]
    quote: Mapped[str]
    language: Mapped[str]
    translation: Mapped[str | None]


class SynthesisRow(Base):
    __tablename__ = "report_synthesis"

    run_id: Mapped[UUID] = mapped_column(ForeignKey("runs.id"), primary_key=True)
    input_hash: Mapped[str]
    status: Mapped[StepStatus]
    error_code: Mapped[str | None]
    observations: Mapped[list[dict[str, Any]] | None] = mapped_column(
        JSON(none_as_null=True)
    )
    bindings: Mapped[dict[str, Any]] = mapped_column(JSON)


class TranslationRow(Base):
    __tablename__ = "report_translations"

    run_id: Mapped[UUID] = mapped_column(ForeignKey("runs.id"), primary_key=True)
    language: Mapped[str] = mapped_column(primary_key=True)
    input_hash: Mapped[str] = mapped_column(primary_key=True)
    fields: Mapped[dict[str, str]] = mapped_column(JSON)
