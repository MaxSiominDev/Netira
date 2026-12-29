from dataclasses import asdict
from typing import Any
from uuid import UUID

from netira.domain import (
    ChannelSnapshot,
    MessageEntity,
    MessageSnapshot,
    PollSnapshot,
    PollText,
    PostSnapshot,
    Run,
    RunStep,
)

from .models import MessageRow, PostRow, RunRow, SnapshotRow, StepRow


def to_run(row: RunRow, seed_step_id: int) -> Run:
    return Run(
        id=row.id,
        seed=row.seed_input,
        seed_step_id=seed_step_id,
        post_limit=row.post_limit,
        status=row.status,
        created_at=row.created_at,
        telegram_request_limit=row.telegram_request_limit,
        telegram_requests_used=row.telegram_requests_used,
        llm_request_limit=row.llm_request_limit,
        llm_requests_used=row.llm_requests_used,
    )


def to_step(row: StepRow) -> RunStep:
    return RunStep(
        id=row.id,
        run_id=row.run_id,
        role=row.role,
        target=row.target,
        resolved_channel_id=row.resolved_channel_id,
        status=row.status,
        attempt_count=row.attempt_count,
        started_at=row.started_at,
        finished_at=row.finished_at,
        error_code=row.error_code,
        retry_after_utc=row.retry_after_utc,
    )


def snapshot_row(run_id: UUID, snapshot: ChannelSnapshot) -> SnapshotRow:
    return SnapshotRow(
        run_id=run_id,
        channel_id=snapshot.channel_id,
        observed_at=snapshot.observed_at,
        title=snapshot.title,
        username=snapshot.username,
        description=snapshot.description,
        subscribers=snapshot.subscribers,
        posts=[
            PostRow(
                first_message_id=post.first_message_id,
                grouped_id=post.grouped_id,
                position=index,
                messages=[
                    _message_row(message, position)
                    for position, message in enumerate(post.messages)
                ],
            )
            for index, post in enumerate(snapshot.posts)
        ],
    )


def _message_row(message: MessageSnapshot, position: int) -> MessageRow:
    return MessageRow(
        position=position,
        message_id=message.message_id,
        published_at=message.published_at,
        text=message.text,
        views=message.views,
        forwards=message.forwards,
        is_forwarded=message.is_forwarded,
        forward_channel_id=message.forward_channel_id,
        forward_message_id=message.forward_message_id,
        forward_published_at=message.forward_published_at,
        forward_name=message.forward_name,
        entities=[asdict(entity) for entity in message.entities],
        media_type=message.media_type,
        poll=asdict(message.poll) if message.poll is not None else None,
    )


def to_snapshot(row: SnapshotRow) -> ChannelSnapshot:
    return ChannelSnapshot(
        channel_id=row.channel_id,
        observed_at=row.observed_at,
        title=row.title,
        username=row.username,
        description=row.description,
        subscribers=row.subscribers,
        posts=tuple(
            PostSnapshot(
                grouped_id=post.grouped_id,
                messages=tuple(_to_message(message) for message in post.messages),
            )
            for post in row.posts
        ),
    )


def _poll_text(data: dict[str, Any]) -> PollText:
    return PollText(
        text=data["text"],
        entities=tuple(MessageEntity(**entity) for entity in data["entities"]),
    )


def _to_message(row: MessageRow) -> MessageSnapshot:
    poll = None
    if row.poll is not None:
        poll = PollSnapshot(
            question=_poll_text(row.poll["question"]),
            answers=tuple(_poll_text(answer) for answer in row.poll["answers"]),
        )
    return MessageSnapshot(
        message_id=row.message_id,
        published_at=row.published_at,
        text=row.text,
        views=row.views,
        forwards=row.forwards,
        is_forwarded=row.is_forwarded,
        forward_channel_id=row.forward_channel_id,
        forward_message_id=row.forward_message_id,
        forward_published_at=row.forward_published_at,
        forward_name=row.forward_name,
        entities=tuple(MessageEntity(**entity) for entity in row.entities),
        media_type=row.media_type,
        poll=poll,
    )
