import re
from collections.abc import Iterable

from telethon import types

from netira.domain.post import MessageEntity, MessageSnapshot, PollSnapshot, PollText

from .errors import CollectionError
from .reader import HistoryItem


def _entities(
    raw: Iterable[types.TypeMessageEntity] | None,
) -> tuple[MessageEntity, ...]:
    entities = []
    for entity in raw or ():
        name = type(entity).__name__.removeprefix("MessageEntity")
        kind = re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()
        url = entity.url if isinstance(entity, types.MessageEntityTextUrl) else None
        entities.append(MessageEntity(kind, entity.offset, entity.length, url))
    return tuple(entities)


def _poll_text(value: types.TextWithEntities) -> PollText:
    return PollText(value.text, _entities(value.entities))


def history_item(raw: types.TypeMessage) -> HistoryItem:
    if (
        isinstance(raw, (types.MessageEmpty, types.MessageService))
        or raw.action is not None
    ):
        return HistoryItem(raw.id)
    if raw.date is None:
        raise CollectionError("MISSING_MESSAGE_DATE")

    poll = None
    if isinstance(raw.media, types.MessageMediaPoll):
        source = raw.media.poll
        poll = PollSnapshot(
            question=_poll_text(source.question),
            answers=tuple(_poll_text(answer.text) for answer in source.answers),
        )
    forward = raw.fwd_from
    origin = forward.from_id if forward else None
    message = MessageSnapshot(
        message_id=raw.id,
        published_at=raw.date,
        text=raw.message or None,
        views=raw.views,
        forwards=raw.forwards,
        is_forwarded=forward is not None,
        forward_channel_id=origin.channel_id
        if isinstance(origin, types.PeerChannel)
        else None,
        forward_name=forward.from_name if forward else None,
        entities=_entities(raw.entities),
        poll=poll,
    )
    return HistoryItem(raw.id, message, raw.grouped_id)
