import re
from collections.abc import Iterable
from datetime import UTC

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


def _media_type(media: types.TypeMessageMedia | None) -> str:
    if media is None or isinstance(
        media, (types.MessageMediaEmpty, types.MessageMediaWebPage)
    ):
        return "none"
    if isinstance(media, types.MessageMediaPhoto):
        return "photo"
    if isinstance(media, types.MessageMediaPoll):
        return "poll"
    if not isinstance(media, types.MessageMediaDocument):
        return "other"

    document = media.document
    if isinstance(document, types.Document):
        attributes = document.attributes
        if any(isinstance(a, types.DocumentAttributeSticker) for a in attributes):
            return "sticker"
        if any(isinstance(a, types.DocumentAttributeAnimated) for a in attributes):
            return "animation"
        for attribute in attributes:
            if isinstance(attribute, types.DocumentAttributeVideo):
                return (
                    "video_note" if attribute.round_message or media.round else "video"
                )
            if isinstance(attribute, types.DocumentAttributeAudio):
                return "voice" if attribute.voice or media.voice else "audio"
    if media.round:
        return "video_note"
    if media.voice:
        return "voice"
    if media.video:
        return "video"
    return "document"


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
    channel = origin.channel_id if isinstance(origin, types.PeerChannel) else None
    original_id = forward.channel_post if forward and channel is not None else None
    original_date = forward.date if forward else None
    message = MessageSnapshot(
        message_id=raw.id,
        published_at=raw.date,
        text=raw.message or None,
        views=raw.views,
        forwards=raw.forwards,
        is_forwarded=forward is not None,
        forward_channel_id=channel,
        forward_message_id=original_id if original_id and original_id > 0 else None,
        forward_published_at=original_date.astimezone(UTC)
        if original_date is not None and original_date.utcoffset() is not None
        else None,
        forward_name=forward.from_name if forward else None,
        entities=_entities(raw.entities),
        media_type=_media_type(raw.media),
        poll=poll,
    )
    return HistoryItem(raw.id, message, raw.grouped_id)
