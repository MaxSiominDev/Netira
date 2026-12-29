from datetime import UTC, datetime, timedelta, timezone

import pytest
from telethon import types

from netira.domain import MessageEntity
from netira.telegram.errors import CollectionError
from netira.telegram.mapping import history_item

NOW = datetime(2026, 12, 1, tzinfo=UTC)
PEER = types.PeerChannel(37)


def test_maps_entities_forward_source_and_raw_counters() -> None:
    original = datetime(2026, 12, 1, 2, 45, tzinfo=timezone(timedelta(hours=3)))
    message = types.Message(
        id=19,
        peer_id=PEER,
        date=NOW,
        message="📣 news @press",
        grouped_id=12,
        views=0,
        entities=[
            types.MessageEntityTextUrl(3, 4, "https://t.me/news"),
            types.MessageEntityMention(8, 6),
        ],
        fwd_from=types.MessageFwdHeader(
            date=original, from_id=types.PeerChannel(45), channel_post=7
        ),
    )

    item = history_item(message)

    assert item.grouped_id == 12
    assert item.message is not None
    assert item.message.text == "📣 news @press"
    assert item.message.entities == (
        MessageEntity("text_url", 3, 4, "https://t.me/news"),
        MessageEntity("mention", 8, 6),
    )
    assert item.message.views == 0
    assert item.message.forwards is None
    assert item.message.is_forwarded
    assert item.message.forward_channel_id == 45
    assert item.message.forward_message_id == 7
    assert item.message.forward_published_at == NOW - timedelta(minutes=15)
    assert item.message.forward_published_at.tzinfo == UTC
    assert item.message.published_at == NOW


def test_poll_preserves_text_and_entities_per_option() -> None:
    poll = types.Poll(
        id=333,
        question=types.TextWithEntities(
            "Read @press?", [types.MessageEntityMention(5, 6)]
        ),
        answers=[
            types.PollAnswer(types.TextWithEntities("Yes", []), b"1"),
            types.PollAnswer(
                types.TextWithEntities("t.me/other", [types.MessageEntityUrl(0, 10)]),
                b"2",
            ),
        ],
        hash=0,
    )
    message = types.Message(
        id=18,
        peer_id=PEER,
        date=NOW,
        media=types.MessageMediaPoll(poll, types.PollResults()),
    )

    snapshot = history_item(message).message

    assert snapshot is not None and snapshot.poll is not None
    assert snapshot.media_type == "poll"
    assert snapshot.text is None
    assert snapshot.poll.question.text == "Read @press?"
    assert snapshot.poll.question.entities == (MessageEntity("mention", 5, 6),)
    assert [option.text for option in snapshot.poll.answers] == ["Yes", "t.me/other"]
    assert snapshot.poll.answers[1].entities == (MessageEntity("url", 0, 10),)


def test_hidden_source_is_not_guessed_from_a_forward_name() -> None:
    message = types.Message(
        id=13,
        peer_id=PEER,
        date=NOW,
        message="",
        fwd_from=types.MessageFwdHeader(date=NOW, from_name="Press"),
    )

    snapshot = history_item(message).message

    assert snapshot is not None and snapshot.is_forwarded
    assert snapshot.forward_channel_id is None
    assert snapshot.forward_name == "Press"
    assert snapshot.forward_published_at == NOW
    assert snapshot.forward_message_id is None


@pytest.mark.parametrize(
    "header",
    [
        types.MessageFwdHeader(date=None, from_id=types.PeerChannel(45)),
        types.MessageFwdHeader(
            date=NOW.replace(tzinfo=None), from_id=types.PeerChannel(45), channel_post=0
        ),
        types.MessageFwdHeader(date=None, from_id=types.PeerUser(45), channel_post=7),
        types.MessageFwdHeader(date=None, saved_from_msg_id=7, saved_date=NOW),
    ],
)
def test_missing_forward_details_stay_unknown(header: types.MessageFwdHeader) -> None:
    raw = types.Message(id=14, peer_id=PEER, date=NOW, fwd_from=header)
    snapshot = history_item(raw).message
    assert snapshot is not None and snapshot.is_forwarded
    assert snapshot.forward_message_id is None
    assert snapshot.forward_published_at is None


def test_skip_service_events_and_deleted_messages_but_keep_their_ids() -> None:
    service = types.MessageService(
        id=8, peer_id=PEER, date=NOW, action=types.MessageActionPinMessage()
    )
    empty = types.MessageEmpty(id=7, peer_id=PEER)
    for message in (service, empty):
        item = history_item(message)
        assert item.message_id == message.id
        assert item.message is None


def test_missing_publication_timestamp_is_not_an_empty_post() -> None:
    with pytest.raises(CollectionError):
        history_item(types.Message(id=7, peer_id=PEER))


def document(*attributes: types.TypeDocumentAttribute) -> types.MessageMediaDocument:
    raw = types.Document(
        1, 0, b"", NOW, "application/octet-stream", 1, 1, list(attributes)
    )
    return types.MessageMediaDocument(document=raw)


@pytest.mark.parametrize(
    ("media", "expected"),
    [
        (None, "none"),
        (types.MessageMediaEmpty(), "none"),
        (types.MessageMediaWebPage(types.WebPageEmpty(1)), "none"),
        (types.MessageMediaPhoto(), "photo"),
        (types.MessageMediaDice(1, "dice"), "other"),
        (types.MessageMediaDocument(video=True), "video"),
        (types.MessageMediaDocument(voice=True), "voice"),
        (types.MessageMediaDocument(round=True, video=True), "video_note"),
        (document(), "document"),
        (document(types.DocumentAttributeAudio(5)), "audio"),
        (document(types.DocumentAttributeAudio(5, voice=True)), "voice"),
        (document(types.DocumentAttributeVideo(1, 1, 1)), "video"),
        (
            document(types.DocumentAttributeVideo(1, 1, 1, round_message=True)),
            "video_note",
        ),
        (
            document(
                types.DocumentAttributeVideo(1, 1, 1), types.DocumentAttributeAnimated()
            ),
            "animation",
        ),
        (
            document(
                types.DocumentAttributeVideo(1, 1, 1),
                types.DocumentAttributeSticker("", types.InputStickerSetEmpty()),
            ),
            "sticker",
        ),
    ],
)
def test_attachment_metadata(
    media: types.TypeMessageMedia | None, expected: str
) -> None:
    raw = types.Message(id=7, peer_id=PEER, date=NOW, media=media)
    message = history_item(raw).message
    assert message is not None
    assert message.media_type == expected
