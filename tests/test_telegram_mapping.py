from datetime import UTC, datetime

import pytest
from telethon import types

from netira.domain import MessageEntity
from netira.telegram.errors import CollectionError
from netira.telegram.mapping import history_item

NOW = datetime(2026, 12, 1, tzinfo=UTC)
PEER = types.PeerChannel(37)


def test_maps_entities_forward_source_and_raw_counters() -> None:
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
        fwd_from=types.MessageFwdHeader(date=NOW, from_id=types.PeerChannel(45)),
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
