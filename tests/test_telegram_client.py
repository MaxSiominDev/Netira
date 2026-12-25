import asyncio
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import SecretStr
from telethon import TelegramClient, errors, functions, types
from telethon.network.mtprotosender import MTProtoSender

from netira.config import Settings
from netira.domain import Attempt
from netira.storage import open_store
from netira.telegram.client import TelethonReader, open_telegram_reader
from netira.telegram.errors import AuthenticationError, CollectionError
from netira.telegram.executor import TelegramRequestExecutor

ATTEMPT = Attempt(1, 1)
NOW = datetime(2026, 12, 2, tzinfo=UTC)


def channel() -> types.Channel:
    return types.Channel(
        id=47,
        title="News",
        photo=types.ChatPhotoEmpty(),
        date=NOW,
        broadcast=True,
        username="newsroom",
        access_hash=100,
    )


def reader(client: AsyncMock) -> TelethonReader:
    executor = MagicMock(spec=TelegramRequestExecutor)

    async def dispatch(
        step: Attempt, method: str, send: Callable[[], Awaitable[object]]
    ) -> object:
        assert step == ATTEMPT
        assert method.endswith("Request")
        return await send()

    executor.execute.side_effect = dispatch
    return TelethonReader(client, executor)


def test_only_budgeted_rpcs_reach_the_transport_even_after_reopen(
    tmp_path: Path,
) -> None:
    target = channel()
    peer = types.PeerChannel(target.id)
    settings = Settings(
        data_dir=tmp_path, telegram_api_id=1, telegram_api_hash=SecretStr("fake")
    )
    full = types.ChannelFull(
        id=target.id,
        about="Daily news",
        read_inbox_max_id=0,
        read_outbox_max_id=0,
        unread_count=0,
        chat_photo=types.PhotoEmpty(1),
        notify_settings=types.PeerNotifySettings(),
        bot_info=[],
        pts=1,
    )
    page = types.messages.ChannelMessages(
        pts=1,
        count=2,
        messages=[
            types.Message(19, peer, date=NOW, message="Story"),
            types.MessageService(
                18, peer, date=NOW, action=types.MessageActionPinMessage()
            ),
        ],
        topics=[],
        chats=[target],
        users=[],
    )
    send = AsyncMock(
        side_effect=[
            types.contacts.ResolvedPeer(peer, [target], []),
            types.messages.ChatFull(full, [target], []),
            page,
            types.messages.Chats([target]),
        ]
    )

    async def collect() -> None:
        with open_store(tmp_path) as store:
            run = store.create_run("@newsroom", telegram_request_limit=4)
            attempt = store.start_step(run.seed_step_id)
            executor = TelegramRequestExecutor(store)
            async with open_telegram_reader(settings, executor) as adapter:
                resolved = await adapter.resolve_channel(attempt, "newsroom")
                assert resolved == 47
                info = await adapter.get_channel_details(attempt, resolved)
                assert info.title == "News" and info.description == "Daily news"
                assert info.subscribers is None
                history = await adapter.get_history(attempt, resolved, offset_id=20)
                assert [item.message_id for item in history.items] == [19, 18]
                assert history.items[1].message is None
                assert not history.complete

            async with open_telegram_reader(settings, executor) as reopened:
                assert await reopened.resolve_channel(attempt, 47) == 47
            assert store.get_run(run.id).telegram_requests_used == 4

    with (
        patch.object(TelegramClient, "connect", AsyncMock()),
        patch.object(TelegramClient, "is_connected", return_value=True),
        patch.object(
            TelegramClient, "get_me", AsyncMock(return_value=types.User(id=1))
        ),
        patch.object(MTProtoSender, "send", send),
    ):
        asyncio.run(collect())

    resolution, metadata, history, lookup = [
        call.args[0].query for call in send.await_args_list
    ]
    assert isinstance(resolution, functions.contacts.ResolveUsernameRequest)
    assert resolution.username == "newsroom"
    assert isinstance(metadata, functions.channels.GetFullChannelRequest)
    assert metadata.channel.access_hash == 100
    assert isinstance(history, functions.messages.GetHistoryRequest)
    assert history.peer.channel_id == 47
    assert history.limit == 100 and history.offset_id == 20
    assert isinstance(lookup, functions.channels.GetChannelsRequest)
    assert lookup.id[0].access_hash == 100


def test_numeric_resolution_uses_session_hash_and_rechecks_public_status() -> None:
    client = AsyncMock()
    client.is_connected = MagicMock(return_value=False)
    client.session = MagicMock()
    client.session.get_input_entity.return_value = types.InputPeerChannel(47, 100)
    client.return_value = SimpleNamespace(chats=[channel()])

    assert asyncio.run(reader(client).resolve_channel(ATTEMPT, 47)) == 47
    client.connect.assert_awaited_once()
    assert client.await_args is not None
    request = client.await_args.args[0]
    assert isinstance(request, functions.channels.GetChannelsRequest)
    assert request.id[0].access_hash == 100


def test_uncached_numeric_target_is_not_resolved_by_guessing_a_handle() -> None:
    client = AsyncMock()
    client.session = MagicMock()
    client.session.get_input_entity.side_effect = ValueError()
    with pytest.raises(CollectionError):
        asyncio.run(reader(client).resolve_channel(ATTEMPT, 47))
    client.assert_not_called()


@pytest.mark.parametrize("kind", ["user", "private", "group", "other_channel"])
def test_rejects_nonbroadcast_or_unverified_target(kind: str) -> None:
    target = channel()
    peer = types.PeerChannel(47)
    if kind == "user":
        peer = types.PeerUser(47)
    elif kind == "group":
        target.megagroup = True
        target.broadcast = False
    elif kind == "private":
        target.username = None
    else:
        peer = types.PeerChannel(90)
    client = AsyncMock()
    client.is_connected = MagicMock(return_value=True)
    client.session = MagicMock()
    client.return_value = SimpleNamespace(peer=peer, chats=[target])
    with pytest.raises(CollectionError):
        asyncio.run(reader(client).resolve_channel(ATTEMPT, "newsroom"))


def test_unauthorized_session_is_distinct_from_an_invalid_channel() -> None:
    client = AsyncMock(side_effect=errors.AuthKeyUnregisteredError(request=None))
    client.is_connected = MagicMock(return_value=True)
    with pytest.raises(AuthenticationError):
        asyncio.run(reader(client).resolve_channel(ATTEMPT, "newsroom"))


def test_missing_handle_does_not_leak_rpc_details() -> None:
    client = AsyncMock(side_effect=errors.UsernameNotOccupiedError(request=None))
    client.is_connected = MagicMock(return_value=True)
    with pytest.raises(CollectionError, match="CHANNEL_NOT_FOUND"):
        asyncio.run(reader(client).resolve_channel(ATTEMPT, "unknown"))


def test_complete_history_response_reports_end_without_extra_lookup() -> None:
    target = channel()
    peer = types.PeerChannel(target.id)
    client = AsyncMock()
    client.is_connected = MagicMock(return_value=True)
    client.session = MagicMock()
    client.side_effect = [
        types.contacts.ResolvedPeer(peer, [target], []),
        types.messages.Messages(
            messages=[types.Message(50, peer, date=NOW, message="Only post")],
            topics=[],
            chats=[target],
            users=[],
        ),
    ]
    adapter = reader(client)

    async def read() -> None:
        resolved = await adapter.resolve_channel(ATTEMPT, "newsroom")
        page = await adapter.get_history(ATTEMPT, resolved, 0)
        assert page.complete

    asyncio.run(read())
