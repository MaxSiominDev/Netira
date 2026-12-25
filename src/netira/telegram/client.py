from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

from telethon import TelegramClient, errors, functions, types
from telethon.tl.tlobject import TLRequest

from netira.config import Settings
from netira.domain import Attempt, ChannelSnapshot
from netira.domain.candidate import is_handle

from .auth import Prompt, authenticate, session_path
from .errors import AuthenticationError, CollectionError
from .executor import TelegramRequestExecutor
from .mapping import history_item
from .reader import HistoryPage


def _public_channel(chats: Iterable[types.TypeChat], channel_id: int) -> types.Channel:
    chat = next(
        (
            chat
            for chat in chats
            if chat.id == channel_id and isinstance(chat, types.Channel)
        ),
        None,
    )
    if chat is None or not chat.broadcast or chat.megagroup or chat.gigagroup:
        raise CollectionError("NOT_PUBLIC_BROADCAST")
    if not chat.username and not any(alias.active for alias in chat.usernames or ()):
        raise CollectionError("CHANNEL_PRIVATE")
    if chat.min or chat.access_hash is None:
        raise CollectionError("CHANNEL_UNAVAILABLE")
    return chat


class TelethonReader:
    def __init__(self, client: TelegramClient, executor: TelegramRequestExecutor):
        self._client = client
        self._executor = executor
        self._peers: dict[int, types.InputPeerChannel] = {}

    async def _request(self, attempt: Attempt, request: TLRequest) -> Any:
        async def send() -> Any:
            if not self._client.is_connected():
                await self._client.connect()
            return await self._client(request)

        try:
            response = await self._executor.execute(
                attempt, type(request).__name__, send
            )
        except (errors.UnauthorizedError, errors.AuthKeyError, errors.AuthKeyNotFound):
            raise AuthenticationError(
                "Telegram session is no longer authorized"
            ) from None
        except (
            errors.UsernameNotOccupiedError,
            errors.UsernameInvalidError,
            errors.ChannelInvalidError,
        ):
            raise CollectionError("CHANNEL_NOT_FOUND") from None
        except errors.ChannelPrivateError:
            raise CollectionError("CHANNEL_PRIVATE") from None
        except errors.RPCError:
            raise CollectionError("TELEGRAM_RPC_ERROR") from None
        # A resumed step needs the access hash even if the process dies before disconnect.
        self._client.session.save()
        return response

    async def resolve_channel(self, attempt: Attempt, target: str | int) -> int:
        if isinstance(target, str):
            if not is_handle(target):
                raise CollectionError("INVALID_USERNAME")
            result = await self._request(
                attempt, functions.contacts.ResolveUsernameRequest(target)
            )
            if not isinstance(result.peer, types.PeerChannel):
                raise CollectionError("NOT_PUBLIC_BROADCAST")
            channel_id: int = result.peer.channel_id
        else:
            if type(target) is not int or target <= 0:
                raise CollectionError("INVALID_CHANNEL_ID")
            channel_id = target
            # Query the local session only. Client.get_input_entity can issue additional RPCs.
            try:
                peer = self._client.session.get_input_entity(
                    types.PeerChannel(channel_id)
                )
            except ValueError:
                raise CollectionError("CHANNEL_UNAVAILABLE") from None
            if (
                not isinstance(peer, types.InputPeerChannel)
                or peer.channel_id != channel_id
            ):
                raise CollectionError("CHANNEL_UNAVAILABLE")
            result = await self._request(
                attempt,
                functions.channels.GetChannelsRequest(
                    [types.InputChannel(channel_id, peer.access_hash)]
                ),
            )
        channel = _public_channel(result.chats, channel_id)
        self._peers[channel_id] = types.InputPeerChannel(
            channel_id, channel.access_hash
        )
        return channel_id

    async def get_channel_details(
        self, attempt: Attempt, channel_id: int
    ) -> ChannelSnapshot:
        result = await self._request(
            attempt, functions.channels.GetFullChannelRequest(self._peers[channel_id])
        )
        if result.full_chat.id != channel_id:
            raise CollectionError("CHANNEL_ID_MISMATCH")
        channel = _public_channel(result.chats, channel_id)
        username = channel.username or next(
            alias.username for alias in channel.usernames if alias.active
        )
        return ChannelSnapshot(
            channel_id=channel_id,
            title=channel.title,
            username=username,
            description=result.full_chat.about,
            subscribers=result.full_chat.participants_count,
            observed_at=datetime.now(UTC),
        )

    async def get_history(
        self, attempt: Attempt, channel_id: int, offset_id: int
    ) -> HistoryPage:
        result = await self._request(
            attempt,
            functions.messages.GetHistoryRequest(
                peer=self._peers[channel_id],
                offset_id=offset_id,
                offset_date=None,
                add_offset=0,
                limit=100,
                max_id=0,
                min_id=0,
                hash=0,
            ),
        )
        if isinstance(result, types.messages.MessagesNotModified):
            raise CollectionError("UNEXPECTED_HISTORY_RESPONSE")
        return HistoryPage(
            tuple(history_item(message) for message in result.messages),
            complete=isinstance(result, types.messages.Messages),
        )


@asynccontextmanager
async def open_telegram_reader(
    settings: Settings,
    executor: TelegramRequestExecutor,
    *,
    prompt: Prompt | None = None,
) -> AsyncIterator[TelethonReader]:
    api_id, api_hash = settings.telegram_credentials()
    client = TelegramClient(
        str(session_path(settings.data_dir)),
        api_id,
        api_hash,
        request_retries=0,
        connection_retries=0,
        raise_last_call_error=True,
        flood_sleep_threshold=0,
        auto_reconnect=False,
        receive_updates=False,
    )
    try:
        await client.connect()
        await authenticate(client, prompt)
        yield TelethonReader(client, executor)
    finally:
        await client.disconnect()
