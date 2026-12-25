import asyncio
import os
import stat
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, Mock, call, patch

import pytest
from pydantic import SecretStr
from telethon import errors

from netira.config import Settings
from netira.telegram.auth import authenticate, session_path
from netira.telegram.client import open_telegram_reader
from netira.telegram.errors import AuthenticationError
from netira.telegram.executor import TelegramRequestExecutor


def login_client() -> AsyncMock:
    client = AsyncMock()
    client.get_me.return_value = None
    client.send_code_request.return_value.phone_code_hash = "pending"
    return client


def test_reuse_authorized_session_without_prompts() -> None:
    client = login_client()
    client.get_me.return_value = Mock(bot=False)
    prompt = Mock()
    asyncio.run(authenticate(client, prompt))
    prompt.assert_not_called()
    client.send_code_request.assert_not_awaited()


def test_no_terminal_fails_before_requesting_a_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = login_client()
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    with pytest.raises(AuthenticationError, match="terminal"):
        asyncio.run(authenticate(client))
    client.send_code_request.assert_not_called()


@pytest.mark.parametrize("phone", ["", "abc", "+123:token"])
def test_invalid_phone_does_not_request_a_code(phone: str) -> None:
    client = login_client()
    with pytest.raises(AuthenticationError):
        asyncio.run(authenticate(client, Mock(return_value=phone)))
    client.send_code_request.assert_not_called()


@pytest.mark.parametrize("challenge", [None, Mock(phone_code_hash="")])
def test_missing_challenge_stops_login_before_code_prompt(challenge: object) -> None:
    client = login_client()
    client.send_code_request.return_value = challenge
    prompt = Mock(return_value="+10000000000")
    with pytest.raises(AuthenticationError):
        asyncio.run(authenticate(client, prompt))
    client.send_code_request.assert_awaited_once()
    prompt.assert_called_once()
    client.sign_in.assert_not_called()


def test_code_retry_reuses_hash_then_requests_second_factor() -> None:
    client = login_client()
    client.sign_in.side_effect = [
        errors.PhoneCodeInvalidError(request=None),
        errors.SessionPasswordNeededError(request=None),
        Mock(bot=False),
    ]
    prompt = Mock(side_effect=["+10000000000", "123", "456", " pass "])
    asyncio.run(authenticate(client, prompt))

    client.send_code_request.assert_awaited_once_with("+10000000000")
    assert client.sign_in.await_args_list == [
        call(phone="+10000000000", code="123", phone_code_hash="pending"),
        call(phone="+10000000000", code="456", phone_code_hash="pending"),
        call(password=" pass "),
    ]


def test_retry_code_request_after_sdk_switches_data_centers() -> None:
    client = login_client()
    client.send_code_request.side_effect = [
        errors.PhoneMigrateError(request=None, capture=1),
        Mock(phone_code_hash="dc1"),
    ]
    asyncio.run(authenticate(client, Mock(side_effect=["+10000000000", "456"])))
    client.sign_in.assert_awaited_once_with(
        phone="+10000000000", code="456", phone_code_hash="dc1"
    )


@pytest.mark.parametrize(
    "error", [EOFError(), errors.PhoneCodeExpiredError(request=None)]
)
def test_interrupted_or_expired_login_sends_no_second_code(error: Exception) -> None:
    client = login_client()
    client.sign_in.side_effect = error
    with pytest.raises(AuthenticationError):
        asyncio.run(authenticate(client, Mock(side_effect=["+10000000000", "01234"])))
    client.send_code_request.assert_awaited_once()


def test_network_error_does_not_trigger_a_login() -> None:
    client = login_client()
    client.get_me.side_effect = ConnectionError()
    with pytest.raises(ConnectionError):
        asyncio.run(authenticate(client))
    client.send_code_request.assert_not_called()


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_session_is_private_on_creation_and_reopen(tmp_path: Path) -> None:
    path = session_path(tmp_path)
    assert path.name == "telegram.session"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    path.chmod(0o644)
    session_path(tmp_path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.skipif(
    os.name == "nt", reason="Creating links requires Windows privileges"
)
def test_refuse_symlinked_session(tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.write_text("unchanged", encoding="utf-8")
    (tmp_path / "telegram.session").symlink_to(other)
    with pytest.raises(OSError):
        session_path(tmp_path)
    assert other.read_text(encoding="utf-8") == "unchanged"


def test_connection_cleanup_and_no_sdk_retries(tmp_path: Path) -> None:
    settings = Settings(
        data_dir=tmp_path, telegram_api_id=1, telegram_api_hash=SecretStr("fake")
    )
    client = login_client()
    client.get_me.side_effect = errors.ApiIdInvalidError(request=None)
    executor = MagicMock(spec=TelegramRequestExecutor)

    async def open_session() -> None:
        async with open_telegram_reader(settings, executor):
            pytest.fail("Invalid credentials were accepted")

    with (
        patch("netira.telegram.client.TelegramClient", return_value=client) as factory,
        pytest.raises(AuthenticationError),
    ):
        asyncio.run(open_session())
    client.disconnect.assert_awaited_once()
    assert factory.call_args.kwargs["request_retries"] == 0
    assert factory.call_args.kwargs["raise_last_call_error"] is True
    assert factory.call_args.kwargs["flood_sleep_threshold"] == 0
    assert factory.call_args.kwargs["auto_reconnect"] is False
