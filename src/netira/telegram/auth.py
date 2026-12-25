import os
import stat
import sys
from collections.abc import Callable
from getpass import getpass
from pathlib import Path

from telethon import TelegramClient, errors, utils

from .errors import AuthenticationError

type Prompt = Callable[[str], str]


if sys.platform == "win32":
    import ntsecuritycon
    import win32api
    import win32con
    import win32security

    def _restrict_to_current_user(path: Path) -> None:
        token = win32security.OpenProcessToken(
            win32api.GetCurrentProcess(), win32con.TOKEN_QUERY
        )
        try:
            sid, _ = win32security.GetTokenInformation(token, win32security.TokenUser)
        finally:
            token.Close()
        acl = win32security.ACL()
        acl.AddAccessAllowedAce(
            win32security.ACL_REVISION, ntsecuritycon.FILE_ALL_ACCESS, sid
        )
        win32security.SetNamedSecurityInfo(
            str(path),
            win32security.SE_FILE_OBJECT,
            win32security.DACL_SECURITY_INFORMATION
            | win32security.PROTECTED_DACL_SECURITY_INFORMATION,
            None,
            None,
            acl,
            None,
        )


def session_path(data_dir: Path) -> Path:
    data_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = data_dir / "telegram.session"
    if path.is_symlink():
        raise OSError("Refusing to use a symlink as a Telegram session")
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise OSError("Expected a private Telegram session file")
        if sys.platform == "win32":
            _restrict_to_current_user(path)
        else:
            os.fchmod(fd, 0o600)
    finally:
        os.close(fd)
    return path


async def authenticate(client: TelegramClient, prompt: Prompt | None = None) -> None:
    try:
        # is_user_authorized() also returns False on unrelated RPC failures
        me = await client.get_me()
        if me is not None:
            if me.bot:
                raise AuthenticationError("A Telegram user session is required")
            return

        if prompt is None:
            if sys.stdin is None or not sys.stdin.isatty():
                raise AuthenticationError(
                    "Telegram login requires an interactive terminal"
                )
            prompt = getpass

        phone = prompt("Phone number: ").strip()
        if not utils.parse_phone(phone):
            raise AuthenticationError("A valid phone number is required")
        try:
            challenge = await client.send_code_request(phone)
        except (
            errors.PhoneMigrateError,
            errors.NetworkMigrateError,
            errors.UserMigrateError,
        ):
            # With request_retries=0 Telethon changes data centers then re-raises
            challenge = await client.send_code_request(phone)

        phone_code_hash = getattr(challenge, "phone_code_hash", None)
        if not isinstance(phone_code_hash, str) or not phone_code_hash:
            raise AuthenticationError("Missing Telegram verification challenge")
        for _ in range(3):
            code = prompt("Verification code: ").strip()
            if not code:
                raise AuthenticationError("A verification code is required")
            try:
                await client.sign_in(
                    phone=phone, code=code, phone_code_hash=phone_code_hash
                )
            except errors.PhoneCodeInvalidError:
                continue
            except errors.SessionPasswordNeededError:
                password = prompt("Two-factor password: ")
                if not password:
                    raise AuthenticationError(
                        "A two-factor password is required"
                    ) from None
                await client.sign_in(password=password)
            return
        raise AuthenticationError("Invalid Telegram verification code")
    except errors.PhoneCodeExpiredError:
        raise AuthenticationError("Telegram verification code expired") from None
    except EOFError:
        raise AuthenticationError("Telegram login input ended") from None
    except errors.RPCError:
        raise AuthenticationError("Telegram authorization failed") from None
