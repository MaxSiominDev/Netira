import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import NoReturn

from telethon import errors

from netira.domain import Attempt
from netira.storage import BudgetExhaustedError, RunStore

from .errors import CollectionError, FloodWait

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
MAX_FLOOD_SLEEP = 30
READ_TIMEOUT = 30


def _utcnow() -> datetime:
    return datetime.now(UTC)


class TelegramRequestExecutor:
    def __init__(
        self,
        store: RunStore,
        *,
        now: Callable[[], datetime] = _utcnow,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        self._store = store
        self._now = now
        self._sleep = sleep

    def _interrupt(self, attempt: Attempt, method: str, deadline: datetime) -> NoReturn:
        self._store.interrupt_for_flood(attempt, method, deadline)
        logger.warning("%s interrupted until %s", method, deadline.isoformat())
        raise FloodWait(method, deadline) from None

    def _has_budget(self, attempt: Attempt) -> bool:
        run = self._store.get_run(self._store.get_step(attempt.step_id).run_id)
        return run.telegram_requests_used < run.telegram_request_limit

    async def execute[T](
        self, attempt: Attempt, method: str, request: Callable[[], Awaitable[T]]
    ) -> T:
        for number in range(1, MAX_ATTEMPTS + 1):
            deadline = self._store.get_cooldown(method)
            if deadline is not None:
                remaining = (deadline - self._now()).total_seconds()
                if remaining > 0 and not self._has_budget(attempt):
                    raise BudgetExhaustedError("Telegram request budget exhausted")
                if remaining > MAX_FLOOD_SLEEP:
                    self._interrupt(attempt, method, deadline)
                if remaining > 0:
                    logger.info("%s cooldown seconds=%.3f", method, remaining)
                    await self._sleep(remaining)

            used = self._store.reserve_telegram_request(attempt)
            logger.info("%s attempt=%d requests_used=%d", method, number, used)
            try:
                async with asyncio.timeout(READ_TIMEOUT):
                    result = await request()
            except (errors.FloodWaitError, errors.FloodPremiumWaitError) as exc:
                seconds = max(exc.seconds, 1)
                deadline = self._now() + timedelta(seconds=seconds)
                logger.warning("%s flood_wait seconds=%d", method, seconds)
                if not self._has_budget(attempt):
                    self._store.record_cooldown(method, deadline)
                    raise BudgetExhaustedError(
                        "Telegram request budget exhausted"
                    ) from None
                if seconds > MAX_FLOOD_SLEEP or number == MAX_ATTEMPTS:
                    self._interrupt(attempt, method, deadline)
                self._store.record_cooldown(method, deadline)
                continue
            except (TimeoutError, errors.TimedOutError):
                failure = "TIMEOUT"
            except OSError:
                failure = "NETWORK_ERROR"
            except errors.ServerError:
                failure = "SERVER_ERROR"
            else:
                logger.debug("%s succeeded", method)
                return result

            logger.warning("%s attempt=%d error=%s", method, number, failure)
            if number == MAX_ATTEMPTS:
                raise CollectionError(failure)
            if not self._has_budget(attempt):
                raise BudgetExhaustedError("Telegram request budget exhausted")
            await self._sleep(2 ** (number - 1))

        raise AssertionError("Unreachable retry state")
