import asyncio
import logging
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from telethon import errors

from netira.domain import RunStatus, StepStatus
from netira.storage import BudgetExhaustedError, RunStore, open_store
from netira.telegram.errors import CollectionError, FloodWait
from netira.telegram.executor import TelegramRequestExecutor

METHOD = "GetHistoryRequest"


class Clock:
    def __init__(self) -> None:
        self.time = datetime.now(UTC)
        self.delays: list[float] = []

    def now(self) -> datetime:
        return self.time

    async def sleep(self, seconds: float) -> None:
        self.delays.append(seconds)
        self.time += timedelta(seconds=seconds)


@pytest.fixture
def store(tmp_path: Path) -> Iterator[RunStore]:
    with open_store(tmp_path) as store:
        yield store


def test_transient_failures_are_charged_before_retry(
    store: RunStore, caplog: pytest.LogCaptureFixture
) -> None:
    run = store.create_run("@test", telegram_request_limit=3)
    attempt = store.start_step(run.seed_step_id)
    clock = Clock()
    executor = TelegramRequestExecutor(store, now=clock.now, sleep=clock.sleep)
    call = AsyncMock(
        side_effect=[
            ConnectionResetError("sensitive"),
            errors.RpcCallFailError(request=None),
            "ok",
        ]
    )
    with caplog.at_level(logging.INFO):
        assert asyncio.run(executor.execute(attempt, METHOD, call)) == "ok"
    assert clock.delays == [1, 2]
    assert store.get_run(run.id).telegram_requests_used == 3
    assert METHOD in caplog.text
    assert "sensitive" not in caplog.text
    with pytest.raises(BudgetExhaustedError):
        asyncio.run(executor.execute(attempt, METHOD, call))
    assert call.await_count == 3


def test_timeout_stops_after_three_attempts(store: RunStore) -> None:
    run = store.create_run("@test")
    attempt = store.start_step(run.seed_step_id)
    clock = Clock()
    executor = TelegramRequestExecutor(store, sleep=clock.sleep)
    call = AsyncMock(side_effect=TimeoutError)
    with pytest.raises(CollectionError, match="TIMEOUT"):
        asyncio.run(executor.execute(attempt, METHOD, call))
    assert call.await_count == 3
    assert clock.delays == [1, 2]


def test_short_flood_wait_reserves_only_after_wait(store: RunStore) -> None:
    run = store.create_run("@test")
    attempt = store.start_step(run.seed_step_id)
    clock = Clock()

    async def sleep(seconds: float) -> None:
        assert store.get_run(run.id).telegram_requests_used == 1
        assert store.get_cooldown(METHOD) == clock.now() + timedelta(seconds=30)
        await clock.sleep(seconds)

    executor = TelegramRequestExecutor(store, now=clock.now, sleep=sleep)
    call = AsyncMock(side_effect=[errors.FloodWaitError(None, capture=30), 42])
    assert asyncio.run(executor.execute(attempt, METHOD, call)) == 42
    assert clock.delays == [30]
    assert store.get_run(run.id).telegram_requests_used == 2


def test_long_wait_survives_new_run_and_does_not_block_other_methods(
    tmp_path: Path,
) -> None:
    clock = Clock()
    deadline = clock.now() + timedelta(seconds=31)
    with open_store(tmp_path) as store:
        run = store.create_run("@test")
        attempt = store.start_step(run.seed_step_id)
        executor = TelegramRequestExecutor(store, now=clock.now, sleep=clock.sleep)
        call = AsyncMock(side_effect=errors.FloodWaitError(None, capture=31))
        with pytest.raises(FloodWait) as exc:
            asyncio.run(executor.execute(attempt, METHOD, call))
        assert exc.value.retry_after_utc == deadline
        assert store.get_run(run.id).status == RunStatus.INTERRUPTED
        step = store.get_step(run.seed_step_id)
        assert step.status == StepStatus.FAILED
        assert step.retry_after_utc == deadline
        assert store.get_run(run.id).telegram_requests_used == 1

    with open_store(tmp_path) as store:
        new_run = store.create_run("@second")
        attempt = store.start_step(new_run.seed_step_id)
        executor = TelegramRequestExecutor(store, now=clock.now, sleep=clock.sleep)
        other = AsyncMock(return_value=1)
        assert (
            asyncio.run(executor.execute(attempt, "ResolveUsernameRequest", other)) == 1
        )
        with pytest.raises(FloodWait):
            asyncio.run(executor.execute(attempt, METHOD, call))
        assert store.get_run(new_run.id).telegram_requests_used == 1
        assert call.await_count == 1
        assert not clock.delays


def test_unexpected_error_is_never_retried(store: RunStore) -> None:
    run = store.create_run("@test")
    attempt = store.start_step(run.seed_step_id)
    call = AsyncMock(side_effect=ValueError("conversion problem"))
    with pytest.raises(ValueError, match="conversion problem"):
        asyncio.run(TelegramRequestExecutor(store).execute(attempt, METHOD, call))
    assert call.await_count == 1


@pytest.mark.parametrize("wait", [15, 60])
def test_spent_budget_never_waits_for_cooldown(store: RunStore, wait: int) -> None:
    run = store.create_run("@seed", telegram_request_limit=1)
    attempt = store.start_step(run.seed_step_id)
    store.reserve_telegram_request(attempt)
    clock = Clock()
    store.record_cooldown(METHOD, clock.now() + timedelta(seconds=wait))
    executor = TelegramRequestExecutor(store, now=clock.now, sleep=clock.sleep)
    call = AsyncMock()
    with pytest.raises(BudgetExhaustedError):
        asyncio.run(executor.execute(attempt, METHOD, call))
    call.assert_not_called()
    assert not clock.delays


@pytest.mark.parametrize("wait", [5, 120])
def test_last_request_keeps_flood_deadline_without_waiting(
    store: RunStore, wait: int
) -> None:
    run = store.create_run("@seed", telegram_request_limit=1)
    attempt = store.start_step(run.seed_step_id)
    clock = Clock()
    executor = TelegramRequestExecutor(store, now=clock.now, sleep=clock.sleep)
    call = AsyncMock(side_effect=errors.FloodWaitError(None, capture=wait))
    with pytest.raises(BudgetExhaustedError):
        asyncio.run(executor.execute(attempt, METHOD, call))
    assert call.await_count == 1
    assert not clock.delays
    assert store.get_cooldown(METHOD) == clock.now() + timedelta(seconds=wait)


def test_timeout_cancels_the_in_flight_read_before_retry(
    store: RunStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("netira.telegram.executor.READ_TIMEOUT", 0)
    run = store.create_run("@seed", telegram_request_limit=2)
    clock = Clock()
    executor = TelegramRequestExecutor(store, sleep=clock.sleep)
    attempt = store.start_step(run.seed_step_id)
    cancellations = []

    async def stalled() -> None:
        try:
            await asyncio.Event().wait()
        finally:
            cancellations.append(True)

    with pytest.raises(BudgetExhaustedError):
        asyncio.run(executor.execute(attempt, METHOD, stalled))
    assert len(cancellations) == 2
    assert clock.delays == [1]
