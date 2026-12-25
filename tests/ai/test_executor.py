import asyncio
import logging
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import BaseModel

from netira.ai.client import ModelRequest, ModelResponse
from netira.ai.errors import ModelError, TransientModelError
from netira.ai.executor import LLMRequestExecutor
from netira.storage import BudgetExhaustedError, RunStore, open_store

REQUEST = ModelRequest("private instructions", "private prompt", (), BaseModel)


@pytest.fixture
def store(tmp_path: Path) -> Iterator[RunStore]:
    with open_store(tmp_path) as store:
        yield store


def test_each_attempt_is_reserved_before_dispatch_and_logged_without_payloads(
    store: RunStore, caplog: pytest.LogCaptureFixture
) -> None:
    run = store.create_run("@seed", llm_request_limit=2)
    counts = []
    response = ModelResponse("private output", 50, 20, "model-v2")

    async def generate(request: ModelRequest) -> ModelResponse:
        assert request == REQUEST
        counts.append(store.get_run(run.id).llm_requests_used)
        if len(counts) == 1:
            raise TransientModelError("RATE_LIMIT", retry_after=30)
        return response

    async def sleep(seconds: float) -> None:
        assert seconds == 30
        assert store.get_run(run.id).llm_requests_used == 1

    client = Mock(model="model", generate=generate)
    executor = LLMRequestExecutor(store, timeout_seconds=60, sleep=sleep)
    with caplog.at_level(logging.INFO):
        assert asyncio.run(executor.execute(run.id, client, REQUEST)) == response
    assert counts == [1, 2]
    assert "model=model attempt=1" in caplog.text
    assert "outcome=RATE_LIMIT" in caplog.text
    assert "model=model-v2 attempt=2" in caplog.text
    assert "elapsed_ms=" in caplog.text
    assert "input_tokens=50 output_tokens=20" in caplog.text
    assert "private" not in caplog.text


def test_untrusted_model_name_cannot_inject_log_lines(
    store: RunStore, caplog: pytest.LogCaptureFixture
) -> None:
    run = store.create_run("@seed")
    response = ModelResponse("private", model="model\nprivate")
    client = Mock(model="configured", generate=AsyncMock(return_value=response))
    with caplog.at_level(logging.INFO):
        executor = LLMRequestExecutor(store, timeout_seconds=60)
        asyncio.run(executor.execute(run.id, client, REQUEST))
    assert "model=configured" in caplog.text
    assert "private" not in caplog.text


@pytest.mark.parametrize(
    "error",
    [
        ModelError("INVALID_CREDENTIALS"),
        ModelError("QUOTA_EXHAUSTED"),
        TransientModelError("RATE_LIMIT", retry_after=31),
    ],
)
def test_permanent_failure_or_long_wait_stops_immediately(
    store: RunStore, error: ModelError
) -> None:
    run = store.create_run("@seed")
    client = Mock(model="test", generate=AsyncMock(side_effect=error))
    sleep = AsyncMock()
    executor = LLMRequestExecutor(store, timeout_seconds=60, sleep=sleep)
    with pytest.raises(ModelError, match=error.code):
        asyncio.run(executor.execute(run.id, client, REQUEST))
    assert store.get_run(run.id).llm_requests_used == 1
    client.generate.assert_awaited_once()
    sleep.assert_not_called()


def test_timeout_cancels_the_call_and_retries_only_once(store: RunStore) -> None:
    run = store.create_run("@seed")
    cancelled = []

    async def stalled(request: ModelRequest) -> None:
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.append(request)

    client = Mock(model="test", generate=stalled)
    sleep = AsyncMock()
    executor = LLMRequestExecutor(store, timeout_seconds=0, sleep=sleep)
    with pytest.raises(TransientModelError, match="TIMEOUT"):
        asyncio.run(executor.execute(run.id, client, REQUEST))
    assert cancelled == [REQUEST, REQUEST]
    assert store.get_run(run.id).llm_requests_used == 2
    sleep.assert_awaited_once_with(1)


def test_no_wait_or_dispatch_when_the_budget_is_spent(store: RunStore) -> None:
    run = store.create_run("@seed", llm_request_limit=1)
    failure = TransientModelError("CONNECTION_ERROR")
    client = Mock(model="test", generate=AsyncMock(side_effect=failure))
    sleep = AsyncMock()
    executor = LLMRequestExecutor(store, timeout_seconds=60, sleep=sleep)
    with pytest.raises(BudgetExhaustedError):
        asyncio.run(executor.execute(run.id, client, REQUEST))
    with pytest.raises(BudgetExhaustedError):
        asyncio.run(executor.execute(run.id, client, REQUEST))
    client.generate.assert_awaited_once()
    sleep.assert_not_called()
    assert store.get_run(run.id).llm_requests_used == 1
