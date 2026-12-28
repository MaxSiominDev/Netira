import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from time import monotonic
from uuid import UUID

from netira.storage import BudgetExhaustedError, RunStore

from .client import LLMClient, ModelRequest, ModelResponse
from .errors import ModelError, TransientModelError

logger = logging.getLogger(__name__)
MAX_RETRY_AFTER = 30
_MODEL_ID = re.compile(r"[a-zA-Z0-9_./:-]+")


class LLMRequestExecutor:
    def __init__(
        self,
        store: RunStore,
        *,
        timeout_seconds: int,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        reserve: Callable[[UUID], int] | None = None,
    ):
        self._store = store
        self._timeout_seconds = timeout_seconds
        self._sleep = sleep
        self._reserve = reserve or store.reserve_llm_request

    def require_budget(self, run_id: UUID) -> None:
        run = self._store.get_run(run_id)
        if run.llm_requests_used >= run.llm_request_limit:
            raise BudgetExhaustedError("LLM request budget exhausted")

    async def execute(
        self, run_id: UUID, client: LLMClient, request: ModelRequest
    ) -> ModelResponse:
        try:
            return await self._attempt(run_id, client, request, 1)
        except TransientModelError as exc:
            delay = exc.retry_after if exc.retry_after is not None else 1
            if not 0 <= delay <= MAX_RETRY_AFTER:
                raise
        self.require_budget(run_id)
        await self._sleep(delay)
        return await self._attempt(run_id, client, request, 2)

    async def _attempt(
        self, run_id: UUID, client: LLMClient, request: ModelRequest, number: int
    ) -> ModelResponse:
        used = self._reserve(run_id)
        start = monotonic()
        model = client.model
        outcome = "FAILED"
        response: ModelResponse | ModelError | None = None
        try:
            async with asyncio.timeout(self._timeout_seconds):
                response = await client.generate(request)
            outcome = "OK"
            return response
        except TimeoutError:
            outcome = "TIMEOUT"
            raise TransientModelError(outcome) from None
        except ModelError as exc:
            response = exc
            outcome = exc.code
            raise
        finally:
            if response and response.model and _MODEL_ID.fullmatch(response.model):
                model = response.model
            logger.info(
                "model=%s attempt=%d requests_used=%d elapsed_ms=%.1f outcome=%s "
                "input_tokens=%s output_tokens=%s",
                model if _MODEL_ID.fullmatch(model) else "unknown",
                number,
                used,
                (monotonic() - start) * 1000,
                outcome,
                response.input_tokens if response else None,
                response.output_tokens if response else None,
            )
