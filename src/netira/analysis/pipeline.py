import logging
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from uuid import UUID

from netira.ai.adapters import open_client
from netira.ai.agent import Agent
from netira.ai.client import LLMClient
from netira.ai.errors import ModelError
from netira.ai.executor import LLMRequestExecutor
from netira.config import Settings
from netira.domain import (
    ChannelSnapshot,
    Run,
    RunStatus,
    StepRole,
    StepStatus,
)
from netira.extraction import extract_candidates
from netira.storage import BudgetExhaustedError, RunStore
from netira.storage.analysis_store import PlannedBatch
from netira.taxonomy import Taxonomy, load_taxonomy
from netira.telegram.collector import TelegramCollector
from netira.telegram.errors import AuthenticationError, CollectionError, FloodWait

from .classification import BatchResult, classify
from .config import AnalysisConfig
from .profile import profile, textless_profile
from .selection import Selection, resolutions, select

logger = logging.getLogger(__name__)

type ClientFactory = Callable[[Settings], AbstractAsyncContextManager[LLMClient]]


@dataclass(frozen=True, slots=True)
class _Plan:
    snapshot: ChannelSnapshot
    batches: tuple[PlannedBatch, ...]

    @property
    def minimum_requests(self) -> int:
        # Each missing batch needs get_posts and a final answer.
        missing = sum(
            b.result is None and b.error_code != "MODEL_CONTEXT_EXCEEDED"
            for b in self.batches
        )
        can_profile = all(
            b.error_code != "MODEL_CONTEXT_EXCEEDED" for b in self.batches
        )
        return 2 * missing + int(can_profile)


def _failure(error: ModelError | BudgetExhaustedError) -> str:
    return error.code if isinstance(error, ModelError) else "BUDGET_EXHAUSTED"


def _stop_model(error: ModelError | BudgetExhaustedError) -> bool:
    return isinstance(error, BudgetExhaustedError) or error.code in (
        "MODEL_CREDENTIALS",
        "MODEL_QUOTA",
    )


class AnalysisPipeline:
    def __init__(
        self,
        store: RunStore,
        collector: TelegramCollector,
        settings: Settings,
        *,
        taxonomy: Taxonomy | None = None,
        client_factory: ClientFactory = open_client,
    ):
        self._store = store
        self._analysis = store.analysis
        self._collector = collector
        self._settings = settings.model_copy()
        self._taxonomy = taxonomy
        self._client = client_factory
        self._executor = LLMRequestExecutor(
            store, timeout_seconds=settings.llm_timeout_seconds
        )
        self._agent = Agent(
            self._executor, tool_round_limit=settings.llm_tool_round_limit
        )

    async def run(self, seed: str, *, post_limit: int = 50) -> Run:
        config = AnalysisConfig.capture(
            self._settings, self._taxonomy or load_taxonomy()
        )
        run = self._store.create_run(
            seed,
            post_limit,
            telegram_request_limit=self._settings.telegram_request_limit,
            llm_request_limit=self._settings.llm_request_limit,
            analysis_config=config,
        )
        return await self._execute(run, config)

    async def resume(self, run_id: UUID) -> Run:
        config = self._analysis.load_config(run_id)
        if config is None:
            raise ValueError("Collection-only run. Start a new run for analysis.")
        config.check_resume(self._settings, self._taxonomy)
        run = self._store.resume_run(run_id)
        if run.status == RunStatus.COMPLETED:
            return run
        return await self._execute(run, config)

    async def _execute(self, run: Run, config: AnalysisConfig) -> Run:
        logger.info("Analyzing run_id=%s", run.id)
        try:
            if (
                run.telegram_requests_used >= run.telegram_request_limit
                and self._store.get_step(run.seed_step_id).status
                != StepStatus.COMPLETED
            ):
                return self._store.finish_run(run.id)
            seed = await self._collector.collect_step(run.seed_step_id)
            seed_plan = self._plan_channel(run.id, config.taxonomy, seed.channel_id)
            plans = [seed_plan] if seed_plan else []
            await self._select(run.id, config.taxonomy, seed)
            await self._collect_targets(run.id)
            for link in resolutions(self._store.list_steps(run.id)):
                if link.outcome != "included":
                    continue
                channel_id = link.step.resolved_channel_id
                assert channel_id is not None
                plan = self._plan_channel(run.id, config.taxonomy, channel_id)
                if plan is not None:
                    plans.append(plan)
            self._check_budget(run.id, plans)
            for plan in plans:
                await self._analyze(run.id, config.taxonomy, plan)
        except (AuthenticationError, CollectionError):
            # The collector already closed or interrupted the run.
            return self._store.get_run(run.id)
        except (BudgetExhaustedError, ModelError):
            # A global limit or provider failure stops the remaining requests.
            current = self._store.get_run(run.id)
            if current.status != RunStatus.RUNNING:
                return current
        except BaseException:
            if self._store.get_run(run.id).status == RunStatus.RUNNING:
                self._store.finish_run(run.id, RunStatus.INTERRUPTED)
            raise
        return self._store.finish_run(run.id)

    async def _select(
        self, run_id: UUID, taxonomy: Taxonomy, seed: ChannelSnapshot
    ) -> None:
        if self._analysis.load_selection(run_id) is not None:
            return
        if self._analysis.selection_error(run_id) == "MODEL_CONTEXT_EXCEEDED":
            return
        candidates = extract_candidates(seed)
        progress = Selection(discovered=len(candidates), inspected_ids=(), choices=())

        def remember(result: Selection) -> None:
            nonlocal progress
            progress = result

        if not candidates:
            self._analysis.save_selection(run_id, progress)
            return

        self._executor.require_budget(run_id)
        try:
            async with self._client(self._settings) as client:
                result = await select(
                    self._agent,
                    client,
                    run_id,
                    taxonomy,
                    candidates,
                    on_progress=remember,
                )
        except (ModelError, BudgetExhaustedError) as exc:
            self._analysis.fail_selection(run_id, _failure(exc), progress)
            if _stop_model(exc):
                raise
        else:
            self._analysis.save_selection(run_id, result)

    async def _collect_targets(self, run_id: UUID) -> None:
        for step in self._store.list_steps(run_id):
            if step.role == StepRole.SEED or step.status == StepStatus.COMPLETED:
                continue
            if step.error_code == "CHANNEL_ID_CHANGED":
                continue
            if step.status == StepStatus.FAILED:
                run = self._store.get_run(run_id)
                if run.telegram_requests_used >= run.telegram_request_limit:
                    continue
            try:
                await self._collector.collect_step(step.id)
            except FloodWait:
                raise
            except BudgetExhaustedError:
                break
            except CollectionError:
                continue

    def _plan_channel(
        self, run_id: UUID, taxonomy: Taxonomy, channel_id: int
    ) -> _Plan | None:
        if self._analysis.load_profile(run_id, channel_id) is not None:
            return None
        if self._analysis.profile_error(run_id, channel_id) == "MODEL_CONTEXT_EXCEEDED":
            return None
        snapshot, batches = self._analysis.plan_batches(run_id, channel_id)
        if batches:
            return _Plan(snapshot, batches)
        # No model budget is needed to record a sample without text.
        self._analysis.save_profile(
            run_id, channel_id, textless_profile(taxonomy, snapshot.posts)
        )
        return None

    def _check_budget(self, run_id: UUID, plans: list[_Plan]) -> None:
        run = self._store.get_run(run_id)
        remaining = run.llm_request_limit - run.llm_requests_used
        minimum = sum(plan.minimum_requests for plan in plans)
        if minimum > remaining:
            logger.warning(
                "Analysis needs at least %d model requests, %d remaining",
                minimum,
                remaining,
            )

    async def _analyze(self, run_id: UUID, taxonomy: Taxonomy, plan: _Plan) -> None:
        channel_id = plan.snapshot.channel_id
        posts = plan.snapshot.posts
        by_id = {p.first_message_id: p for p in posts}
        results: list[BatchResult] = []
        for index, planned in enumerate(plan.batches):
            if planned.result is not None:
                results.append(planned.result)
                continue
            if planned.error_code == "MODEL_CONTEXT_EXCEEDED":
                continue
            batch = tuple(by_id[i] for i in planned.post_ids)
            self._executor.require_budget(run_id)
            try:
                async with self._client(self._settings) as client:
                    result = await classify(
                        self._agent, client, run_id, taxonomy, batch
                    )
            except (ModelError, BudgetExhaustedError) as exc:
                self._analysis.fail_batch(run_id, channel_id, index, _failure(exc))
                if _stop_model(exc):
                    raise
            else:
                self._analysis.save_batch(run_id, channel_id, index, result)
                results.append(result)

        if len(results) != len(plan.batches):
            return
        self._executor.require_budget(run_id)
        try:
            async with self._client(self._settings) as client:
                report = await profile(
                    self._agent, client, run_id, taxonomy, posts, tuple(results)
                )
        except (ModelError, BudgetExhaustedError) as exc:
            self._analysis.fail_profile(run_id, channel_id, _failure(exc))
            if _stop_model(exc):
                raise
        else:
            self._analysis.save_profile(run_id, channel_id, report)
