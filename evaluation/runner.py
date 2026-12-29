import asyncio
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from netira.ai.adapters import open_client
from netira.ai.agent import Agent
from netira.ai.client import LLMClient, ModelRequest, ModelResponse
from netira.ai.errors import ModelError
from netira.ai.executor import LLMRequestExecutor
from netira.analysis.classification import BatchResult, PostClassification, classify
from netira.analysis.config import AnalysisConfig
from netira.analysis.profile import ChannelProfile, profile
from netira.config import Settings
from netira.storage import BudgetExhaustedError, open_store
from netira.taxonomy import Taxonomy

from .dataset import Dataset

type ClientFactory = Callable[[Settings], AbstractAsyncContextManager[LLMClient]]


class Rates(BaseModel, frozen=True, allow_inf_nan=False):
    input_per_million: float = Field(ge=0)
    output_per_million: float = Field(ge=0)


class Call(BaseModel):
    stage: str
    seconds: float
    model: str
    error: str | None
    input_tokens: int | None
    output_tokens: int | None


class Run(BaseModel, extra="forbid"):
    version: Literal[1] = 1
    started: datetime
    config: AnalysisConfig
    dataset: Dataset
    rates: Rates | None = None
    dataset_name: str = "custom"
    posts: dict[str, PostClassification] = {}
    profiles: dict[str, ChannelProfile] = {}
    errors: dict[str, str] = {}
    calls: list[Call] = []
    seconds: float = 0

    @model_validator(mode="after")
    def check_inputs(self) -> "Run":
        self.dataset.validate_taxonomy(
            self.config.taxonomy, rules_version=self.config.rules_version
        )
        ids = {c.id: i for i, c in enumerate(self.dataset.cases, 1)}
        if any(ids.get(key) != row.post_id for key, row in self.posts.items()):
            raise ValueError("Classification does not match input post")
        taxonomy = self.config.taxonomy
        categories = {c.id for c in taxonomy.categories if c.role == "narrative"}
        for post in self.posts.values():
            for finding in post.findings:
                if finding.category_id not in categories or (
                    finding.stance is None
                ) != (taxonomy.analysis_mode == "topic"):
                    raise ValueError(
                        f"Invalid finding for taxonomy on post {post.post_id}"
                    )
        groups = {s.id: s for s in self.dataset.scenarios}
        for key, profile_result in self.profiles.items():
            group = groups.get(key)
            if group is None or set(group.posts) - self.posts.keys():
                raise ValueError("Unknown or incomplete profile inputs")
            cited = {
                *profile_result.topic_post_ids,
                *profile_result.supporting_post_ids,
            }
            inputs = {ids[k] for k in group.posts}
            if profile_result.posts_analyzed != len(inputs) or not cited <= inputs:
                raise ValueError("Profile does not match its input posts")
            if profile_result.classification_status == "classified" and (
                profile_result.primary_category not in categories
                or len(set(profile_result.supporting_post_ids)) < 2
            ):
                raise ValueError("Invalid primary category or supporting posts")
        return self

    def estimated_usd(self) -> float | None:
        if not self.rates or not self.calls:
            return None
        total = 0.0
        for call in self.calls:
            if call.input_tokens is None or call.output_tokens is None:
                return None
            total += call.input_tokens * self.rates.input_per_million
            total += call.output_tokens * self.rates.output_per_million
        return total / 1_000_000


class _Metered:
    def __init__(self, client: LLMClient, calls: list[Call], stage: str):
        self.client = client
        self.calls = calls
        self.stage = stage

    @property
    def model(self) -> str:
        return self.client.model

    async def generate(self, request: ModelRequest) -> ModelResponse:
        start = monotonic()
        result: ModelResponse | ModelError = ModelError("FAILED")
        try:
            result = await self.client.generate(request)
        except ModelError as error:
            result = error
            raise
        except asyncio.CancelledError:
            result = ModelError("CANCELLED_OR_TIMEOUT")
            raise
        finally:
            self.calls.append(
                Call(
                    stage=self.stage,
                    seconds=monotonic() - start,
                    model=result.model or self.model,
                    error=result.code if isinstance(result, ModelError) else None,
                    input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens,
                )
            )
        return result


def _failed(run: Run, stage: str, error: ModelError | BudgetExhaustedError) -> bool:
    code = error.code if isinstance(error, ModelError) else "BUDGET_EXHAUSTED"
    run.errors[stage] = code
    return code in {"MODEL_CREDENTIALS", "MODEL_QUOTA", "BUDGET_EXHAUSTED"}


async def evaluate(
    dataset: Dataset,
    taxonomy: Taxonomy,
    settings: Settings,
    *,
    rates: Rates | None = None,
    client_factory: ClientFactory = open_client,
    dataset_name: str = "custom",
) -> Run:
    settings.check_tool_support()
    run = Run(
        started=datetime.now(UTC),
        config=AnalysisConfig.capture(settings, taxonomy),
        dataset=dataset,
        dataset_name=dataset_name,
        rates=rates,
    )
    # The model sees sequential IDs, never fixture names, labels or language hints.
    snapshots = {case.id: case.snapshot(i) for i, case in enumerate(dataset.cases, 1)}
    by_number = {i: case.id for i, case in enumerate(dataset.cases, 1)}

    def remember(batch: BatchResult) -> None:
        for post in batch.posts:
            run.posts[by_number[post.post_id]] = post

    with TemporaryDirectory() as directory, open_store(Path(directory)) as store:
        rid = store.create_run(
            "benchmark",
            post_limit=len(snapshots),
            llm_request_limit=settings.llm_request_limit,
        ).id
        executor = LLMRequestExecutor(
            store, timeout_seconds=settings.llm_timeout_seconds
        )
        agent = Agent(executor, tool_round_limit=settings.llm_tool_round_limit)
        size = run.config.batch_size
        start = monotonic()
        for offset in range(0, len(dataset.cases), size):
            stage = f"batch {offset // size + 1}"
            posts = tuple(
                snapshots[c.id] for c in dataset.cases[offset : offset + size]
            )
            try:
                async with client_factory(settings) as client:
                    result = await classify(
                        agent,
                        _Metered(client, run.calls, stage),
                        rid,
                        taxonomy,
                        posts,
                        on_progress=remember,
                    )
                    remember(result)
            except (ModelError, BudgetExhaustedError) as error:
                if _failed(run, stage, error):
                    break
        else:
            for scenario in dataset.scenarios:
                stage = f"profile {scenario.id}"
                if set(scenario.posts) - run.posts.keys():
                    run.errors[stage] = "INCOMPLETE_POSTS"
                    continue
                sample = tuple(snapshots[key] for key in scenario.posts)
                batch = BatchResult(
                    posts=tuple(run.posts[key] for key in scenario.posts)
                )
                try:
                    async with client_factory(settings) as client:
                        run.profiles[scenario.id] = await profile(
                            agent,
                            _Metered(client, run.calls, stage),
                            rid,
                            taxonomy,
                            sample,
                            (batch,),
                        )
                except (ModelError, BudgetExhaustedError) as error:
                    if _failed(run, stage, error):
                        break
        run.seconds = monotonic() - start
    return run
