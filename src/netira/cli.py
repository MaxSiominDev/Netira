import asyncio
import logging
import sqlite3
import sys
from collections.abc import Iterator
from contextlib import AsyncExitStack, contextmanager
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import monotonic
from typing import Annotated
from uuid import UUID

import typer
from pydantic import ValidationError
from rich.console import Console
from sqlalchemy.exc import SQLAlchemyError
from telethon.errors import RPCError

from netira.ai.adapters import open_client
from netira.analysis.pipeline import AnalysisPipeline
from netira.config import ConfigurationError, Settings
from netira.demo import (
    DemoReader,
    DemoReplayError,
    Replay,
    Scenario,
    demo_settings,
    hebrew_translations,
)
from netira.domain import Attempt, ChannelSnapshot, Run, RunStatus, StepStatus
from netira.domain.candidate import is_handle
from netira.logging import configure_logging
from netira.reporting.export import ExportResult, export_run
from netira.storage import NotFoundError, RunStore, StoreBusyError, open_store
from netira.taxonomy import Taxonomy, load_taxonomy
from netira.telegram.client import open_telegram_reader
from netira.telegram.collector import TelegramCollector
from netira.telegram.errors import AuthenticationError
from netira.telegram.executor import TelegramRequestExecutor
from netira.telegram.reader import HistoryPage, TelegramReader

app = typer.Typer(
    add_completion=False,
    pretty_exceptions_enable=False,
    rich_markup_mode=None,
)


class _LazyReader:
    """Open one Telegram session only if a step actually needs collection"""

    def __init__(self, stack: AsyncExitStack, settings: Settings, store: RunStore):
        self.stack = stack
        self.settings = settings
        self.executor = TelegramRequestExecutor(store)
        self.reader: TelegramReader | None = None

    async def resolve_channel(self, attempt: Attempt, target: str | int) -> int:
        if self.reader is None:
            try:
                self.reader = await self.stack.enter_async_context(
                    open_telegram_reader(self.settings, self.executor)
                )
            except AuthenticationError as exc:
                typer.echo(str(exc), err=True)
                raise
        return await self.reader.resolve_channel(attempt, target)

    async def get_channel_details(
        self, attempt: Attempt, channel_id: int
    ) -> ChannelSnapshot:
        assert self.reader is not None
        return await self.reader.get_channel_details(attempt, channel_id)

    async def get_history(
        self, attempt: Attempt, channel_id: int, offset_id: int
    ) -> HistoryPage:
        assert self.reader is not None
        return await self.reader.get_history(attempt, channel_id, offset_id)


@contextmanager
def _diagnostics(settings: Settings, verbose: bool, quiet: bool) -> Iterator[None]:
    logger = logging.getLogger("netira")
    previous = logger.level, logger.propagate, logger.handlers
    logger.handlers = []
    level = (
        settings.log_level if "log_level" in settings.model_fields_set else "WARNING"
    )
    configure_logging("DEBUG" if verbose else "WARNING" if quiet else level)
    try:
        yield
    finally:
        level_before, logger.propagate, logger.handlers = previous
        logger.setLevel(level_before)


def _telegram_limit_hint(budget_blocked: bool) -> None:
    message = "The Telegram request limit is exhausted."
    if budget_blocked:
        message += (
            " Start a new investigation with a higher NETIRA_TELEGRAM_REQUEST_LIMIT."
        )
    else:
        message += " Start a new investigation to retry collection."
    typer.echo(message, err=True)


class _Terminal:
    def __init__(self, quiet: bool, language: str, *, demo: bool = False):
        self.quiet = quiet
        self.language = language
        self.demo = demo
        self.start = monotonic()
        self.run_id: UUID | None = None
        self.stderr = Console(
            stderr=True,
            markup=False,
            highlight=False,
            force_terminal=sys.stderr.isatty(),
        )

    def progress(self, run: Run, stage: str) -> None:
        if self.run_id != run.id and not self.quiet:
            self.stderr.print(f"Run {run.id}", style="bold")
        self.run_id = run.id
        if not self.quiet:
            usage = (
                f"Model turns {run.llm_requests_used}/{run.llm_request_limit}"
                if self.demo
                else f"Telegram {run.telegram_requests_used}/{run.telegram_request_limit}  "
                f"LLM {run.llm_requests_used}/{run.llm_request_limit}"
            )
            self.stderr.print(
                f"{monotonic() - self.start:.1f}s  {stage}  {usage}",
                style="cyan",
            )

    def resume_hint(self) -> None:
        if self.run_id is not None and not self.demo:
            language = "" if self.language == "en" else f" --language {self.language}"
            typer.echo(f"Resume with netira --resume {self.run_id}{language}", err=True)

    def paused(self, deadline: datetime) -> int:
        typer.echo(f"Telegram paused until {deadline.isoformat()}", err=True)
        self.resume_hint()
        return 4

    def finish(self, run: Run, result: ExportResult) -> int:
        for error in result.errors:
            typer.echo(error, err=True)
        if result.archived_directory is not None:
            typer.echo(
                f"Previous export saved in {result.archived_directory}", err=True
            )
        if run.status != RunStatus.COMPLETED:
            typer.echo(f"Investigation {run.status}. Coverage is incomplete.", err=True)
        partial = bool(result.errors) or run.status != RunStatus.COMPLETED
        if partial and self.demo:
            if run.llm_requests_used >= run.llm_request_limit:
                typer.echo("The model turn limit is exhausted.", err=True)
            typer.echo("Each demo starts a new run.", err=True)
        elif result.terminal_blockers and not result.write_failed:
            codes = ", ".join(sorted(result.terminal_blockers))
            typer.echo(f"Cannot retry these steps in this run ({codes}).", err=True)
            if "MODEL_CONTEXT_EXCEEDED" in result.terminal_blockers:
                typer.echo(
                    "Start a new investigation with fewer posts or a larger model context.",
                    err=True,
                )
            if "CHANNEL_ID_CHANGED" in result.terminal_blockers:
                typer.echo(
                    "Verify the channel identity before starting a new investigation.",
                    err=True,
                )
            if result.terminal_blockers - {
                "MODEL_CONTEXT_EXCEEDED",
                "CHANNEL_ID_CHANGED",
            }:
                _telegram_limit_hint("BUDGET_EXHAUSTED" in result.terminal_blockers)
        elif (
            result.retryable_collection
            and run.llm_requests_used >= run.llm_request_limit
        ):
            typer.echo(
                "The model request limit is exhausted. New posts cannot be analyzed. "
                f"Retry collection with netira --resume {run.id} --language en",
                err=True,
            )
        elif result.translation_budget_blocked and not result.write_failed:
            if (
                run.status != RunStatus.COMPLETED
                and run.llm_requests_used < run.llm_request_limit
            ):
                typer.echo(
                    f"Resume analysis in English with netira --resume {run.id} --language en",
                    err=True,
                )
            else:
                typer.echo(
                    "A new investigation has a new model request budget.", err=True
                )
        elif partial and (
            run.llm_requests_used < run.llm_request_limit or result.write_failed
        ):
            self.resume_hint()
        elif partial:
            typer.echo(
                "The model request limit is exhausted. A new investigation has a new budget.",
                err=True,
            )

        if not result.files:
            return 1
        if self.quiet:
            typer.echo(result.directory)
        else:
            self.progress(run, "Finished")
            output = Console(
                markup=False, highlight=False, force_terminal=sys.stdout.isatty()
            )
            output.print(
                f"Run {run.id}  {'Partial' if partial else 'Complete'}",
                style="yellow" if partial else "green",
            )
            output.print(
                f"Channels collected {result.channels}  Profiles completed {result.profiles}\n"
                f"Posts analyzed {result.analyzed}/{result.posts}  "
                f"Verified citations {result.citations}\n"
                f"Posts for review {result.review_posts}  Flagged findings {result.review}"
            )
            for path in result.files:
                typer.echo(path)
        return 3 if partial else 0


def _deadline(store: RunStore, run_id: UUID) -> datetime | None:
    return max(
        (s.retry_after_utc for s in store.list_steps(run_id) if s.retry_after_utc),
        default=None,
    )


async def _investigate(
    store: RunStore,
    settings: Settings,
    terminal: _Terminal,
    seed: str | None,
    resume: UUID | None,
    posts: int,
    taxonomy: Taxonomy | None,
) -> int:
    if resume is not None:
        saved = store.analysis.load_config(resume)
        if saved is None:
            raise typer.BadParameter(
                "No saved analysis for this run", param_hint="--resume"
            )
        if (deadline := _deadline(store, resume)) and deadline > datetime.now(UTC):
            terminal.run_id = resume
            return terminal.paused(deadline)
        model, topic = saved.model, saved.taxonomy
    else:
        assert taxonomy is not None
        model, topic = settings.llm_model, taxonomy

    if not terminal.quiet:
        terminal.stderr.print(
            f"Telegram | {model} | {topic.name!r} v{topic.version!r}",
            style="bold",
        )
    async with AsyncExitStack() as stack:
        pipeline = AnalysisPipeline(
            store,
            TelegramCollector(store, _LazyReader(stack, settings, store)),
            settings,
            client_factory=open_client,
            taxonomy=taxonomy,
            reporting=True,
            progress=terminal.progress,
        )
        if resume is not None:
            run = await pipeline.resume(resume)
        else:
            assert seed is not None
            run = await pipeline.run(seed, post_limit=posts)

    if run.status == RunStatus.INTERRUPTED:
        if deadline := _deadline(store, run.id):
            return terminal.paused(deadline)
        typer.echo("Investigation interrupted", err=True)
        terminal.resume_hint()
        return 1

    source = store.get_step(run.seed_step_id)
    if source.status != StepStatus.COMPLETED:
        typer.echo(
            f"Seed collection failed ({source.error_code or run.status})", err=True
        )
        if run.telegram_requests_used >= run.telegram_request_limit:
            _telegram_limit_hint(source.error_code == "BUDGET_EXHAUSTED")
        else:
            terminal.resume_hint()
        return 1

    terminal.progress(run, "Preparing reports")
    result = await export_run(
        store, run.id, settings, settings.report_language, client_factory=open_client
    )
    return terminal.finish(store.get_run(run.id), result)


async def _demo(
    store: RunStore,
    settings: Settings,
    terminal: _Terminal,
    scenario: Scenario,
    live_llm: bool,
) -> int:
    if not terminal.quiet:
        analysis = (
            f"Live model {settings.llm_model} (provider charges may apply)"
            if live_llm
            else "Offline scripted analysis"
        )
        terminal.stderr.print(
            f"Demo | Saved Telegram sample | Fixed channel selection | {analysis}",
            style="bold",
        )
    replay = Replay(scenario)
    client = open_client if live_llm else replay.analyze
    pipeline = AnalysisPipeline(
        store,
        TelegramCollector(store, DemoReader(scenario)),
        settings,
        taxonomy=scenario.taxonomy,
        selection_client_factory=replay.select,
        client_factory=client,
        reporting=True,
        progress=terminal.progress,
    )
    seed = scenario.channels[0].snapshot
    limit = max(len(ch.snapshot.posts) for ch in scenario.channels)
    run = await pipeline.run(
        f"@{seed.username}",
        post_limit=limit,
        demo_mode="demo_live_llm" if live_llm else "demo_offline",
    )
    terminal.progress(run, "Preparing reports")
    translations = None
    if not live_llm and settings.report_language == "he":
        translations = hebrew_translations()
    result = await export_run(
        store,
        run.id,
        settings,
        settings.report_language,
        client_factory=client,
        offline_translations=translations,
    )
    return terminal.finish(store.get_run(run.id), result)


@app.command(
    epilog="Try netira --seed @example --posts 100, netira --resume RUN_ID or netira --demo."
)
def investigate(
    seed: Annotated[
        str | None, typer.Option(help="Public Telegram channel, e.g. @example.")
    ] = None,
    resume: Annotated[
        UUID | None, typer.Option(help="Resume a saved investigation.")
    ] = None,
    demo: Annotated[
        bool,
        typer.Option(
            "--demo", help="Replay the bundled sample offline in English or Hebrew."
        ),
    ] = False,
    live_llm: Annotated[
        bool,
        typer.Option(
            "--live-llm",
            help="Send the fixed demo sample to the configured model. Charges may apply.",
        ),
    ] = False,
    posts: Annotated[
        int | None,
        typer.Option(metavar="COUNT", help="Posts per channel (default 50)."),
    ] = None,
    taxonomy: Annotated[
        Path | None, typer.Option(help="Use a custom taxonomy YAML file.")
    ] = None,
    language: Annotated[
        str | None, typer.Option(help="Report language code (default en).")
    ] = None,
    quiet: Annotated[
        bool, typer.Option("--quiet", help="Print only the output directory on stdout.")
    ] = False,
    verbose: Annotated[
        bool, typer.Option("--verbose", help="Show request and tool diagnostics.")
    ] = False,
    show_version: Annotated[
        bool, typer.Option("--version", help="Show version and exit.")
    ] = False,
) -> None:
    """Investigate a public Telegram channel and write local reports."""
    if show_version:
        typer.echo(f"netira {version('netira')}")
        return
    if live_llm and not demo:
        raise typer.BadParameter("--live-llm requires --demo")
    if demo and any(v is not None for v in (seed, resume, posts, taxonomy)):
        raise typer.BadParameter(
            "--demo cannot be combined with --seed, --resume, --posts or --taxonomy"
        )
    if not demo and (seed is None) == (resume is None):
        raise typer.BadParameter("Choose exactly one of --seed, --resume or --demo")
    if seed is not None and not is_handle(seed.removeprefix("@")):
        raise typer.BadParameter(
            "Expected a channel such as @example", param_hint="--seed"
        )
    if resume is not None and (posts is not None or taxonomy is not None):
        raise typer.BadParameter("--resume cannot override --posts or --taxonomy")
    if posts is not None and not 0 < posts < 2**63:
        raise typer.BadParameter(
            "Expected a positive SQLite integer", param_hint="--posts"
        )
    if quiet and verbose:
        raise typer.BadParameter("Choose either --quiet or --verbose")

    try:
        if demo:
            settings = demo_settings(language, live_llm=live_llm)
        else:
            settings = (
                Settings() if language is None else Settings(report_language=language)
            )
    except ValidationError as exc:
        fields = ", ".join(str(e["loc"][0]) for e in exc.errors() if e["loc"])
        raise typer.BadParameter(f"Invalid settings ({fields})") from None
    topic = None
    if seed is not None:
        try:
            topic = load_taxonomy(taxonomy)
        except (ValueError, OSError):
            raise typer.BadParameter(
                "Cannot read a valid taxonomy", param_hint="--taxonomy"
            ) from None
        try:
            settings.check_tool_support()
            settings.telegram_credentials()
            settings.llm_credentials()
        except ConfigurationError as exc:
            raise typer.BadParameter(str(exc)) from None

    terminal = _Terminal(quiet, settings.report_language, demo=demo)
    try:
        scenario = None
        if demo:
            if live_llm:
                settings.check_tool_support()
                settings.llm_credentials()
            elif settings.report_language not in ("en", "he"):
                raise typer.BadParameter(
                    "Offline demo languages are en and he", param_hint="--language"
                )
            scenario = Scenario.load()
        with (
            _diagnostics(settings, verbose, quiet),
            open_store(settings.data_dir) as store,
        ):
            if scenario is not None:
                code = asyncio.run(_demo(store, settings, terminal, scenario, live_llm))
            else:
                code = asyncio.run(
                    _investigate(
                        store, settings, terminal, seed, resume, posts or 50, topic
                    )
                )
    except (KeyboardInterrupt, asyncio.CancelledError):
        typer.echo("Interrupted", err=True)
        terminal.resume_hint()
        code = 130
    except NotFoundError:
        raise typer.BadParameter("Unknown run ID", param_hint="--resume") from None
    except DemoReplayError as exc:
        typer.echo(str(exc), err=True)
        code = 1
    except StoreBusyError:
        typer.echo("Another process is using this database", err=True)
        code = 1
    except ConfigurationError as exc:
        raise typer.BadParameter(str(exc)) from None
    except (
        OSError,
        sqlite3.Error,
        SQLAlchemyError,
        RPCError,
        RuntimeError,
        ValueError,
    ) as exc:
        # External errors may include credentials, private text or SQL parameters.
        typer.echo(f"Investigation failed ({type(exc).__name__})", err=True)
        terminal.resume_hint()
        code = 1
    raise typer.Exit(code)
