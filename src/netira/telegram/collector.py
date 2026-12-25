import asyncio
import logging
from dataclasses import replace

from netira.domain import (
    Attempt,
    ChannelSnapshot,
    MessageSnapshot,
    PostSnapshot,
    RunStatus,
    RunStep,
    StepRole,
    StepStatus,
)
from netira.domain.candidate import is_handle
from netira.extraction import extract_candidates
from netira.storage import BudgetExhaustedError, RunStore, StateError

from .errors import AuthenticationError, CollectionError, FloodWait
from .reader import TelegramReader

logger = logging.getLogger(__name__)


class TelegramCollector:
    def __init__(self, store: RunStore, reader: TelegramReader):
        self._store = store
        self._reader = reader
        self._lock = asyncio.Lock()

    def _saved(self, step: RunStep) -> ChannelSnapshot:
        if step.status != StepStatus.COMPLETED or step.resolved_channel_id is None:
            raise StateError("A completed channel observation is required")
        return self._store.load_channel_snapshot(step.run_id, step.resolved_channel_id)

    @staticmethod
    def _target(target: str, seed: ChannelSnapshot | None) -> str | int:
        if seed is not None:
            if not any(c.target == target for c in extract_candidates(seed)):
                raise CollectionError("NOT_SEED_CANDIDATE")
            if target.startswith("id:"):
                return int(target[3:])
        if not is_handle(target):
            raise CollectionError("INVALID_USERNAME")
        return target

    async def collect_step(self, step_id: int) -> ChannelSnapshot:
        async with self._lock:
            step = self._store.get_step(step_id)
            if step.status == StepStatus.COMPLETED:
                return self._saved(step)
            run = self._store.get_run(step.run_id)
            seed = None
            if step.role == StepRole.SELECTED:
                seed = self._saved(self._store.get_step(run.seed_step_id))
            attempt = self._store.start_step(step_id)
            try:
                target = self._target(step.target, seed)
                return await self._collect(attempt, step, target, run.post_limit)
            except FloodWait:
                # The executor persisted both the deadline and the interruption
                raise
            except BudgetExhaustedError:
                self._store.exhaust_budget(attempt)
                raise
            except asyncio.CancelledError:
                self._store.finish_run(run.id, RunStatus.INTERRUPTED)
                raise
            except AuthenticationError:
                self._store.fail_collection(attempt, "AUTHENTICATION_FAILED")
                self._store.finish_run(run.id, RunStatus.FAILED)
                raise
            except CollectionError as exc:
                logger.warning("Collection failed step=%d error=%s", step_id, exc.code)
                self._store.fail_collection(attempt, exc.code)
                if step.role == StepRole.SEED:
                    self._store.finish_run(run.id, RunStatus.FAILED)
                raise

    async def _collect(
        self, attempt: Attempt, step: RunStep, target: str | int, limit: int
    ) -> ChannelSnapshot:
        lookup = step.resolved_channel_id or target
        channel_id = await self._reader.resolve_channel(attempt, lookup)
        if isinstance(lookup, int) and lookup != channel_id:
            raise CollectionError("CHANNEL_ID_CHANGED")
        bound = self._store.bind_channel(attempt, channel_id)
        if bound.status == StepStatus.COMPLETED:
            return self._saved(bound)

        details = await self._reader.get_channel_details(attempt, channel_id)
        if details.channel_id != channel_id:
            raise CollectionError("CHANNEL_ID_CHANGED")
        posts = await self._read_posts(attempt, channel_id, limit)
        snapshot = replace(details, posts=posts)
        self._store.complete_collection(attempt, snapshot)
        logger.info("Collection completed step=%d posts=%d", step.id, len(posts))
        return snapshot

    async def _read_posts(
        self, attempt: Attempt, channel_id: int, limit: int
    ) -> tuple[PostSnapshot, ...]:
        posts: list[PostSnapshot] = []
        album: list[MessageSnapshot] = []
        group_id: int | None = None
        offset = 0

        while True:
            page = await self._reader.get_history(attempt, channel_id, offset)
            previous_offset = offset
            for item in page.items:
                if offset and item.message_id >= offset:
                    continue
                offset = item.message_id
                if item.message is None:
                    continue

                # A page boundary alone cannot prove that the last album is complete
                if album and item.grouped_id != group_id:
                    posts.append(PostSnapshot(tuple(album), group_id))
                    album.clear()
                    if len(posts) == limit:
                        return tuple(posts)

                group_id = item.grouped_id
                if group_id is not None:
                    album.append(item.message)
                else:
                    posts.append(PostSnapshot((item.message,)))
                    if len(posts) == limit:
                        return tuple(posts)

            if not page.items or page.complete or offset == 1:
                if album:
                    posts.append(PostSnapshot(tuple(album), group_id))
                return tuple(posts)
            if previous_offset == offset:
                raise CollectionError("HISTORY_STALLED")
