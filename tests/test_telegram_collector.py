import asyncio
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest

from netira.domain import (
    Attempt,
    ChannelSnapshot,
    MessageSnapshot,
    RunStatus,
    StepStatus,
)
from netira.extraction import extract_candidates
from netira.metrics import calculate_metrics
from netira.storage import (
    BudgetExhaustedError,
    NotFoundError,
    RunStore,
    StateError,
    open_store,
)
from netira.telegram.collector import TelegramCollector
from netira.telegram.errors import AuthenticationError, CollectionError
from netira.telegram.reader import HistoryItem, HistoryPage

NOW = datetime(2026, 12, 1, tzinfo=UTC)


def item(number: int, album: int | None = None, text: str | None = None) -> HistoryItem:
    return HistoryItem(number, MessageSnapshot(number, NOW, text=text), album)


class History:
    def __init__(self, store: RunStore, *pages: tuple[HistoryItem, ...]):
        self.store = store
        self.pages = iter(pages)
        self.offsets: list[int] = []
        self.resolved: list[str | int] = []
        self.channel_id = 123

    async def resolve_channel(self, attempt: Attempt, target: str | int) -> int:
        self.store.reserve_telegram_request(attempt)
        self.resolved.append(target)
        return self.channel_id

    async def get_channel_details(
        self, attempt: Attempt, channel_id: int
    ) -> ChannelSnapshot:
        self.store.reserve_telegram_request(attempt)
        return ChannelSnapshot(channel_id, NOW, "Synthetic")

    async def get_history(
        self, attempt: Attempt, channel_id: int, offset_id: int
    ) -> HistoryPage:
        self.store.reserve_telegram_request(attempt)
        self.offsets.append(offset_id)
        return HistoryPage(next(self.pages))


@pytest.fixture
def store(tmp_path: Path) -> Iterator[RunStore]:
    with open_store(tmp_path) as store:
        yield store


def test_split_album_and_seed_evidence_round_trip(tmp_path: Path) -> None:
    with open_store(tmp_path) as store:
        run = store.create_run("@seed", post_limit=2, telegram_request_limit=4)
        reader = History(
            store,
            (item(10, text="Read @example"), HistoryItem(9), item(8, 77)),
            (item(8, 77), item(7, 77, "https://t.me/Example/4"), item(6)),
        )
        collector = TelegramCollector(store, reader)
        sample = asyncio.run(collector.collect_step(run.seed_step_id))
        assert reader.offsets == [0, 8]
        assert [p.first_message_id for p in sample.posts] == [10, 7]
        assert [m.message_id for m in sample.posts[1].messages] == [8, 7]
        assert store.get_run(run.id).telegram_requests_used == 4
        assert store.get_step(run.seed_step_id).status == StepStatus.COMPLETED
        assert asyncio.run(collector.collect_step(run.seed_step_id)) == sample

    with open_store(tmp_path) as store:
        saved = store.load_channel_snapshot(run.id, 123)
        assert saved == sample
        (candidate,) = extract_candidates(saved)
        assert candidate.target == "example"
        assert candidate.distinct_post_count == 2
        assert calculate_metrics(saved).text_coverage == 1


def test_service_only_page_advances_and_end_confirms_empty_sample(
    store: RunStore,
) -> None:
    run = store.create_run("@seed")
    reader = History(store, (HistoryItem(4), HistoryItem(3)), ())
    sample = asyncio.run(
        TelegramCollector(store, reader).collect_step(run.seed_step_id)
    )
    assert not sample.posts
    assert reader.offsets == [0, 3]
    assert store.get_step(run.seed_step_id).status == StepStatus.COMPLETED


def test_last_album_at_end_of_short_history(store: RunStore) -> None:
    run = store.create_run("@seed")
    reader = History(store, (item(8, 7), item(5, 7)), ())
    sample = asyncio.run(
        TelegramCollector(store, reader).collect_step(run.seed_step_id)
    )
    assert len(sample.posts) == 1
    assert sample.posts[0].grouped_id == 7


def test_repeated_page_cannot_spin_or_publish_partial_data(store: RunStore) -> None:
    run = store.create_run("@seed")
    reader = History(store, (item(3),), (item(3),))
    with pytest.raises(CollectionError, match="HISTORY_STALLED"):
        asyncio.run(TelegramCollector(store, reader).collect_step(run.seed_step_id))
    assert store.get_step(run.seed_step_id).error_code == "HISTORY_STALLED"
    assert reader.offsets == [0, 3]
    with pytest.raises(NotFoundError):
        store.load_channel_snapshot(run.id, 123)


def test_budget_does_not_truncate_album_or_reset_on_resume(tmp_path: Path) -> None:
    with open_store(tmp_path) as store:
        run = store.create_run("@seed", post_limit=1, telegram_request_limit=3)
        reader = History(store, (item(10, 77),), (item(9, 77),))
        with pytest.raises(BudgetExhaustedError):
            asyncio.run(TelegramCollector(store, reader).collect_step(run.seed_step_id))
        assert store.get_run(run.id).status == RunStatus.FAILED
        assert store.get_step(run.seed_step_id).error_code == "BUDGET_EXHAUSTED"
        with pytest.raises(NotFoundError):
            store.load_channel_snapshot(run.id, 123)
    with open_store(tmp_path) as store:
        store.resume_run(run.id)
        reader = History(store)
        with pytest.raises(BudgetExhaustedError):
            asyncio.run(TelegramCollector(store, reader).collect_step(run.seed_step_id))
        assert reader.resolved == []


def test_only_seed_neighbors_can_be_collected(store: RunStore) -> None:
    run = store.create_run("@seed", post_limit=1)
    reader = History(store, (item(5, text="@neighbor"),), (item(4, text="@distant"),))
    collector = TelegramCollector(store, reader)
    asyncio.run(collector.collect_step(run.seed_step_id))
    reader.channel_id = 456
    neighbor = store.add_selected_step(run.id, "neighbor")
    asyncio.run(collector.collect_step(neighbor.id))
    distant = store.add_selected_step(run.id, "distant")
    with pytest.raises(CollectionError, match="NOT_SEED_CANDIDATE"):
        asyncio.run(collector.collect_step(distant.id))
    assert reader.resolved == ["seed", "neighbor"]


def test_numeric_forward_and_alias_share_history(store: RunStore) -> None:
    run = store.create_run("@seed", post_limit=1)
    forward = MessageSnapshot(
        5, NOW, text="@alias", is_forwarded=True, forward_channel_id=456
    )
    reader = History(store, (HistoryItem(5, forward),), (item(4),))
    collector = TelegramCollector(store, reader)
    asyncio.run(collector.collect_step(run.seed_step_id))
    reader.channel_id = 456
    by_id = store.add_selected_step(run.id, "id:456")
    by_name = store.add_selected_step(run.id, "@alias")
    first = asyncio.run(collector.collect_step(by_id.id))
    assert asyncio.run(collector.collect_step(by_name.id)) == first
    assert reader.resolved == ["seed", 456, "alias"]
    assert reader.offsets == [0, 0]


def test_retry_cannot_silently_change_identity(store: RunStore) -> None:
    run = store.create_run("@seed")
    attempt = store.start_step(run.seed_step_id)
    store.bind_channel(attempt, 999)
    store.fail_collection(attempt, "TIMEOUT")
    reader = History(store)
    with pytest.raises(CollectionError, match="CHANNEL_ID_CHANGED"):
        asyncio.run(TelegramCollector(store, reader).collect_step(run.seed_step_id))
    assert store.get_step(run.seed_step_id).resolved_channel_id == 999
    assert reader.resolved == [999]


def test_selected_step_stays_pending_until_seed_is_complete(store: RunStore) -> None:
    run = store.create_run("@seed")
    selected = store.add_selected_step(run.id, "neighbor")
    reader = History(store)
    with pytest.raises(StateError):
        asyncio.run(TelegramCollector(store, reader).collect_step(selected.id))
    assert store.get_step(selected.id) == selected
    assert reader.resolved == []


def test_exhaustion_after_seed_keeps_observation_and_fails_pending_targets(
    store: RunStore,
) -> None:
    run = store.create_run("@seed", post_limit=1, telegram_request_limit=3)
    reader = History(store, (item(5, text="@neighbor @other"),))
    collector = TelegramCollector(store, reader)
    seed = asyncio.run(collector.collect_step(run.seed_step_id))
    first = store.add_selected_step(run.id, "neighbor")
    second = store.add_selected_step(run.id, "other")
    with pytest.raises(BudgetExhaustedError):
        asyncio.run(collector.collect_step(first.id))
    assert reader.resolved == ["seed"]
    assert store.get_run(run.id).status == RunStatus.PARTIAL
    assert store.get_step(second.id).error_code == "BUDGET_EXHAUSTED"
    assert asyncio.run(collector.collect_step(run.seed_step_id)) == seed


def test_oldest_id_completes_an_album_on_the_last_allowed_request(
    store: RunStore,
) -> None:
    run = store.create_run("@seed", telegram_request_limit=3)
    reader = History(store, (item(2, 77), item(1, 77)))
    sample = asyncio.run(
        TelegramCollector(store, reader).collect_step(run.seed_step_id)
    )
    assert [p.first_message_id for p in sample.posts] == [1]
    assert reader.offsets == [0]


def test_cancelled_read_can_resume_by_pinned_id(store: RunStore) -> None:
    class InterruptedHistory(History):
        async def get_history(
            self, attempt: Attempt, channel_id: int, offset_id: int
        ) -> HistoryPage:
            self.store.reserve_telegram_request(attempt)
            raise asyncio.CancelledError

    run = store.create_run("@seed", post_limit=1)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(
            TelegramCollector(store, InterruptedHistory(store)).collect_step(
                run.seed_step_id
            )
        )
    assert store.get_run(run.id).status == RunStatus.INTERRUPTED
    store.resume_run(run.id)
    reader = History(store, (item(4),))
    asyncio.run(TelegramCollector(store, reader).collect_step(run.seed_step_id))
    assert reader.resolved == [123]
    assert store.get_run(run.id).telegram_requests_used == 6


def test_loss_of_authorization_stops_the_run(store: RunStore) -> None:
    class Unauthorized(History):
        async def resolve_channel(self, attempt: Attempt, target: str | int) -> int:
            raise AuthenticationError("Session expired")

    run = store.create_run("@seed")
    with pytest.raises(AuthenticationError):
        asyncio.run(
            TelegramCollector(store, Unauthorized(store)).collect_step(run.seed_step_id)
        )
    assert store.get_run(run.id).status == RunStatus.FAILED
    assert store.get_step(run.seed_step_id).error_code == "AUTHENTICATION_FAILED"


def test_invalid_seed_fails_without_issuing_a_request(store: RunStore) -> None:
    run = store.create_run("t.me/+private")
    reader = History(store)
    with pytest.raises(CollectionError, match="INVALID_USERNAME"):
        asyncio.run(TelegramCollector(store, reader).collect_step(run.seed_step_id))
    assert store.get_step(run.seed_step_id).status == StepStatus.FAILED
    assert store.get_run(run.id).telegram_requests_used == 0
