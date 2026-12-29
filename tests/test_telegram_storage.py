import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import URL, create_engine

from netira.domain import (
    ChannelSnapshot,
    MessageEntity,
    MessageSnapshot,
    PollSnapshot,
    PollText,
    PostSnapshot,
    RunStatus,
    StepStatus,
)
from netira.storage import BudgetExhaustedError, StateError, open_store

OBSERVED = datetime(2026, 12, 12, tzinfo=UTC)


@pytest.mark.parametrize("revision", ["0001_collection", "0005_reporting"])
def test_upgrade_preserves_an_old_forward(tmp_path: Path, revision: str) -> None:
    path = tmp_path / "netira.sqlite3"
    engine = create_engine(URL.create("sqlite", database=str(path)))
    run_id = uuid4()
    try:
        with engine.begin() as conn:
            config = Config(attributes={"connection": conn})
            config.set_main_option("script_location", "netira.storage:migrations")
            command.upgrade(config, revision)
            conn.exec_driver_sql(
                """INSERT INTO runs (id, seed_input, post_limit, status, created_at)
                VALUES (?, '@news', 50, 'COMPLETED', ?)""",
                (run_id.hex, OBSERVED.date().isoformat()),
            )
            conn.exec_driver_sql("INSERT INTO channels VALUES (123)")
            conn.exec_driver_sql(
                """INSERT INTO run_steps
                (run_id, role, target, resolved_channel_id, status, attempt_count)
                VALUES (?, 'SEED', 'news', 123, 'COMPLETED', 1)""",
                (run_id.hex,),
            )
            conn.exec_driver_sql(
                """INSERT INTO channel_snapshots
                (id, run_id, channel_id, title, observed_at)
                VALUES (1, ?, 123, 'News', ?)""",
                (run_id.hex, OBSERVED.date().isoformat()),
            )
            conn.exec_driver_sql("INSERT INTO post_snapshots VALUES (1, 7, 0, NULL)")
            conn.exec_driver_sql(
                """INSERT INTO message_snapshots
                (channel_snapshot_id, message_id, first_message_id, position,
                 published_at, text, is_forwarded, forward_channel_id, entities)
                VALUES (1, 7, 7, 0, ?, 'Original', 1, 45, '[]')""",
                (OBSERVED.date().isoformat(),),
            )
    finally:
        engine.dispose()

    with open_store(tmp_path) as store:
        run = store.get_run(run_id)
        assert run.status == RunStatus.COMPLETED
        assert run.telegram_request_limit == 60
        assert run.telegram_requests_used == 0
        snapshot = store.load_channel_snapshot(run_id, 123)
        assert snapshot.posts[0].messages == (
            MessageSnapshot(
                7, OBSERVED, "Original", is_forwarded=True, forward_channel_id=45
            ),
        )
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("UPDATE runs SET telegram_requests_used = 61")
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("UPDATE runs SET telegram_request_limit = 0")


def test_poll_keeps_its_own_text_and_entities(tmp_path: Path) -> None:
    poll = PollSnapshot(
        PollText("Question", (MessageEntity("bold", 0, 8),)),
        (
            PollText("First", (MessageEntity("text_url", 0, 5, "https://t.me/news"),)),
            PollText("Second"),
        ),
    )
    post = PostSnapshot((MessageSnapshot(2, OBSERVED, "Caption", poll=poll),))
    original = ChannelSnapshot(1, OBSERVED, "News", posts=(post,))
    with open_store(tmp_path) as store:
        run = store.create_run("@news")
        attempt = store.start_step(run.seed_step_id)
        store.bind_channel(attempt, 1)
        store.complete_collection(attempt, original)

    with open_store(tmp_path) as store:
        assert store.load_channel_snapshot(run.id, 1) == original


@pytest.mark.parametrize("limit", [0, -1, True])
def test_invalid_request_limit(tmp_path: Path, limit: int) -> None:
    with open_store(tmp_path) as store, pytest.raises(ValueError):
        store.create_run("@news", telegram_request_limit=limit)


def test_reservations_cannot_exceed_or_replenish_a_run_limit(tmp_path: Path) -> None:
    with open_store(tmp_path) as store:
        run = store.create_run("@news", telegram_request_limit=3)
        attempt = store.start_step(run.seed_step_id)

        def reserve() -> int:
            try:
                return store.reserve_telegram_request(attempt)
            except BudgetExhaustedError:
                return 0

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = [pool.submit(reserve) for _ in range(6)]
        assert sorted(f.result() for f in results) == [0, 0, 0, 1, 2, 3]

    with open_store(tmp_path) as store:
        saved = store.resume_run(run.id)
        assert saved.telegram_request_limit == saved.telegram_requests_used == 3
        retry = store.start_step(run.seed_step_id)
        with pytest.raises(StateError):
            store.reserve_telegram_request(attempt)
        with pytest.raises(BudgetExhaustedError):
            store.reserve_telegram_request(retry)
        store.exhaust_budget(retry)
        assert store.get_run(run.id).status == RunStatus.FAILED
        assert store.get_step(run.seed_step_id).error_code == "BUDGET_EXHAUSTED"


def test_exhaustion_preserves_finished_steps_and_previous_failures(
    tmp_path: Path,
) -> None:
    with open_store(tmp_path) as store:
        run = store.create_run("@news", telegram_request_limit=1)
        seed = store.start_step(run.seed_step_id)
        with pytest.raises(StateError):
            store.exhaust_budget(seed)
        store.reserve_telegram_request(seed)
        store.bind_channel(seed, 17)
        saved = ChannelSnapshot(17, OBSERVED, "News")
        store.complete_collection(seed, saved)
        previous = store.add_selected_step(run.id, "@gone")
        failed = store.fail_collection(store.start_step(previous.id), "NOT_FOUND")
        active = store.start_step(store.add_selected_step(run.id, "id:83").id)
        pending = store.add_selected_step(run.id, "@next")
        store.exhaust_budget(active)

        assert store.get_run(run.id).status == RunStatus.PARTIAL
        assert store.get_step(previous.id) == failed
        assert store.load_channel_snapshot(run.id, 17) == saved
        for step_id in (active.step_id, pending.id):
            step = store.get_step(step_id)
            assert step.status == StepStatus.FAILED
            assert step.error_code == "BUDGET_EXHAUSTED"
            assert step.finished_at is not None


def test_failed_targets_still_count_towards_selection_limit(tmp_path: Path) -> None:
    with open_store(tmp_path) as store:
        run = store.create_run("@seed")
        for name in ("id:11", "@two", "@three", "@four", "@five"):
            step = store.add_selected_step(run.id, name)
            store.fail_collection(store.start_step(step.id), "NOT_FOUND")
        assert store.add_selected_step(run.id, "id:11").target == "id:11"
        with pytest.raises(StateError):
            store.add_selected_step(run.id, "@six")
        assert len(store.list_steps(run.id)) == 6


def test_flood_deadline_survives_interruption_and_is_method_specific(
    tmp_path: Path,
) -> None:
    deadline = datetime.now(timezone(timedelta(hours=3))) + timedelta(hours=5)
    with open_store(tmp_path) as store:
        run = store.create_run("@news")
        attempt = store.start_step(run.seed_step_id)
        store.interrupt_for_flood(attempt, "resolve", deadline)
        assert store.get_run(run.id).status == RunStatus.INTERRUPTED
        step = store.get_step(attempt.step_id)
        assert step.status == StepStatus.FAILED
        assert step.error_code == "FLOOD_WAIT"
        assert step.retry_after_utc == deadline

    with open_store(tmp_path) as store:
        store.create_run("@other")
        store.record_cooldown("resolve", deadline - timedelta(hours=1))
        assert store.get_cooldown("resolve") == deadline
        assert store.get_cooldown("history") is None
        store.record_cooldown("resolve", deadline + timedelta(hours=1))
        assert store.get_cooldown("resolve") == deadline + timedelta(hours=1)
        store.resume_run(run.id)
        with pytest.raises(StateError):
            store.start_step(run.seed_step_id)


def test_stale_attempt_cannot_interrupt_a_retry(tmp_path: Path) -> None:
    with open_store(tmp_path) as store:
        run = store.create_run("@news")
        stale = store.start_step(run.seed_step_id)
        store.fail_collection(stale, "TIMEOUT")
        retry = store.start_step(run.seed_step_id)
        with pytest.raises(StateError):
            store.interrupt_for_flood(stale, "history", OBSERVED)
        assert store.get_cooldown("history") is None
        assert store.reserve_telegram_request(retry) == 1
