import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import URL, create_engine

from netira.domain import RunStatus
from netira.storage import (
    BudgetExhaustedError,
    NotFoundError,
    StateError,
    open_store,
)


def test_upgrade_adds_an_unused_model_budget_to_an_existing_run(tmp_path: Path) -> None:
    path = tmp_path / "netira.sqlite3"
    engine = create_engine(URL.create("sqlite", database=str(path)))
    run_id = uuid4()
    try:
        with engine.begin() as conn:
            config = Config(attributes={"connection": conn})
            config.set_main_option("script_location", "netira.storage:migrations")
            command.upgrade(config, "0002_telegram")
            conn.exec_driver_sql(
                """INSERT INTO runs
                (id, seed_input, post_limit, status, created_at,
                 telegram_request_limit, telegram_requests_used)
                VALUES (?, '@news', 50, 'INTERRUPTED', '2026-12-12', 8, 3)""",
                (run_id.hex,),
            )
            conn.exec_driver_sql(
                """INSERT INTO run_steps
                (run_id, role, target, status, attempt_count)
                VALUES (?, 'SEED', 'news', 'PENDING', 0)""",
                (run_id.hex,),
            )
    finally:
        engine.dispose()

    with open_store(tmp_path) as store:
        run = store.resume_run(run_id)
        assert (run.telegram_request_limit, run.telegram_requests_used) == (8, 3)
        assert (run.llm_request_limit, run.llm_requests_used) == (40, 0)
        assert store.reserve_llm_request(run.id) == 1

    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("UPDATE runs SET llm_requests_used = 41")
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("UPDATE runs SET llm_requests_used = -1")
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("UPDATE runs SET llm_request_limit = 0, llm_requests_used = 0")


@pytest.mark.parametrize("limit", [0, -1, True])
def test_invalid_llm_request_limit(tmp_path: Path, limit: int) -> None:
    with open_store(tmp_path) as store, pytest.raises(ValueError):
        store.create_run("@news", llm_request_limit=limit)


def test_charge_survives_unknown_outcome_and_resume(tmp_path: Path) -> None:
    with open_store(tmp_path) as store:
        run = store.create_run("@news", llm_request_limit=2)
        assert store.reserve_llm_request(run.id) == 1

    with open_store(tmp_path) as store:
        with pytest.raises(StateError):
            store.reserve_llm_request(run.id)
        saved = store.resume_run(run.id)
        assert (saved.llm_request_limit, saved.llm_requests_used) == (2, 1)
        assert store.reserve_llm_request(run.id) == 2
        with pytest.raises(BudgetExhaustedError):
            store.reserve_llm_request(run.id)
        assert store.get_run(run.id).status == RunStatus.RUNNING
        attempt = store.start_step(run.seed_step_id)
        assert store.reserve_telegram_request(attempt) == 1


def test_only_the_requested_running_run_is_charged(tmp_path: Path) -> None:
    with open_store(tmp_path) as store:
        run = store.create_run("@news")
        other = store.create_run("@other")
        assert (run.llm_request_limit, run.llm_requests_used) == (40, 0)
        store.finish_run(other.id, RunStatus.FAILED)
        with pytest.raises(StateError):
            store.reserve_llm_request(other.id)
        with pytest.raises(NotFoundError):
            store.reserve_llm_request(uuid4())
        assert store.reserve_llm_request(run.id) == 1
        assert store.get_run(other.id).llm_requests_used == 0


def test_concurrent_reservations_cannot_overspend(tmp_path: Path) -> None:
    with open_store(tmp_path) as store:
        run = store.create_run("@news", llm_request_limit=3)

        def reserve() -> int:
            try:
                return store.reserve_llm_request(run.id)
            except BudgetExhaustedError:
                return 0

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = [pool.submit(reserve) for _ in range(6)]
        assert sorted(f.result() for f in results) == [0, 0, 0, 1, 2, 3]
        assert store.get_run(run.id).llm_requests_used == 3
