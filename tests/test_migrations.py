import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from sqlalchemy import event
from sqlalchemy.engine import Engine

from netira.storage import SchemaError, open_store


def test_interrupted_migration_can_be_restarted(tmp_path: Path) -> None:
    def interrupt_ddl(
        connection: object, cursor: object, statement: str, *args: object
    ) -> None:
        if statement.lstrip().startswith("CREATE TABLE runs"):
            raise InterruptedError("Stopped after creating runs")

    event.listen(Engine, "after_cursor_execute", interrupt_ddl)
    try:
        with (
            pytest.raises(InterruptedError, match="creating runs"),
            open_store(tmp_path),
        ):
            pytest.fail("Migration should have been interrupted")
    finally:
        event.remove(Engine, "after_cursor_execute", interrupt_ddl)

    with open_store(tmp_path) as store:
        assert store.create_run("@example").post_limit == 50


def test_first_open_migrates_and_second_open_preserves_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    data_dir = tmp_path / "café 100% #1"
    with open_store(data_dir) as store:
        run = store.create_run("@example")

    with closing(sqlite3.connect(data_dir / "netira.sqlite3")) as db:
        tables = {
            name
            for (name,) in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        assert {
            "runs",
            "channels",
            "run_steps",
            "channel_snapshots",
            "post_snapshots",
            "message_snapshots",
            "alembic_version",
        } <= tables
        assert db.execute("SELECT version_num FROM alembic_version").fetchone()

    with open_store(data_dir) as store:
        assert store.get_run(run.id).seed == run.seed


def test_unversioned_database_is_left_untouched(tmp_path: Path) -> None:
    path = tmp_path / "netira.sqlite3"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE unrelated (id INTEGER PRIMARY KEY)")
    before = path.read_bytes()

    with pytest.raises(SchemaError), open_store(tmp_path):
        pytest.fail("A foreign database was accepted")

    assert path.read_bytes() == before


def test_unknown_revision_is_preserved_and_startup_releases_lock(
    tmp_path: Path,
) -> None:
    path = tmp_path / "netira.sqlite3"
    with open_store(tmp_path) as store:
        run = store.create_run("@example")
    with closing(sqlite3.connect(path)) as db, db:
        revision = db.execute("SELECT version_num FROM alembic_version").fetchone()[0]
        db.execute("UPDATE alembic_version SET version_num = 'future_revision'")

    with pytest.raises(SchemaError), open_store(tmp_path):
        pytest.fail("An unknown schema was accepted")

    with closing(sqlite3.connect(path)) as db, db:
        assert db.execute("SELECT version_num FROM alembic_version").fetchall() == [
            ("future_revision",)
        ]
        db.execute("UPDATE alembic_version SET version_num = ?", (revision,))
    with open_store(tmp_path) as store:
        assert store.get_run(run.id).seed == run.seed
