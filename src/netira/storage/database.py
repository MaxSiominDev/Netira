import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import portalocker
from alembic import command
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import URL, create_engine, event, inspect
from sqlalchemy.engine import Connection

from .errors import SchemaError, StoreBusyError
from .run_store import RunStore


def _configure_sqlite(db: sqlite3.Connection, record: object) -> None:
    db.execute("PRAGMA foreign_keys=ON")
    # Include DDL in the migration transaction, even on SQLite.
    db.autocommit = False


def _upgrade(connection: Connection) -> None:
    config = Config(attributes={"connection": connection})
    config.set_main_option("script_location", "netira.storage:migrations")
    scripts = ScriptDirectory.from_config(config)
    heads = MigrationContext.configure(connection).get_current_heads()
    if not heads and inspect(connection).get_table_names():
        raise SchemaError("Cannot migrate an unversioned database")
    known = {script.revision for script in scripts.walk_revisions()}
    if not set(heads) <= known:
        raise SchemaError(f"Unknown database revision: {heads}")
    command.upgrade(config, "head")


@contextmanager
def open_store(data_dir: Path) -> Iterator[RunStore]:
    data_dir.mkdir(parents=True, exist_ok=True)
    with (data_dir / "netira.lock").open("a") as lock:
        try:
            portalocker.lock(
                lock,
                portalocker.LockFlags.EXCLUSIVE | portalocker.LockFlags.NON_BLOCKING,
            )
        except portalocker.exceptions.AlreadyLocked as exc:
            raise StoreBusyError("Another process is using this database") from exc

        url = URL.create("sqlite", database=str(data_dir / "netira.sqlite3"))
        engine = create_engine(url, connect_args={"autocommit": True})
        event.listen(engine, "connect", _configure_sqlite)
        try:
            with engine.begin() as connection:
                _upgrade(connection)
            store = RunStore(engine)
            try:
                store._recover()
                yield store
            finally:
                store._close()
        finally:
            engine.dispose()
