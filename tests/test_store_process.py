import multiprocessing
from datetime import UTC, datetime
from multiprocessing.connection import Connection
from pathlib import Path
from uuid import UUID

import pytest

from netira.domain import ChannelSnapshot, RunStatus, StepStatus
from netira.storage import StoreBusyError, open_store


def collect_until_killed(data_dir: Path, ready: Connection) -> None:
    with ready, open_store(data_dir) as store:
        run = store.create_run("@seed", post_limit=7)
        seed = store.start_step(run.seed_step_id)
        store.bind_channel(seed, 101)
        store.complete_collection(
            seed,
            ChannelSnapshot(
                channel_id=101, observed_at=datetime.now(UTC), title="Seed"
            ),
        )
        selected = store.add_selected_step(run.id, "@selected")
        attempt = store.start_step(selected.id)
        store.bind_channel(attempt, 202)
        ready.send(run.id)
        ready.poll(30)


def test_exclusive_writer_and_recovery_after_process_death(tmp_path: Path) -> None:
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    writer = ctx.Process(target=collect_until_killed, args=(tmp_path, child))
    writer.start()
    child.close()
    try:
        assert parent.poll(30), "Timed out waiting for the first writer"
        run_id: UUID = parent.recv()
        with pytest.raises(StoreBusyError), open_store(tmp_path):
            pytest.fail("A second writer entered the same data directory")
        assert writer.is_alive()
    finally:
        writer.kill()
        writer.join(timeout=10)
        parent.close()
        writer.close()

    with open_store(tmp_path) as store:
        assert store.get_run(run_id).status == RunStatus.INTERRUPTED
        assert store.resume_run(run_id).post_limit == 7
        seed, selected = store.list_steps(run_id)
        assert seed.status == StepStatus.COMPLETED
        assert store.load_channel_snapshot(run_id, 101).title == "Seed"
        assert selected.status == StepStatus.PENDING
        assert selected.resolved_channel_id == 202
        assert store.start_step(selected.id).number == 2
