from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast
from uuid import uuid4

import pytest

from netira.domain import ChannelSnapshot, RunStatus, StepRole, StepStatus
from netira.storage import NotFoundError, RunStore, StateError, open_store


@pytest.fixture
def store(tmp_path: Path) -> Iterator[RunStore]:
    with open_store(tmp_path) as store:
        yield store


def complete_seed(store: RunStore, step_id: int) -> None:
    attempt = store.start_step(step_id)
    store.bind_channel(attempt, 17)
    store.complete_collection(attempt, ChannelSnapshot(17, datetime.now(UTC), "News"))


def test_new_run_starts_with_one_pending_seed(store: RunStore) -> None:
    run = store.create_run("@News")
    other = store.create_run("@News", post_limit=200)

    assert run.id != other.id
    assert run.seed == "@News"
    assert run.created_at.tzinfo == UTC
    assert run.status == RunStatus.RUNNING
    assert run.post_limit == 50
    assert store.get_run(other.id).post_limit == 200
    (step,) = store.list_steps(run.id)
    assert step.run_id == run.id
    assert step.id == run.seed_step_id
    assert step.role == StepRole.SEED
    assert step.status == StepStatus.PENDING
    assert step.attempt_count == 0
    assert step.resolved_channel_id is None


@pytest.mark.parametrize("limit", [0, -1, True])
def test_bad_limit(store: RunStore, limit: int) -> None:
    with pytest.raises(ValueError):
        store.create_run("@news", post_limit=limit)


def test_unknown_ids(store: RunStore) -> None:
    missing = uuid4()
    with pytest.raises(NotFoundError):
        store.get_run(missing)
    with pytest.raises(NotFoundError):
        store.list_steps(missing)
    with pytest.raises(NotFoundError):
        store.start_step(101)


def test_second_handle_can_share_an_observation(store: RunStore) -> None:
    run = store.create_run("@news")
    complete_seed(store, run.seed_step_id)
    selected = store.add_selected_step(run.id, "@Second")
    assert store.add_selected_step(run.id, "@second") == selected
    assert len(store.list_steps(run.id)) == 2

    attempt = store.start_step(selected.id)
    step = store.bind_channel(attempt, 17)
    assert step.role == StepRole.SELECTED
    assert step.status == StepStatus.COMPLETED
    assert step.resolved_channel_id == 17
    with pytest.raises(StateError):
        store.fail_collection(attempt, "TIMEOUT")
    store.finish_run(run.id, RunStatus.COMPLETED)


def test_stale_results_cannot_overwrite_a_retry(store: RunStore) -> None:
    run = store.create_run("@news")
    first = store.start_step(run.seed_step_id)
    store.bind_channel(first, 17)
    failed = store.fail_collection(first, "TIMEOUT")
    assert failed.error_code == "TIMEOUT"
    assert failed.finished_at is not None
    assert failed.status == StepStatus.FAILED

    attempt = store.start_step(run.seed_step_id)
    (step,) = store.list_steps(run.id)
    assert step.attempt_count == attempt.number == 2
    assert step.resolved_channel_id == 17
    assert step.error_code is None
    assert step.finished_at is None
    assert step.started_at is not None

    observation = ChannelSnapshot(17, datetime.now(UTC), "News")
    with pytest.raises(StateError):
        store.bind_channel(attempt, 18)
    with pytest.raises(StateError):
        store.complete_collection(first, observation)
    with pytest.raises(StateError):
        store.fail_collection(first, "LATE_ERROR")
    store.complete_collection(attempt, observation)
    with pytest.raises(StateError):
        store.complete_collection(attempt, observation)
    with pytest.raises(StateError):
        store.start_step(run.seed_step_id)


@pytest.mark.parametrize("channel_id", [0, True, False])
def test_invalid_channel_id_cannot_bind_or_reuse_a_snapshot(
    store: RunStore, channel_id: int
) -> None:
    run = store.create_run("@news")
    attempt = store.start_step(run.seed_step_id)
    with pytest.raises(ValueError):
        store.bind_channel(attempt, channel_id)
    (step,) = store.list_steps(run.id)
    assert step.resolved_channel_id is None
    assert step.status == StepStatus.RUNNING
    store.bind_channel(attempt, 1)
    store.complete_collection(attempt, ChannelSnapshot(1, datetime.now(UTC), "News"))
    with pytest.raises(ValueError):
        store.load_channel_snapshot(run.id, channel_id)


def test_identity_must_be_resolved_before_saving(store: RunStore) -> None:
    run = store.create_run("@news")
    attempt = store.start_step(run.seed_step_id)
    observation = ChannelSnapshot(17, datetime.now(UTC), "News")
    with pytest.raises(StateError):
        store.complete_collection(attempt, observation)
    store.bind_channel(attempt, 18)
    with pytest.raises(StateError):
        store.complete_collection(attempt, observation)
    with pytest.raises(NotFoundError):
        store.load_channel_snapshot(run.id, 17)


@pytest.mark.parametrize("value", ["COMPLETED", "unknown"])
def test_raw_status_cannot_bypass_run_transition_checks(
    store: RunStore, value: str
) -> None:
    run = store.create_run("@news")
    with pytest.raises(TypeError):
        store.finish_run(run.id, cast(RunStatus, value))
    assert store.get_run(run.id) == run


def test_success_does_not_restart(store: RunStore) -> None:
    run = store.create_run("@news")
    with pytest.raises(StateError):
        store.finish_run(run.id, RunStatus.COMPLETED)
    with pytest.raises(StateError):
        store.finish_run(run.id, RunStatus.RUNNING)
    with pytest.raises(StateError):
        store.resume_run(run.id)

    complete_seed(store, run.seed_step_id)
    finished = store.finish_run(run.id, RunStatus.COMPLETED)
    assert store.resume_run(run.id) == finished
    assert store.get_run(run.id).status == RunStatus.COMPLETED
    with pytest.raises(StateError):
        store.add_selected_step(run.id, "@more")
    with pytest.raises(StateError):
        store.finish_run(run.id, RunStatus.FAILED)


def test_interrupted_run_restores_pending_work_only(store: RunStore) -> None:
    run = store.create_run("@news", post_limit=20)
    complete_seed(store, run.seed_step_id)
    target = store.add_selected_step(run.id, "@more")
    first = store.start_step(target.id)
    store.bind_channel(first, 19)
    with pytest.raises(StateError):
        store.start_step(target.id)
    store.finish_run(run.id, RunStatus.INTERRUPTED)
    with pytest.raises(StateError):
        store.start_step(target.id)

    assert store.resume_run(run.id) == run
    seed, selected = store.list_steps(run.id)
    assert seed.status == StepStatus.COMPLETED
    assert selected.status == StepStatus.PENDING
    assert selected.resolved_channel_id == 19
    assert selected.attempt_count == 1
    assert store.start_step(selected.id).number == 2


def test_flood_wait_survives_reopen(tmp_path: Path) -> None:
    deadline = datetime.now(UTC) + timedelta(hours=5)
    with open_store(tmp_path) as store:
        run = store.create_run("@news")
        attempt = store.start_step(run.seed_step_id)
        step = store.fail_collection(attempt, "FLOOD_WAIT", deadline)
        assert step.resolved_channel_id is None
        with pytest.raises(StateError):
            store.finish_run(run.id, RunStatus.PARTIAL)
        store.finish_run(run.id, RunStatus.FAILED)

    with open_store(tmp_path) as store:
        store.resume_run(run.id)
        with pytest.raises(StateError):
            store.start_step(step.id)
        (saved,) = store.list_steps(run.id)
        assert saved == step
        assert saved.retry_after_utc == deadline


def test_partial_run_can_retry_unavailable_channel(store: RunStore) -> None:
    run = store.create_run("@news")
    complete_seed(store, run.seed_step_id)
    target = store.add_selected_step(run.id, "@more")
    attempt = store.start_step(target.id)
    past = datetime.now(UTC) - timedelta(minutes=1)
    store.fail_collection(attempt, "FLOOD_WAIT", past)
    with pytest.raises(StateError):
        store.finish_run(run.id, RunStatus.COMPLETED)
    partial = store.finish_run(run.id, RunStatus.PARTIAL)
    assert partial.status == RunStatus.PARTIAL
    store.resume_run(run.id)
    assert store.start_step(target.id).number == 2


def test_first_observation_wins_when_two_steps_resolve_before_collection(
    store: RunStore,
) -> None:
    run = store.create_run("@seed")
    complete_seed(store, run.seed_step_id)
    first = store.start_step(store.add_selected_step(run.id, "@first").id)
    second = store.start_step(store.add_selected_step(run.id, "@second").id)
    store.bind_channel(first, 22)
    store.bind_channel(second, 22)
    saved = ChannelSnapshot(22, datetime.now(UTC), "First")
    store.complete_collection(first, saved)
    result = store.complete_collection(
        second, ChannelSnapshot(22, datetime.now(UTC), "Second")
    )
    assert result.status == StepStatus.COMPLETED
    assert store.load_channel_snapshot(run.id, 22) == saved


def test_store_cannot_write_after_releasing_the_lock(tmp_path: Path) -> None:
    with open_store(tmp_path) as first:
        run = first.create_run("@news")
    with open_store(tmp_path) as second:
        second.resume_run(run.id)
        with pytest.raises(StateError, match="closed"):
            first.start_step(run.seed_step_id)
        assert second.start_step(run.seed_step_id).number == 1


def test_rejects_empty_targets(store: RunStore) -> None:
    with pytest.raises(ValueError):
        store.create_run("   ")
    run = store.create_run("@news")
    with pytest.raises(ValueError):
        store.add_selected_step(run.id, "@")


def test_invalid_failure_metadata_leaves_attempt_active(store: RunStore) -> None:
    run = store.create_run("@news")
    attempt = store.start_step(run.seed_step_id)
    with pytest.raises(ValueError):
        store.fail_collection(attempt, "  ")
    with pytest.raises(ValueError):
        store.fail_collection(attempt, "FLOOD_WAIT", datetime(2026, 12, 1))
    (step,) = store.list_steps(run.id)
    assert step.status == StepStatus.RUNNING


def test_failed_run_with_no_outstanding_collection_cannot_restart(
    store: RunStore,
) -> None:
    run = store.create_run("@news")
    complete_seed(store, run.seed_step_id)
    store.finish_run(run.id, RunStatus.FAILED)
    with pytest.raises(StateError):
        store.resume_run(run.id)
