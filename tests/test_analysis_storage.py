import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import URL, create_engine, event
from sqlalchemy.engine import Engine

from netira.analysis.classification import BatchResult, Finding, PostClassification
from netira.analysis.config import AnalysisConfig
from netira.analysis.evidence import Citation
from netira.analysis.profile import textless_profile
from netira.analysis.selection import Choice, ReferenceLocation, Selection
from netira.domain import (
    ChannelSnapshot,
    MessageSnapshot,
    PollSnapshot,
    PollText,
    PostSnapshot,
    RunStatus,
)
from netira.storage import RunStore, StateError, open_store
from netira.taxonomy import load_taxonomy


@pytest.fixture
def config() -> AnalysisConfig:
    return AnalysisConfig(
        taxonomy=load_taxonomy(),
        batch_size=2,
        model="test",
        api="responses",
        endpoint="https://example.org",
        prompt_hashes={},
        rules_version=1,
        tool_round_limit=6,
        max_output_tokens=32768,
    )


def collect(store: RunStore, step_id: int, channel: int = 17) -> None:
    now = datetime.now(UTC)
    attempt = store.start_step(step_id)
    store.bind_channel(attempt, channel)
    poll = PollSnapshot(PollText("When?"), (PollText("Today"), PollText("Tomorrow")))
    posts = (
        PostSnapshot((MessageSnapshot(8, now, text="No findings"),)),
        PostSnapshot((MessageSnapshot(7, now, poll=poll, media_type="poll"),)),
    )
    store.complete_collection(
        attempt, ChannelSnapshot(channel, now, "News", posts=posts)
    )


def test_legacy_collection_stays_readable_without_assuming_media_or_analysis(
    tmp_path: Path,
) -> None:
    with open_store(tmp_path) as store:
        run = store.create_run("@news")
        collect(store, run.seed_step_id)
        store.reserve_llm_request(run.id)
        store.finish_run(run.id, RunStatus.INTERRUPTED)

    path = tmp_path / "netira.sqlite3"
    engine = create_engine(URL.create("sqlite", database=str(path)))
    try:
        with engine.begin() as connection:
            alembic = Config(attributes={"connection": connection})
            alembic.set_main_option("script_location", "netira.storage:migrations")
            command.downgrade(alembic, "0003_llm")
    finally:
        engine.dispose()

    with open_store(tmp_path) as store:
        assert store.analysis.load_config(run.id) is None
        assert store.resume_run(run.id).llm_requests_used == 1
        posts = store.load_channel_snapshot(run.id, 17).posts
        assert [p.messages[0].media_type for p in posts] == [None, "poll"]
        with pytest.raises(StateError, match="collection-only"):
            store.analysis.plan_batches(run.id, 17)
        assert store.finish_run(run.id).status == RunStatus.COMPLETED


def test_interrupted_plan_and_profile_survive_restart(
    tmp_path: Path, config: AnalysisConfig
) -> None:
    with open_store(tmp_path) as store:
        run = store.create_run("@news", analysis_config=config)
        collect(store, run.seed_step_id)
        store.analysis.fail_selection(run.id, "TIMEOUT")
        assert store.analysis.load_selection(run.id) is None
        assert store.analysis.plan_batches(run.id, 17)[1] == (((8, 7), None, None),)
        store.analysis.fail_batch(run.id, 17, 0, "INVALID_EVIDENCE")
        with pytest.raises(StateError):
            store.finish_run(run.id, RunStatus.COMPLETED)
        assert store.finish_run(run.id).status == RunStatus.PARTIAL
        with pytest.raises(StateError):
            store.analysis.fail_profile(run.id, 17, "LATE_ERROR")

    with open_store(tmp_path) as store:
        assert store.analysis.load_config(run.id) == config
        assert store.analysis.selection_error(run.id) == "TIMEOUT"
        assert store.resume_run(run.id).status == RunStatus.RUNNING
        assert store.analysis.load_profile(run.id, 17) is None
        assert store.analysis.plan_batches(run.id, 17)[1] == (
            ((8, 7), None, "INVALID_EVIDENCE"),
        )


def test_interrupted_run_creation_does_not_leave_a_collection_only_run(
    tmp_path: Path, config: AnalysisConfig
) -> None:
    def stop_after_config(
        connection: object, cursor: object, statement: str, *args: object
    ) -> None:
        if statement.startswith("INSERT INTO analysis_configs "):
            raise InterruptedError

    with open_store(tmp_path) as store:
        event.listen(Engine, "after_cursor_execute", stop_after_config)
        try:
            with pytest.raises(InterruptedError):
                store.create_run("@news", analysis_config=config)
        finally:
            event.remove(Engine, "after_cursor_execute", stop_after_config)
    with closing(sqlite3.connect(tmp_path / "netira.sqlite3")) as db:
        assert db.execute("SELECT COUNT(*) FROM runs").fetchone() == (0,)
        assert db.execute("SELECT COUNT(*) FROM analysis_configs").fetchone() == (0,)


@pytest.fixture
def result() -> BatchResult:
    return BatchResult(
        posts=(
            PostClassification(post_id=8, findings=()),
            PostClassification(
                post_id=7,
                findings=(
                    Finding(
                        category_id="conspiracy_theories",
                        stance="unclear",
                        rationale="The poll quotes a claim.",
                        evidence=(
                            Citation(
                                source_id="7:poll_answer:1",
                                quote="Tomorrow",
                                language="en",
                                translation=None,
                            ),
                            Citation(
                                source_id="7:poll_question",
                                quote="When?",
                                language="en",
                                translation="When?",
                            ),
                        ),
                    ),
                ),
            ),
        )
    )


def test_batch_commit_is_atomic_and_restores_every_source_field(
    tmp_path: Path, config: AnalysisConfig, result: BatchResult
) -> None:
    def interrupt(
        connection: object, cursor: object, statement: str, *args: object
    ) -> None:
        if statement.startswith("INSERT INTO finding_evidence "):
            raise InterruptedError

    with open_store(tmp_path) as store:
        run = store.create_run("@news", analysis_config=config)
        collect(store, run.seed_step_id)
        store.analysis.plan_batches(run.id, 17)
        store.reserve_llm_request(run.id)
        with pytest.raises(StateError, match="exactly once"):
            store.analysis.save_batch(
                run.id, 17, 0, BatchResult(posts=result.posts[:1])
            )
        event.listen(Engine, "after_cursor_execute", interrupt)
        try:
            with pytest.raises(InterruptedError):
                store.analysis.save_batch(run.id, 17, 0, result)
        finally:
            event.remove(Engine, "after_cursor_execute", interrupt)

    with closing(sqlite3.connect(tmp_path / "netira.sqlite3")) as db:
        assert db.execute("SELECT COUNT(*) FROM post_classifications").fetchone() == (
            0,
        )
        assert db.execute("SELECT COUNT(*) FROM post_findings").fetchone() == (0,)

    with open_store(tmp_path) as store:
        assert store.resume_run(run.id).llm_requests_used == 1
        _, (batch,) = store.analysis.plan_batches(run.id, 17)
        assert batch.result is None
        store.analysis.save_batch(run.id, 17, 0, result)
        store.analysis.fail_profile(run.id, 17, "TIMEOUT")
        assert store.finish_run(run.id).status == RunStatus.PARTIAL

    with open_store(tmp_path) as store:
        store.resume_run(run.id)
        _, (batch,) = store.analysis.plan_batches(run.id, 17)
        assert batch.result == result
        assert store.analysis.profile_error(run.id, 17) == "TIMEOUT"
        assert store.analysis.load_profile(run.id, 17) is None
        with pytest.raises(StateError, match="already complete"):
            store.analysis.fail_batch(run.id, 17, 0, "TIMEOUT")


def test_selection_and_steps_survive_incomplete_profiling(
    tmp_path: Path, config: AnalysisConfig
) -> None:
    choice = Choice(
        candidate_id="c1",
        target="other",
        rationale="A mention",
        evidence={
            "c1:r1": ReferenceLocation(
                kind="mention",
                origin="description",
                post_id=None,
                message_id=None,
                answer_index=None,
            )
        },
    )
    selection = Selection(discovered=1, inspected_ids=("c1",), choices=(choice,))
    profile = textless_profile(config.taxonomy, ())
    with open_store(tmp_path) as store:
        run = store.create_run("@news", analysis_config=config)
        with pytest.raises(StateError):
            store.add_selected_step(run.id, "@outside")
        seed = store.start_step(run.seed_step_id)
        store.bind_channel(seed, 1)
        store.complete_collection(seed, ChannelSnapshot(1, datetime.now(UTC), "News"))
        store.analysis.save_selection(run.id, selection)
        _, selected = store.list_steps(run.id)
        assert selected.target == choice.target
        attempt = store.start_step(selected.id)
        store.bind_channel(attempt, 2)
        store.complete_collection(
            attempt, ChannelSnapshot(2, datetime.now(UTC), "Other")
        )
        _, plan = store.analysis.plan_batches(run.id, 1)
        assert plan == ()
        store.analysis.save_profile(run.id, 1, profile)
        assert store.finish_run(run.id).status == RunStatus.PARTIAL
    with open_store(tmp_path) as store:
        store.resume_run(run.id)
        assert store.analysis.load_selection(run.id) == selection
        with pytest.raises(StateError, match="already complete"):
            store.analysis.save_selection(run.id, selection)
        assert store.analysis.load_profile(run.id, 1) == profile
        assert store.analysis.load_profile(run.id, 2) is None
        store.analysis.plan_batches(run.id, 2)
        store.analysis.save_profile(run.id, 2, profile)
        assert store.finish_run(run.id).status == RunStatus.COMPLETED


def test_partial_results_keep_their_positions_and_cannot_be_replaced(
    tmp_path: Path, config: AnalysisConfig, result: BatchResult
) -> None:
    news, poll = result.posts
    saved = BatchResult(posts=(poll,))
    with open_store(tmp_path) as store:
        run = store.create_run("@news", analysis_config=config)
        collect(store, run.seed_step_id)
        store.analysis.plan_batches(run.id, 17)
        store.analysis.save_batch(run.id, 17, 0, saved, partial=True)
        store.analysis.fail_batch(run.id, 17, 0, "TIMEOUT")
        with pytest.raises(StateError, match="incomplete sample"):
            store.analysis.save_profile(
                run.id, 17, textless_profile(config.taxonomy, ())
            )
        assert store.finish_run(run.id).status == RunStatus.PARTIAL

    with open_store(tmp_path) as store:
        store.resume_run(run.id)
        _, (batch,) = store.analysis.plan_batches(run.id, 17)
        assert batch.result == saved
        assert batch.error_code == "TIMEOUT"
        assert batch.pending_ids == (8,)
        with pytest.raises(StateError, match="replace"):
            store.analysis.save_batch(
                run.id,
                17,
                0,
                BatchResult(posts=(news, PostClassification(post_id=7, findings=()))),
            )
        with pytest.raises(StateError, match="duplicate"):
            store.analysis.save_batch(run.id, 17, 0, BatchResult(posts=(news, news)))
        with pytest.raises(StateError, match="pending"):
            store.analysis.save_batch(
                run.id, 17, 0, BatchResult(posts=(news,)), partial=True
            )
        assert store.analysis.load_batches(run.id, 17) == (batch,)
        complete = store.analysis.save_batch(run.id, 17, 0, BatchResult(posts=(news,)))
        assert complete.posts == (news, poll)
        (restored,) = store.analysis.load_batches(run.id, 17)
        assert restored.result == complete
        assert not restored.pending_ids
        assert restored.error_code is None
