import asyncio
import json
import os
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock
from uuid import UUID

import pytest
from pydantic import SecretStr

from netira.ai.client import LLMClient, ModelRequest, ModelResponse, ToolCall
from netira.ai.errors import ModelError
from netira.analysis.pipeline import AnalysisPipeline
from netira.analysis.profile import RecurringTerm
from netira.analysis.selection import resolutions
from netira.config import Settings
from netira.domain import (
    ChannelSnapshot,
    MessageSnapshot,
    PollSnapshot,
    PollText,
    PostSnapshot,
    RunStatus,
)
from netira.reporting import export
from netira.reporting.comparison import forwarding_counts
from netira.reporting.dataset import Record, _Evidence, _network, _terms, build_dataset
from netira.reporting.markdown import LABELS, render_markdown
from netira.reporting.synthesis import Observation, Summary
from netira.reporting.translation import translate
from netira.storage import RunStore, open_store, run_store
from netira.taxonomy import Category, Taxonomy
from netira.telegram.collector import TelegramCollector
from netira.telegram.reader import HistoryItem, HistoryPage, TelegramReader

NOW = datetime(2026, 1, 1, tzinfo=UTC)
RUN_ID = UUID("b1ced17a-a9c2-48bd-ba90-33e63d542c93")
SNAPSHOTS = Path(__file__).parent / "snapshots"
TAXONOMY = Taxonomy(
    name="Elections",
    version="1",
    analysis_mode="endorsement",
    categories=(
        Category(
            id="polls",
            name="Poll closures",
            description="Early closure",
            flag_for_review=True,
        ),
    ),
)


def _batch(stance: str) -> str:
    return json.dumps(
        {
            "posts": [
                {
                    "post_id": i,
                    "findings": [
                        {
                            "category_id": "polls",
                            "stance": stance,
                            "rationale": "Reports on the north gate.",
                            "evidence": [
                                {
                                    "source_id": f"{i}:message_text",
                                    "quote": "Station 7",
                                    "language": "en",
                                    "translation": None,
                                }
                            ],
                        }
                    ],
                }
                for i in [2, 1]
            ]
        }
    )


def _profile(endorsement: bool) -> str:
    return json.dumps(
        {
            "classification_status": "classified"
            if endorsement
            else "insufficient_evidence",
            "primary_category": "polls" if endorsement else None,
            "topic_post_ids": [2, 1],
            "supporting_post_ids": [2, 1],
            "summary": {
                "first": "Two posts discuss a closure."
                if endorsement
                else "The forwards provide updates on Station 7.",
                "second": "Both mention the same station."
                if endorsement
                else "The text does not establish support for early closure.",
            },
            "terms": [{"term": "Station 7", "language": "en", "translation": None}],
            "shortfall_reason": "Only one recurring term.",
        }
    )


class Model:
    model = "test"
    translation_prefix = "תרגום "

    def __init__(
        self, *, endorsement_batch: str | None = None, synthesis: str | None = None
    ) -> None:
        self.turns: Iterator[str | ToolCall] = iter(
            [
                ToolCall(
                    "inspect",
                    "get_candidate_evidence",
                    '{"candidate_ids":["c1"],"cursor":null}',
                ),
                '{"choices":[{"candidate_id":"c1","rationale":"Repeated forwards.","evidence_ids":["c1:r1","c1:r2"]}]}',
                ToolCall("read", "get_posts", "{}"),
                _batch("unclear"),
                _profile(False),
                ToolCall("read", "get_posts", "{}"),
                endorsement_batch or _batch("endorsement"),
                _profile(True),
                synthesis
                or '{"observations":[{"kind":"shared_topic","evidence_ids":["E1","E3"],"interpretation":"Two posts mention Station 7."}]}',
            ]
        )
        self.calls = 0

    @asynccontextmanager
    async def open(self, settings: Settings) -> AsyncIterator[LLMClient]:
        yield self

    async def generate(self, request: ModelRequest) -> ModelResponse:
        self.calls += 1
        if request.output_type.__name__ == "Translation":
            assert isinstance(request.input, str)
            fields = json.loads(request.input)["fields"]
            return ModelResponse(
                json.dumps(
                    {
                        "fields": [
                            {"id": k, "text": self.translation_prefix + v}
                            for k, v in fields.items()
                        ]
                    }
                )
            )
        return ModelResponse(next(self.turns))


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[RunStore]:
    monkeypatch.chdir(tmp_path)
    for k in os.environ.copy():
        if k.startswith("NETIRA_"):
            monkeypatch.delenv(k)
    monkeypatch.setattr(run_store, "uuid4", lambda: RUN_ID)
    with open_store(tmp_path) as saved:
        yield saved


def _pipeline(store: RunStore, settings: Settings, model: Model) -> AnalysisPipeline:
    reader = AsyncMock(spec=TelegramReader)
    reader.resolve_channel.side_effect = [11, 22]
    reader.get_channel_details.side_effect = [
        ChannelSnapshot(
            11,
            NOW,
            "Relay",
            "relay",
            description="News from @external",
            subscribers=100,
        ),
        ChannelSnapshot(22, NOW, "North Gate", "northgate"),
    ]
    poll = PollSnapshot(PollText("Where?"), (PollText("@station"),))
    reader.get_history.side_effect = [
        HistoryPage(
            (
                HistoryItem(3, MessageSnapshot(3, NOW, media_type="photo")),
                HistoryItem(
                    2,
                    MessageSnapshot(
                        2,
                        NOW,
                        "Station 7 update",
                        is_forwarded=True,
                        forward_channel_id=22,
                        forward_message_id=7,
                        forward_published_at=NOW - timedelta(minutes=15),
                        views=5,
                    ),
                ),
                HistoryItem(
                    1,
                    MessageSnapshot(
                        1,
                        NOW,
                        "Station 7 news",
                        is_forwarded=True,
                        forward_channel_id=22,
                        poll=poll,
                    ),
                ),
            ),
            complete=True,
        ),
        HistoryPage(
            (
                HistoryItem(3, MessageSnapshot(3, NOW, media_type="photo"), 7),
                HistoryItem(2, MessageSnapshot(2, NOW, "Station 7 is closed"), 7),
                HistoryItem(1, MessageSnapshot(1, NOW, "Station 7 closed before noon")),
            ),
            complete=True,
        ),
    ]
    return AnalysisPipeline(
        store,
        TelegramCollector(store, reader),
        settings,
        taxonomy=TAXONOMY,
        client_factory=model.open,
        reporting=True,
    )


def test_reports_match_the_saved_evidence(store: RunStore, tmp_path: Path) -> None:
    settings = Settings(
        data_dir=tmp_path, llm_model="test", openai_api_key=SecretStr("not-exported")
    )
    model = Model()
    pipeline = _pipeline(store, settings, model)
    run = asyncio.run(pipeline.run("@relay"))
    assert run.status == RunStatus.COMPLETED
    result = asyncio.run(export.export_run(store, run.id, settings, "en"))
    assert not result.errors
    assert (result.posts, result.analyzed, result.citations, result.review) == (
        5,
        4,
        4,
        4,
    )
    for path in result.files:
        assert "not-exported" not in path.read_text(encoding="utf-8")
    dataset = json.loads(
        (result.directory / "dataset.json").read_text(encoding="utf-8")
    )
    report = (result.directory / "report.md").read_text(encoding="utf-8")
    html = (result.directory / "report.html").read_text(encoding="utf-8")
    for key, citation in dataset["evidence"].items():
        if f"](#{key.lower()})" in report:
            assert report.count(f'id="{key.lower()}"') == 1
            assert f'"{key}"' in html
        if citation["field"] == "poll_answer":
            assert citation["answer_index"] == 0 and citation["message_id"] == 1
    assert dataset["evidence"]["E1"]["channel_id"] == 11
    assert dataset["evidence"]["E3"]["channel_id"] == 22
    assert dataset["relationships"][0]["verified"] is True
    assert dataset["channels"][1]["posts"][0]["grouped_id"] == 7
    assert dataset["channels"][0]["posts"][0]["classification_status"] == "textless"
    dataset["run"]["created_at"] = "2026-01-01T00:00:00Z"
    assert dataset == json.loads(
        (SNAPSHOTS / "dataset.json").read_text(encoding="utf-8")
    )
    assert report == (SNAPSHOTS / "report.md").read_text(encoding="utf-8")

    original = (result.directory / "report.md").read_bytes()
    for _ in range(2):
        asyncio.run(pipeline.resume(run.id))
        translated = asyncio.run(
            export.export_run(store, run.id, settings, "he", client_factory=model.open)
        )
        assert not translated.errors and len(translated.files) == 5
        assert translated.archived_directory is None
        translated_path = result.directory / "report.he.md"
        text = translated_path.read_text(encoding="utf-8")
        assert model.translation_prefix in text and '"Station 7"' in text
        translated_path.unlink()
        assert (result.directory / "report.md").read_bytes() == original
    assert model.calls == run.llm_requests_used + 1


@pytest.mark.parametrize("limit", [8, 9])
def test_last_attempt_and_rerender(store: RunStore, tmp_path: Path, limit: int) -> None:
    settings = Settings(data_dir=tmp_path, llm_model="test", llm_request_limit=limit)
    model = Model()
    pipeline = _pipeline(store, settings, model)
    run = asyncio.run(pipeline.run("@relay"))
    assert run.status == (RunStatus.COMPLETED if limit == 9 else RunStatus.PARTIAL)
    assert store.analysis.load_profile(run.id, 22) is not None
    directory = tmp_path / "runs" / str(run.id)
    (directory / "report.html").mkdir(parents=True)
    failed = asyncio.run(
        export.export_run(store, run.id, settings, "he", client_factory=model.open)
    )
    assert len(failed.files) == 2
    assert failed.write_failed
    assert any("report.html" in error for error in failed.errors)
    assert any("BUDGET_EXHAUSTED" in error for error in failed.errors)
    (directory / "report.html").rmdir()
    assert asyncio.run(pipeline.resume(run.id)) == run
    restored = asyncio.run(export.export_run(store, run.id, settings, "en"))
    assert len(restored.files) == 3
    assert bool(restored.errors) == (limit == 8)
    issues = json.loads((directory / "dataset.json").read_bytes())["issues"]
    assert sum(i["code"] == "BUDGET_EXHAUSTED" for i in issues) == (
        1 if limit == 8 else 0
    )
    assert model.calls == limit


def test_budget_exhausted_between_batches(store: RunStore, tmp_path: Path) -> None:
    settings = Settings(
        data_dir=tmp_path,
        llm_model="test",
        llm_request_limit=2,
        classification_batch_size=1,
    )
    reader = AsyncMock(spec=TelegramReader)
    reader.resolve_channel.return_value = 11
    reader.get_channel_details.return_value = ChannelSnapshot(11, NOW, "Relay")
    reader.get_history.return_value = HistoryPage(
        tuple(HistoryItem(i, MessageSnapshot(i, NOW, "Local news")) for i in [2, 1]),
        complete=True,
    )
    model = Model()
    model.turns = iter(
        [ToolCall("read", "get_posts", "{}"), '{"posts":[{"post_id":2,"findings":[]}]}']
    )
    pipeline = AnalysisPipeline(
        store,
        TelegramCollector(store, reader),
        settings,
        taxonomy=TAXONOMY,
        client_factory=model.open,
        reporting=True,
    )
    run = asyncio.run(pipeline.run("@relay"))
    result = asyncio.run(export.export_run(store, run.id, settings, "en"))
    assert run.status == RunStatus.PARTIAL
    assert model.calls == 2
    data = json.loads((result.directory / "dataset.json").read_text(encoding="utf-8"))
    assert data["synthesis_status"] == "skipped"
    assert any(
        i["code"] == "BUDGET_EXHAUSTED" and i["stage"] == "model"
        for i in data["issues"]
    )
    assert result.analyzed == 1


@pytest.mark.parametrize("reason", ["MODEL_CREDENTIALS", "MODEL_QUOTA"])
def test_failed_provider_stops_new_translations(
    store: RunStore, tmp_path: Path, reason: str
) -> None:
    class FailingModel(Model):
        async def generate(self, request: ModelRequest) -> ModelResponse:
            if self.calls == 2:
                self.calls += 1
                raise ModelError(reason)
            return await super().generate(request)

    model = FailingModel()
    settings = Settings(data_dir=tmp_path, llm_model="test")
    run = asyncio.run(_pipeline(store, settings, model).run("@relay"))
    result = asyncio.run(
        export.export_run(store, run.id, settings, "he", client_factory=model.open)
    )
    assert model.calls == 3
    assert any(reason in error for error in result.errors)
    assert (result.directory / "report.md").is_file()
    assert not (result.directory / "report.he.md").exists()


def test_markdown_preserves_quoted_text_and_labels_term_matches() -> None:
    dataset = json.loads((SNAPSHOTS / "dataset.json").read_text(encoding="utf-8"))
    term = next(e for e in dataset["evidence"].values() if e["kind"] == "term")
    term["term"] = "station 7"
    dataset["channels"][0]["title"] = "one | two\n# fake heading <script>"
    dataset["observations"][0]["interpretation"] = "[click](https://example.org)"
    text = render_markdown(dataset, {})
    assert '"station 7"' not in text
    assert "Normalized term · station 7" in text
    assert "<script>" not in text and "\n# fake heading" not in text
    assert "[click](https" not in text


def test_resume_retries_only_the_missing_summary(
    store: RunStore, tmp_path: Path
) -> None:
    class InterruptedSummary(Model):
        async def generate(self, request: ModelRequest) -> ModelResponse:
            if self.calls == 8:
                self.calls += 1
                raise ModelError("MODEL_REFUSAL")
            return await super().generate(request)

    settings = Settings(data_dir=tmp_path, llm_model="test")
    model = InterruptedSummary()
    pipeline = _pipeline(store, settings, model)
    partial = asyncio.run(pipeline.run("@relay"))
    assert partial.status == RunStatus.PARTIAL
    result = asyncio.run(
        export.export_run(
            store, partial.id, settings, "pt-BR", client_factory=model.open
        )
    )
    old_files = {p.name: p.read_bytes() for p in result.files}
    assert "report.pt-br.md" in old_files and "report.pt-br.html" in old_files
    notes = [result.directory / name for name in ("report.notes.md", "report.dev.md")]
    for note in notes:
        note.write_text("Personal notes", encoding="utf-8")
    before_resume = store.get_run(partial.id)
    assert result.profiles == 2
    assert "Summary unavailable" in (result.directory / "report.md").read_text(
        encoding="utf-8"
    )
    resumed = asyncio.run(pipeline.resume(partial.id))
    assert resumed.status == RunStatus.COMPLETED
    assert resumed.llm_requests_used == before_resume.llm_requests_used + 1
    assert resumed.telegram_requests_used == partial.telegram_requests_used
    complete = asyncio.run(export.export_run(store, resumed.id, settings, "en"))
    assert not complete.errors
    archive = complete.archived_directory
    assert archive and archive.parent == complete.directory
    assert {p.name: p.read_bytes() for p in archive.iterdir()} == old_files
    assert not list(complete.directory.glob("report.pt-br.*"))
    assert all(note.read_text(encoding="utf-8") == "Personal notes" for note in notes)
    assert "Two posts mention Station 7." in (
        complete.directory / "report.md"
    ).read_text(encoding="utf-8")


@pytest.mark.parametrize(("version", "post_ids"), [(2, (1, 2, 3)), (3, (1, 3))])
def test_export_preserves_original_term_matches(
    version: int, post_ids: tuple[int, ...]
) -> None:
    texts = ("Gate closed", "https://example.org/closed", "Closed for repairs")
    channel = ChannelSnapshot(
        11,
        NOW,
        "Relay",
        posts=tuple(
            PostSnapshot((MessageSnapshot(i, NOW, text),))
            for i, text in enumerate(texts, 1)
        ),
    )
    term = RecurringTerm(
        term="closed",
        method="whole_term",
        post_ids=post_ids,
        count=len(post_ids),
        share=len(post_ids) / len(texts),
        language="en",
        translation=None,
    )
    evidence = _Evidence([channel], {}, rules_version=version)
    matches = _terms(channel, {"closed": term}, evidence, rules_version=version)
    assert tuple(evidence.items[k]["post_id"] for k in matches["closed"]) == post_ids


@pytest.mark.parametrize("failure", ["archive", "retire", "dataset"])
def test_failed_export_never_mixes_reports_with_changed_dataset(
    store: RunStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    settings = Settings(data_dir=tmp_path, llm_model="test")
    model = Model()
    run = asyncio.run(_pipeline(store, settings, model).run("@relay"))
    previous = asyncio.run(
        export.export_run(store, run.id, settings, "he", client_factory=model.open)
    )
    dataset = previous.directory / "dataset.json"
    changed = json.loads(dataset.read_bytes())
    changed["evidence"]["E1"]["quote"] = "Earlier quotation"
    dataset.write_text(json.dumps(changed), encoding="utf-8")
    before = {p.name: p.read_bytes() for p in previous.files}

    def unavailable(*args: object, **kwargs: object) -> None:
        raise OSError("Disk full")

    with monkeypatch.context() as patch:
        if failure == "archive":
            patch.setattr(export, "copy2", unavailable)
        elif failure == "retire":
            patch.setattr(Path, "unlink", unavailable)
        else:
            patch.setattr(export, "_write", unavailable)
        failed = asyncio.run(export.export_run(store, run.id, settings, "en"))
    assert failed.write_failed and not failed.files
    if failure != "archive":
        assert failed.archived_directory
    location = failed.archived_directory or previous.directory
    assert all(
        (location / name).read_bytes() == value for name, value in before.items()
    )
    repaired = asyncio.run(export.export_run(store, run.id, settings, "en"))
    assert not repaired.errors
    assert not (repaired.directory / "report.he.md").exists()
    assert json.loads(dataset.read_bytes())["evidence"]["E1"]["quote"] == "Station 7"


@pytest.mark.parametrize("target", ["runs", "run", "dataset.json", "report.md"])
def test_export_does_not_follow_symlinks(
    store: RunStore, tmp_path: Path, target: str
) -> None:
    settings = Settings(data_dir=tmp_path, llm_model="test")
    run = asyncio.run(_pipeline(store, settings, Model()).run("@relay"))
    output = tmp_path / "runs" / str(run.id)
    link = {"runs": output.parent, "run": output}.get(target, output / target)
    outside = tmp_path / "outside"
    link.parent.mkdir(parents=True, exist_ok=True)
    is_dir = target in {"runs", "run"}
    if is_dir:
        outside.mkdir()
    else:
        outside.write_bytes(b"untouched")
    try:
        link.symlink_to(outside, target_is_directory=is_dir)
    except OSError:
        pytest.skip("Symlinks are unavailable")
    result = asyncio.run(export.export_run(store, run.id, settings, "en"))
    assert result.write_failed and link.is_symlink()
    if is_dir:
        assert not list(outside.iterdir())
    else:
        assert outside.read_bytes() == b"untouched"


@pytest.mark.parametrize(
    ("name", "language", "changed"),
    [
        ("report.md", "en", False),
        ("report.html", "en", True),
        ("report.dev.md", "dev", True),
        ("report.dev.html", "dev", False),
    ],
)
def test_export_preserves_personal_files_on_destination_conflict(
    store: RunStore, tmp_path: Path, name: str, language: str, changed: bool
) -> None:
    settings = Settings(data_dir=tmp_path, llm_model="test")
    model = Model()
    run = asyncio.run(_pipeline(store, settings, model).run("@relay"))
    result = asyncio.run(export.export_run(store, run.id, settings, "en"))
    if changed:
        dataset = result.directory / "dataset.json"
        previous = json.loads(dataset.read_bytes())
        previous["evidence"]["E1"]["quote"] = "Earlier quotation"
        dataset.write_text(json.dumps(previous), encoding="utf-8")
    personal = result.directory / name
    personal.write_text("# Netira notes", encoding="utf-8")
    before = {p.name: p.read_bytes() for p in result.directory.iterdir()}

    failed = asyncio.run(
        export.export_run(store, run.id, settings, language, client_factory=model.open)
    )
    assert failed.write_failed and not failed.files and not failed.archived_directory
    assert any(str(personal) in error for error in failed.errors)
    assert {p.name: p.read_bytes() for p in result.directory.iterdir()} == before


@pytest.mark.parametrize(("stage", "limit"), [("selection", 5), ("synthesis", 10)])
def test_last_translation_request_updates_partial_report_before_publication(
    store: RunStore, tmp_path: Path, stage: str, limit: int
) -> None:
    class Refusal(Model):
        async def generate(self, request: ModelRequest) -> ModelResponse:
            if self.calls == (0 if stage == "selection" else 8):
                self.calls += 1
                raise ModelError("MODEL_REFUSAL")
            return await super().generate(request)

    settings = Settings(data_dir=tmp_path, llm_model="test", llm_request_limit=limit)
    model = Refusal()
    if stage == "selection":
        model.turns = iter(
            [ToolCall("read", "get_posts", "{}"), _batch("unclear"), _profile(False)]
        )
    run = asyncio.run(_pipeline(store, settings, model).run("@relay"))
    assert run.status == RunStatus.PARTIAL
    assert run.llm_requests_used == limit - 1
    first = asyncio.run(
        export.export_run(store, run.id, settings, "he", client_factory=model.open)
    )
    files = {path.name: path.read_bytes() for path in first.files}
    assert "report.he.html" in files
    data = json.loads(files["dataset.json"])
    assert data["run"]["llm_requests_used"] == limit
    assert any(issue["stage"] == stage for issue in data["issues"])
    assert [issue["code"] for issue in data["issues"]].count("BUDGET_EXHAUSTED") == 1
    second = asyncio.run(export.export_run(store, run.id, settings, "en"))
    assert second.archived_directory is None
    assert all(
        (second.directory / name).read_bytes() == body for name, body in files.items()
    )


def test_forwarding_observation_counts_album_posts_for_the_cited_source() -> None:
    channels: list[Record] = [
        {
            "channel_id": 11,
            "title": "Relay",
            "posts": [{"findings": []} for _ in range(50)],
        },
        {"channel_id": 22, "title": "North Gate", "posts": []},
        {"channel_id": 33, "title": "West", "posts": []},
    ]
    evidence: dict[str, Record] = {}
    # Five two-message albums, 41 singles and four posts from a second source
    for msg in range(1, 56):
        evidence[f"E{msg}"] = {
            "kind": "forward",
            "channel_id": 11,
            "target_channel_id": 22 if msg <= 51 else 33,
            "message_id": msg,
            "post_id": (msg + 1) // 2 if msg <= 10 else msg - 5,
        }
    evidence["E56"] = {**evidence["E1"], "kind": "link"}
    evidence["E57"] = {**evidence["E2"], "kind": "mention"}
    data = {
        "channels": channels,
        "evidence": evidence,
        "forwarding": forwarding_counts(channels, evidence),
    }
    summary = Summary(
        status="completed",
        observations=(
            Observation(
                kind="repeated_forwarding",
                evidence_ids=("E52", "E53"),
                interpretation="Wrong source.",
            ),
            Observation(
                kind="repeated_forwarding",
                evidence_ids=("E2", "E5"),
                interpretation="50 forwards across 46 posts.",
            ),
        ),
    )
    other, main = export._observations(data, summary)
    assert (
        other["interpretation"]
        == "Relay forwarded 4 of its 50 sampled posts from West."
    )
    assert main["interpretation"] == (
        "Relay forwarded 46 of its 50 sampled posts from North Gate. "
        "Of those posts, 1 linked to the source handle and 1 mentioned it."
    )
    assert main["evidence_ids"] == ["E2", "E5"]
    labels = {key: key for key in LABELS}
    assert export._forwarding_text(data, "E2", labels).endswith(
        "Among these forwards · 1 with links · 1 with mentions"
    )


def test_forwarding_counts_survive_export_and_translation(
    store: RunStore, tmp_path: Path
) -> None:
    settings = Settings(data_dir=tmp_path, llm_model="test")
    model = Model(
        synthesis='{"observations":[{"kind":"repeated_forwarding","evidence_ids":["E5","E6"],"interpretation":"Incorrect count of 99."}]}'
    )
    run = asyncio.run(_pipeline(store, settings, model).run("@relay"))
    assert run.status == RunStatus.COMPLETED
    result = asyncio.run(export.export_run(store, run.id, settings, "en"))
    assert not result.errors
    assert model.calls == run.llm_requests_used
    expected = "Relay forwarded 2 of its 3 sampled posts from North Gate."
    for path in result.files:
        text = path.read_text(encoding="utf-8")
        assert expected in text
        assert "Incorrect count" not in text
    translated = asyncio.run(
        export.export_run(store, run.id, settings, "he", client_factory=model.open)
    )
    assert not translated.errors and translated.archived_directory is None
    prefix = model.translation_prefix
    for suffix in ("md", "html"):
        text = (result.directory / f"report.he.{suffix}").read_text(encoding="utf-8")
        assert f"Relay · 2/3 {prefix}posts · {prefix}Forwarded from North Gate" in text


def test_offline_demo_translates_only_from_complete_local_fields(
    store: RunStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(data_dir=tmp_path, llm_model="test")
    model = Model(
        synthesis='{"observations":[{"kind":"repeated_forwarding","evidence_ids":["E5","E6"],"interpretation":"Repeated forwarding."}]}'
    )
    run = asyncio.run(
        _pipeline(store, settings, model).run("@relay", demo_mode="demo_offline")
    )
    monkeypatch.setattr(export, "translate", AsyncMock(side_effect=AssertionError))

    def render(fields: dict[str, str] | None) -> export.ExportResult:
        return asyncio.run(
            export.export_run(
                store,
                run.id,
                settings,
                "he",
                offline_translations=fields,
            )
        )

    result = render(None)
    assert result.errors and "Hebrew" in result.errors[0]
    assert {p.name for p in result.files} == {
        "dataset.json",
        "report.md",
        "report.html",
    }
    data = json.loads((result.directory / "dataset.json").read_bytes())
    assert all(item["url"] is None for item in data["evidence"].values())
    assert data["observations"][0]["evidence_ids"] == ["E5", "E6"]
    fields = {text: f"Local {text}" for text in export._strings(data)}
    fields["Private note"] = "Do not export"
    assert render({**fields, "Fixed channel selection": " "}).errors
    result = render(fields)
    assert not result.errors
    assert store.get_run(run.id).llm_requests_used == run.llm_requests_used
    report = (result.directory / "report.he.md").read_text(encoding="utf-8")
    assert "Local Analyzed posts 4/5" in report
    for suffix in ("md", "html"):
        text = (result.directory / f"report.he.{suffix}").read_text(encoding="utf-8")
        assert "Local Offline demo" in text and "Local Fixed channel selection" in text
        assert "Relay · 2/3 Local posts · Local Forwarded from North Gate" in text
        assert "Do not export" not in text


def test_summary_includes_the_stance_quote_from_the_same_finding(
    store: RunStore, tmp_path: Path
) -> None:
    settings = Settings(data_dir=tmp_path, llm_model="test")
    batch = json.loads(_batch("endorsement"))
    for post in batch["posts"]:
        quotes = post["findings"][0]["evidence"]
        quotes.append({**quotes[0], "quote": "closed"})
    model = Model(endorsement_batch=json.dumps(batch))
    run = asyncio.run(_pipeline(store, settings, model).run("@relay"))
    assert run.status == RunStatus.COMPLETED
    result = asyncio.run(export.export_run(store, run.id, settings, "en"))
    data = json.loads((result.directory / "dataset.json").read_bytes())
    # The model cited E3 alone. Only E4 belongs to that same finding.
    assert data["observations"][0]["evidence_ids"] == ["E1", "E3", "E4"]
    assert data["evidence"]["E4"]["quote"] == "closed"
    report = (result.directory / "report.md").read_text(encoding="utf-8")
    comparison = next(
        line for line in report.splitlines() if "Two posts mention" in line
    )
    assert "](#e4)" in comparison


@pytest.mark.parametrize(
    ("version", "targets"),
    [
        (5, ["listed"]),
        (6, ["alpha", "bravo", "listed"]),
        (7, ["alpha", "bravo", "charlie", "listed"]),
        (8, ["alpha", "bravo", "charlie", "delta", "listed"]),
    ],
)
def test_export_preserves_original_candidate_order(
    version: int, targets: list[str]
) -> None:
    seed = ChannelSnapshot(
        11,
        NOW,
        "Relay",
        description="t.me/alpha,t.me/bravo t.me/charlie✅ t.me/delta🇺🇸 @listed",
    )
    discovery, edges = _network(
        [seed],
        None,
        {},
        _Evidence([seed], {}, rules_version=version),
        [],
        rules_version=version,
    )
    assert [row["target"] for row in discovery] == targets
    assert [edge["target"] for edge in edges] == targets


def test_markdown_identifies_link_destinations_and_secondary_descriptions() -> None:
    data = json.loads((SNAPSHOTS / "dataset.json").read_bytes())
    data["evidence"]["E7"].update(
        kind="link", target="northgate", value="https://t.me/NorthGate/2?single"
    )
    data["relationships"][1].update(
        kind="link", target="northgate", target_channel_id=22
    )
    data["evidence"]["E8"].update(channel_id=22, target="relay", quote="From @relay")
    data["relationships"][2].update(channel_id=22, target="relay", target_channel_id=11)
    text = render_markdown(data, {})
    assert '"@station" → `t.me/northgate`' in text
    assert "?single" not in text
    assert 'North Gate · Description · "From @relay"' in text


def test_matched_forward_uses_the_collected_direction_and_delay() -> None:
    data = json.loads((SNAPSHOTS / "dataset.json").read_bytes())
    # The source has a second quotation in the same finding.
    source = data["channels"][1]["posts"][0]["findings"][0]
    source["rationale"] = "The notice announces a closure."
    source["evidence_ids"].append("E30")
    data["evidence"]["E30"] = dict(data["evidence"]["E3"], quote="closed")
    data["redistributions"] = [
        {
            "channel_id": 11,
            "post_id": 2,
            "target_channel_id": 22,
            "target_post_id": 2,
            "delay_seconds": 43,
            "shared_categories": ["polls"],
            "evidence_ids": ["E5", "E1", "E3", "E30"],
        }
    ]
    invented = "North Gate forwarded the message from Relay 900 seconds later."
    summary = Summary(
        status="completed",
        observations=(
            Observation(
                kind="shared_topic", evidence_ids=("E3", "E1"), interpretation=invented
            ),
            Observation(
                kind="shared_topic",
                evidence_ids=("E1", "E4"),
                interpretation="A separate report.",
            ),
        ),
    )
    mixed = Observation(
        kind="shared_topic",
        evidence_ids=("E1", "E3", "E4"),
        interpretation="The same text appeared much later.",
    )
    mixed_summary = Summary(status="completed", observations=(mixed,))
    (fallback,) = export._observations(data, mixed_summary)
    assert "much later" not in fallback["interpretation"]
    assert "43 s" in fallback["interpretation"]
    assert fallback["evidence_ids"] == ["E5", "E1", "E3", "E30", "E4"]
    assert (
        "North Gate #2 · The notice announces a closure." in fallback["interpretation"]
    )
    assert "North Gate #1 · " in fallback["interpretation"]
    pair, other = export._observations(data, summary)
    assert pair["evidence_ids"] == ["E5", "E3", "E30", "E1"]
    assert "900" not in pair["interpretation"]
    assert "Relay #2" in pair["interpretation"]
    assert "Forwarded from North Gate" in pair["interpretation"]
    assert "North Gate #2" in pair["interpretation"]
    assert "43 s" in pair["interpretation"]
    assert source["rationale"] in pair["interpretation"]
    assert other["interpretation"] == "A separate report."
    assert other["evidence_ids"] == ["E1", "E4"]
    data["observations"] = [pair, other]
    assert pair["interpretation"] not in list(export._strings(data))
    assert invented in list(export._strings(data, summary, rules_version=7))
    assert invented not in list(export._strings(data, summary, rules_version=8))
    assert invented not in list(export._strings(data))
    assert invented not in render_markdown(data, {})
    assert "[E5](#e5)" in next(
        line
        for line in render_markdown(data, {}).splitlines()
        if "The notice announces" in line
    )


def test_old_translation_batches_still_work_after_removing_an_invented_delay(
    store: RunStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(data_dir=tmp_path, llm_model="test")
    model = Model()
    run = asyncio.run(_pipeline(store, settings, model).run("@relay"))
    config = store.analysis.load_config(run.id)
    assert config
    old = config.model_copy(update={"rules_version": 7})
    monkeypatch.setattr(store.analysis, "load_config", lambda run_id: old)
    claim = "North Gate forwards a message with a delay of 900 seconds."
    item = Observation(
        kind="shared_topic", evidence_ids=("E1", "E3", "E4"), interpretation=claim
    )
    saved = Summary(status="completed", observations=(item,))
    monkeypatch.setattr(export, "load_summary", lambda *args: saved)

    # Prime the cache with the exact field order used by the earlier report.
    data = build_dataset(store, run.id)
    data["observations"] = [item.model_dump(mode="json")]
    texts = dict.fromkeys(export._strings(data))
    fields = {f"f{i}": text for i, text in enumerate(texts, 1)}
    asyncio.run(translate(store, run.id, settings, model.open, "he", fields))
    calls = model.calls
    result = asyncio.run(
        export.export_run(store, run.id, settings, "he", client_factory=model.open)
    )
    assert not result.errors
    assert model.calls == calls
    assert len(result.files) == 5
    for path in result.files:
        assert claim not in path.read_text(encoding="utf-8")


def test_expression_uses_cited_terms_and_disambiguates_identical_titles() -> None:
    data = json.loads((SNAPSHOTS / "dataset.json").read_bytes())
    for channel in data["channels"]:
        channel["title"] = "News"
    for key in ("E9", "E10", "E11", "E12"):
        data["evidence"][key]["term"] = "תחנה"
    item = Observation(
        kind="shared_expression",
        evidence_ids=("E9", "E10", "E11", "E12"),
        interpretation="Other channels discuss a different term.",
    )
    summary = Summary(status="completed", observations=(item,))
    (record,) = export._observations(data, summary)
    assert record["interpretation"] == '"תחנה" · Channels · News (11), News (22)'
    assert record["evidence_ids"] == list(item.evidence_ids)


@pytest.mark.parametrize("version", [7, 8])
def test_shared_expression_reuses_translation_cache_without_publishing_old_claim(
    store: RunStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: int
) -> None:
    settings = Settings(data_dir=tmp_path, llm_model="test")
    model = Model()
    run = asyncio.run(_pipeline(store, settings, model).run("@relay"))
    config = store.analysis.load_config(run.id)
    assert config
    old = config.model_copy(update={"rules_version": version})
    monkeypatch.setattr(store.analysis, "load_config", lambda run_id: old)
    item = Observation(
        kind="shared_expression",
        evidence_ids=("E9", "E10", "E11", "E12"),
        interpretation="Relay and South Gate repeatedly mention Station 8.",
    )
    saved = Summary(status="completed", observations=(item,))
    monkeypatch.setattr(export, "load_summary", lambda *args: saved)
    data = build_dataset(store, run.id)
    data["observations"] = []
    # Earlier versions included this prose between category names and selection reasons
    texts = list(dict.fromkeys(export._strings(data)))
    texts.insert(texts.index("Repeated forwards."), item.interpretation)
    fields = {f"f{i}": text for i, text in enumerate(texts, 1)}
    asyncio.run(translate(store, run.id, settings, model.open, "he", fields))
    calls = model.calls
    result = asyncio.run(
        export.export_run(store, run.id, settings, "he", client_factory=model.open)
    )
    assert not result.errors
    assert model.calls == calls
    assert len(result.files) == 5
    for path in result.files:
        assert "South Gate" not in path.read_text(encoding="utf-8")
    dataset = json.loads((result.directory / "dataset.json").read_bytes())
    (record,) = dataset["observations"]
    assert record["interpretation"] == '"Station 7" · Channels · Relay, North Gate'
    assert record["interpretation"] not in list(export._strings(dataset))
    for ext in ("html", "md"):
        localized = (result.directory / f"report.he.{ext}").read_text(encoding="utf-8")
        assert f"{model.translation_prefix}Channels · Relay, North Gate" in localized


def test_expression_distinguishes_a_channel_from_an_uncited_namesake() -> None:
    data = json.loads((SNAPSHOTS / "dataset.json").read_bytes())
    data["channels"].append({"channel_id": 33, "title": "RELAY", "posts": []})
    item = Observation(
        kind="shared_expression",
        evidence_ids=("E9", "E10", "E11", "E12"),
        interpretation="Shared expression.",
    )
    summary = Summary(status="completed", observations=(item,))
    (record,) = export._observations(data, summary)
    assert record["interpretation"] == '"Station 7" · Channels · Relay (11), North Gate'


def test_ambiguous_username_does_not_imply_a_link_to_the_forward_source() -> None:
    message = MessageSnapshot(
        1, NOW, "Via @example", is_forwarded=True, forward_channel_id=22
    )
    seed = ChannelSnapshot(11, NOW, "Relay", posts=(PostSnapshot((message,)),))
    first = ChannelSnapshot(22, NOW, "News", "example")
    second = ChannelSnapshot(33, NOW, "Other", "@Example")
    for a, b in ((first, second), (second, first)):
        evidence = _Evidence([seed, a, b], {}, rules_version=9)
        _, edges = _network([seed, a, b], None, {}, evidence, [], rules_version=9)
        forward, mention = edges
        assert forward["target_channel_id"] == 22
        assert mention["target_channel_id"] is None
        assert evidence.items[mention["evidence_ids"][0]]["target_channel_id"] is None
        for owner in (a, b):
            key = evidence.add(owner, "topic", 1, 1, "message_text")
            assert evidence.items[key]["url"] is None


@pytest.mark.parametrize("history_failed", [False, True])
def test_resolved_alias_invalidates_a_stale_post_url(
    store: RunStore, history_failed: bool
) -> None:
    run = store.create_run("@relay")
    seed = ChannelSnapshot(11, NOW, "Relay", description="@example")
    old = ChannelSnapshot(22, NOW, "Old", "example")
    current = ChannelSnapshot(33, NOW, "Current", "other")
    for step_id, channel in [
        (run.seed_step_id, seed),
        (store.add_selected_step(run.id, "id:22").id, old),
        (store.add_selected_step(run.id, "example").id, current),
    ]:
        attempt = store.start_step(step_id)
        store.bind_channel(attempt, channel.channel_id)
        if history_failed and channel is current:
            store.fail_collection(attempt, "HISTORY_STALLED")
        else:
            store.complete_collection(attempt, channel)

    resolved = {r.step.target: r for r in resolutions(store.list_steps(run.id))}
    channels = [seed, old] if history_failed else [seed, old, current]
    evidence = _Evidence(channels, resolved, rules_version=9)
    _, edges = _network(channels, None, resolved, evidence, [], rules_version=9)
    assert edges[0]["target_channel_id"] == (None if history_failed else 33)
    stale = evidence.add(old, "topic", 5, 5, "message_text")
    assert evidence.items[stale]["url"] is None
    if not history_failed:
        fresh = evidence.add(current, "topic", 5, 5, "message_text")
        assert evidence.items[fresh]["url"] == "https://t.me/other/5"


@pytest.mark.parametrize(
    "kind", ["shared_topic", "contrasting_stances", "shared_endorsement"]
)
def test_comparison_does_not_assign_uncited_or_reversed_stances(kind: str) -> None:
    data = json.loads((SNAPSHOTS / "dataset.json").read_bytes())
    claim = "Both channels endorse the closure claim."
    if kind == "shared_endorsement":
        data["evidence"]["E1"]["stance"] = "endorsement"
        data["channels"][0]["posts"][1]["findings"][0]["stance"] = "endorsement"
        claim = "Both channels reject the claim."
    if kind == "contrasting_stances":
        data["evidence"]["E1"]["stance"] = "rejection"
        data["channels"][0]["posts"][1]["findings"][0]["stance"] = "rejection"
        claim = "Relay endorses the claim and North Gate rejects it."
    item = Observation.model_validate(
        {
            "kind": kind,
            "evidence_ids": ("E1", "E3"),
            "interpretation": claim,
        }
    )
    summary = Summary(status="completed", observations=(item,))
    (result,) = export._observations(data, summary)
    assert claim not in result["interpretation"]
    assert result["evidence_ids"] == ["E1", "E3"]
    if kind == "shared_endorsement":
        assert result["interpretation"].count(" · Endorsement · ") == 2
    if kind == "contrasting_stances":
        assert "Relay #2 · Rejection" in result["interpretation"]
        assert "North Gate #2 · Endorsement" in result["interpretation"]


@pytest.mark.parametrize("local", [True, False])
def test_term_translation_belongs_to_the_channel_that_provided_it(
    store: RunStore, tmp_path: Path, local: bool
) -> None:
    settings = Settings(data_dir=tmp_path, llm_model="test")
    model = Model()
    turns = list(model.turns)
    first, second = json.loads(_profile(False)), json.loads(_profile(True))
    first["terms"] = [{"term": "STATION 7", "language": "de", "translation": "Stop 7"}]
    if not local:
        second["terms"] = []
    turns[turns.index(_profile(False))] = json.dumps(first)
    turns[turns.index(_profile(True))] = json.dumps(second)
    model.turns = iter(turns)
    run = asyncio.run(_pipeline(store, settings, model).run("@relay"))
    assert run.status == RunStatus.COMPLETED
    data = build_dataset(store, run.id)
    terms = [e for e in data["evidence"].values() if e["kind"] == "term"]
    assert len(terms) == 4
    for term in terms:
        if term["channel_id"] == 11:
            assert term["translation"] == "Stop 7"
        else:
            assert term["translation"] is None
            assert term["language"] == ("en" if local else "und")
            if local:
                assert term["term"] == "Station 7"
