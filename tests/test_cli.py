import asyncio
import json
import os
import subprocess
import sys
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from importlib.metadata import version
from io import StringIO
from pathlib import Path
from uuid import uuid4

import pytest
from telethon import errors
from typer.testing import CliRunner

from netira import cli
from netira.ai.client import ModelRequest, ModelResponse, ToolCall
from netira.ai.errors import ModelError
from netira.config import Settings
from netira.domain import Attempt, ChannelSnapshot, MessageSnapshot
from netira.storage import open_store
from netira.telegram.errors import AuthenticationError, CollectionError
from netira.telegram.executor import TelegramRequestExecutor
from netira.telegram.reader import HistoryItem, HistoryPage, TelegramReader

runner = CliRunner()
RUN_ID = str(uuid4())
NOW = datetime(2026, 1, 15, tzinfo=UTC)


@pytest.fixture(autouse=True)
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    for name in os.environ.copy():
        if name.upper().startswith("NETIRA_"):
            monkeypatch.delenv(name)


def installed(*args: str) -> subprocess.CompletedProcess[str]:
    script = Path(sys.executable).with_name(
        "netira.exe" if os.name == "nt" else "netira"
    )
    return subprocess.run(
        [script, *args],
        check=False,
        capture_output=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONUTF8": "1"},
        timeout=30,
    )


def test_installed_help_and_version_skip_configuration() -> None:
    Path(".env").write_text("NETIRA_TELEGRAM_API_ID=broken")
    help_page = installed("--help")
    assert help_page.returncode == 0
    assert "--seed @example" in help_page.stdout
    assert "--resume" in help_page.stdout
    assert not help_page.stderr
    release = installed("--version")
    assert release.returncode == 0
    assert release.stdout.strip() == f"netira {version('netira')}"
    assert not Path("data").exists()


def test_installed_invalid_arguments() -> None:
    result = installed("--seed", "@example", "--quiet", "--verbose")
    assert result.returncode == 2
    assert "--quiet" in result.stderr and "--verbose" in result.stderr
    assert not result.stdout
    assert not Path("data").exists()


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--resume", "invalid"],
        ["--seed", "@seed", "--resume", RUN_ID],
        ["--resume", RUN_ID, "--posts", "50"],
        ["--resume", RUN_ID, "--taxonomy", "missing.yaml"],
        ["--seed", "https://t.me/seed"],
        ["--seed", "@@seed"],
        ["--seed", "@seed", "--posts", "0"],
        ["--seed", "@seed", "--posts", str(2**63)],
        ["--seed", "@seed", "--language", "../../out"],
        ["--seed", "@seed", "--taxonomy", "missing.yaml"],
    ],
)
def test_bad_flags_are_rejected_before_io(args: list[str]) -> None:
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 2
    assert not result.stdout
    assert result.stderr and "NETIRA_TELEGRAM_API_ID" not in result.stderr
    assert not Path("data").exists()


def test_invalid_config_and_credentials_never_echo_secrets() -> None:
    Path(".env").write_text(
        "NETIRA_TELEGRAM_API_HASH=secret-hash\nNETIRA_TELEGRAM_API_ID=not-a-number"
    )
    result = runner.invoke(cli.app, ["--seed", "@seed"])
    assert result.exit_code == 2
    assert "telegram_api_id" in result.stderr
    assert "secret-hash" not in result.output and "not-a-number" not in result.output
    Path(".env").unlink()
    result = runner.invoke(cli.app, ["--seed", "@seed"])
    assert result.exit_code == 2
    assert "NETIRA_TELEGRAM_API_ID" in result.stderr
    assert not Path("data").exists()


@pytest.mark.parametrize("model", ["gpt-6.1-terra", "gpt-6.2-sol"])
def test_incompatible_openai_tool_model_stops_before_collection(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
) -> None:
    monkeypatch.setenv("NETIRA_LLM_MODEL", model)
    monkeypatch.setenv("NETIRA_LLM_API", "chat_completions")
    result = runner.invoke(cli.app, ["--seed", "@seed"])
    assert result.exit_code == 2
    assert model in result.stderr
    assert "NETIRA_LLM_API=responses" in result.stderr
    assert not Path("data").exists()


def test_unknown_run() -> None:
    result = runner.invoke(cli.app, ["--resume", RUN_ID])
    assert result.exit_code == 2
    assert "Unknown run" in result.stderr


def test_terminal_progress_for_interactive_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Interactive(StringIO):
        def isatty(self) -> bool:
            return True

    stream = Interactive()
    monkeypatch.setattr(sys, "stderr", stream)
    with open_store(tmp_path) as store:
        run = store.create_run("@example")
    terminal = cli._Terminal(False, "en")
    terminal.progress(run, "Collecting seed")
    assert terminal.stderr.is_terminal
    assert str(run.id) in stream.getvalue()
    assert "Collecting seed" in stream.getvalue()


class Reader:
    def __init__(self) -> None:
        self.failures: dict[str | int, BaseException] = {}
        self.text = "Private post text"

    @asynccontextmanager
    async def open(
        self, settings: Settings, executor: TelegramRequestExecutor
    ) -> AsyncIterator[TelegramReader]:
        self.executor = executor
        yield self

    async def resolve_channel(self, attempt: Attempt, target: str | int) -> int:
        async def resolve() -> int:
            if target in self.failures:
                raise self.failures[target]
            return 7

        return await self.executor.execute(attempt, "ResolveUsernameRequest", resolve)

    async def get_channel_details(
        self, attempt: Attempt, channel_id: int
    ) -> ChannelSnapshot:
        return ChannelSnapshot(channel_id, NOW, "Private channel title")

    async def get_history(
        self, attempt: Attempt, channel_id: int, offset_id: int
    ) -> HistoryPage:
        message = MessageSnapshot(17, NOW, self.text)
        return HistoryPage((HistoryItem(17, message),), complete=True)


class Model:
    model = "test"

    def __init__(self) -> None:
        self.answers: Iterator[str | ToolCall] = iter(
            [
                ToolCall("1", "get_posts", "{}"),
                '{"posts":[{"post_id":17,"findings":[]}]}',
                json.dumps(
                    {
                        "classification_status": "unrelated",
                        "primary_category": None,
                        "topic_post_ids": [17],
                        "supporting_post_ids": [],
                        "summary": {
                            "first": "This post reports local news.",
                            "second": "No connection to the topic is visible.",
                        },
                        "terms": [],
                        "shortfall_reason": "No terms recur in the sample.",
                    }
                ),
            ]
        )

    async def generate(self, request: ModelRequest) -> ModelResponse:
        if any(tool.name == "get_candidate_evidence" for tool in request.tools):
            if isinstance(request.input, str):
                return ModelResponse(
                    ToolCall(
                        "inspect",
                        "get_candidate_evidence",
                        '{"candidate_ids":["c1"],"cursor":null}',
                    )
                )
            return ModelResponse(
                '{"choices":[{"candidate_id":"c1","rationale":"A direct link.",'
                '"evidence_ids":["c1:r1"]}]}'
            )
        if request.output_type.__name__ == "Translation":
            assert isinstance(request.input, str)
            payload = json.loads(request.input)
            assert payload["language"] == "pt-br"
            translated = [
                {"id": field, "text": "Em foco"} for field in payload["fields"]
            ]
            return ModelResponse(json.dumps({"fields": translated}))
        return ModelResponse(next(self.answers), input_tokens=27, output_tokens=11)


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> Reader:
    reader = Reader()
    model = Model()

    @asynccontextmanager
    async def client(settings: Settings) -> AsyncIterator[Model]:
        yield model

    monkeypatch.setattr(cli, "open_telegram_reader", reader.open)
    monkeypatch.setattr(cli, "open_client", client)
    Path(".env").write_text(
        "NETIRA_TELEGRAM_API_ID=11\nNETIRA_TELEGRAM_API_HASH=test-hash\n"
        "NETIRA_OPENAI_API_KEY=test-key\n"
    )
    return reader


def test_verbose_streams_and_offline_rerender(
    offline: Reader, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NETIRA_DATA_DIR", "saved runs")
    result = runner.invoke(cli.app, ["--seed", "@example", "--verbose"])
    assert result.exit_code == 0, result.output
    assert "Verified citations" in result.stdout
    assert "Posts analyzed 1/1" in result.stdout
    assert "tool=get_posts outcome=OK" in result.stderr
    assert "input_tokens=27" in result.stderr
    assert "Telegram 1/60" in result.stderr and "LLM 3/40" in result.stderr
    for private in (
        "Private post text",
        "Private channel title",
        "test-key",
        "test-hash",
        "This post reports local news.",
        "\x1b",
    ):
        assert private not in result.output
    (output,) = Path("saved runs/runs").iterdir()
    dataset = json.loads((output / "dataset.json").read_text(encoding="utf-8"))
    assert dataset["run"]["post_limit"] == 50
    html = output / "report.html"
    assert html.is_file()
    html.unlink()
    Path(".env").unlink()
    rerun = installed("--resume", output.name, "--quiet")
    assert rerun.returncode == 0, rerun.stderr
    assert rerun.stderr == ""
    assert Path(rerun.stdout.strip()).resolve() == output.resolve()
    assert html.is_file()
    assert not Path("saved runs/telegram.session").exists()


def test_overrides_and_quiet_output(offline: Reader) -> None:
    Path("topics.yaml").write_text(
        'name: Local topics\nversion: "1"\ncategories:\n'
        "  - {id: news, name: News, description: Local events}\n"
    )
    result = runner.invoke(
        cli.app,
        [
            "--seed",
            "@example",
            "--posts",
            "100",
            "--taxonomy",
            "topics.yaml",
            "--language",
            "en",
            "--quiet",
        ],
        env={"NETIRA_REPORT_LANGUAGE": "de"},
    )
    assert result.exit_code == 0, result.output
    assert result.stderr == ""
    output = Path(result.stdout.strip())
    dataset = json.loads((output / "dataset.json").read_text(encoding="utf-8"))
    assert dataset["run"]["post_limit"] == 100
    assert dataset["taxonomy"]["name"] == "Local topics"
    assert not (output / "report.de.md").exists()


def test_partial_results_remain_available(offline: Reader) -> None:
    result = runner.invoke(
        cli.app, ["--seed", "@seed", "--quiet"], env={"NETIRA_LLM_REQUEST_LIMIT": "1"}
    )
    assert result.exit_code == 3, result.output
    assert (Path(result.stdout.strip()) / "dataset.json").exists()
    assert "incomplete" in result.stderr
    assert "limit is exhausted" in result.stderr
    assert "--resume" not in result.stderr


def test_language_override_reuses_saved_translation(
    offline: Reader, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = runner.invoke(
        cli.app, ["--seed", "@seed", "--quiet"], env={"NETIRA_REPORT_LANGUAGE": "pt-BR"}
    )
    assert first.exit_code == 0, first.output
    output = Path(first.stdout.strip())
    translated = output / "report.pt-br.md"
    expected = translated.read_bytes()
    assert expected != (output / "report.md").read_bytes()
    translated.unlink()

    def offline_only(*args: object) -> None:
        pytest.fail("A cached translation should not open a client")

    monkeypatch.setattr(cli, "open_client", offline_only)
    monkeypatch.setattr(cli, "open_telegram_reader", offline_only)
    Path(".env").unlink()
    rerun = runner.invoke(
        cli.app, ["--resume", output.name, "--language", "pt-br", "--quiet"]
    )
    assert rerun.exit_code == 0, rerun.output
    assert translated.read_bytes() == expected

    english = runner.invoke(cli.app, ["--resume", output.name, "--quiet"])
    assert english.exit_code == 0
    assert not english.stderr
    assert not list(output.glob("archive-*"))
    assert Path(english.stdout.strip()) == output
    assert translated.read_bytes() == expected


@pytest.mark.parametrize(
    ("failure", "status"),
    [
        (errors.FloodWaitError(request=None, capture=120), 4),
        (asyncio.CancelledError(), 130),
        (CollectionError("CHANNEL_NOT_FOUND"), 1),
        (RuntimeError("test-key"), 1),
    ],
)
def test_failed_collection_and_resume_hint(
    offline: Reader, failure: BaseException, status: int
) -> None:
    offline.failures["seed"] = failure
    result = runner.invoke(cli.app, ["--seed", "@seed", "--quiet"])
    assert result.exit_code == status, result.output
    assert not result.stdout
    assert "test-key" not in result.stderr
    assert "netira --resume " in result.stderr
    if status == 4:
        run_id = result.stderr.split("--resume ")[-1].strip()
        Path(".env").unlink()
        blocked = runner.invoke(cli.app, ["--resume", run_id])
        assert blocked.exit_code == 4
        assert run_id in blocked.stderr


def test_authentication_failed_after_seed_collection(offline: Reader) -> None:
    offline.text = "Follow @other"
    offline.failures["other"] = AuthenticationError("Session expired")
    result = runner.invoke(cli.app, ["--seed", "@seed", "--quiet"])
    assert result.exit_code == 3, result.output
    output = Path(result.stdout.strip())
    assert (output / "report.md").is_file()
    data = json.loads((output / "dataset.json").read_text(encoding="utf-8"))
    assert data["run"]["status"] == "failed"
    assert data["discovery"][0]["error_code"] == "AUTHENTICATION_FAILED"
    assert "--resume" in result.stderr


def test_resume_preserves_saved_configuration(offline: Reader) -> None:
    offline.failures["seed"] = asyncio.CancelledError()
    interrupted = runner.invoke(
        cli.app, ["--seed", "@seed", "--quiet", "--posts", "75"]
    )
    assert interrupted.exit_code == 130
    run_id = interrupted.stderr.split("--resume ")[-1].strip()
    offline.failures.clear()
    args = ["--resume", run_id, "--quiet"]
    rejected = runner.invoke(cli.app, args, env={"NETIRA_LLM_MODEL": "changed"})
    assert rejected.exit_code == 2
    assert "different model" in rejected.stderr
    completed = runner.invoke(cli.app, args)
    assert completed.exit_code == 0, completed.output
    data = json.loads(
        (Path(completed.stdout.strip()) / "dataset.json").read_text(encoding="utf-8")
    )
    assert data["run"]["post_limit"] == 75


def test_changed_export_keeps_old_report_and_dataset_together(offline: Reader) -> None:
    initial = runner.invoke(
        cli.app, ["--seed", "@seed", "--quiet", "--language", "pt-BR"]
    )
    assert initial.exit_code == 0
    directory = Path(initial.stdout.strip())
    previous = directory / "dataset.json"
    original = previous.read_bytes()
    earlier = json.loads(original)
    earlier["evidence"]["E99"] = {"post_id": 88}
    previous.write_text(json.dumps(earlier), encoding="utf-8")
    rerun = runner.invoke(cli.app, ["--resume", directory.name, "--quiet"])
    assert rerun.exit_code == 0
    assert Path(rerun.stdout.strip()) == directory
    (archive,) = directory.glob("archive-*")
    assert str(archive) in rerun.stderr
    assert (archive / "report.pt-br.md").is_file()
    assert json.loads((archive / "dataset.json").read_bytes()) == earlier
    assert not (directory / "report.pt-br.md").exists()
    assert previous.read_bytes() == original


def test_insufficient_translation_budget_does_not_suggest_impossible_resume(
    offline: Reader, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("netira.reporting.translation._BATCH_BYTES", 3500)
    result = runner.invoke(
        cli.app,
        ["--seed", "@seed", "--quiet", "--language", "pt-BR"],
        env={"NETIRA_LLM_REQUEST_LIMIT": "4"},
    )
    assert result.exit_code == 3
    assert "Translation batches remaining: 2" in result.stderr
    assert "Model requests available: 1" in result.stderr
    assert "--resume" not in result.stderr
    folder = Path(result.stdout.strip())
    assert (folder / "report.html").is_file()
    assert not (folder / "report.pt-br.md").exists()
    assert (
        json.loads((folder / "dataset.json").read_bytes())["run"]["llm_requests_used"]
        == 3
    )


def test_partial_analysis_can_resume_in_english_when_translation_cannot_fit(
    offline: Reader, monkeypatch: pytest.MonkeyPatch
) -> None:
    offline.text = "Follow @other"
    offline.failures["other"] = CollectionError("CHANNEL_NOT_FOUND")
    monkeypatch.setattr("netira.reporting.translation._BATCH_BYTES", 3500)
    result = runner.invoke(
        cli.app,
        ["--seed", "@seed", "--quiet", "--language", "pt-BR"],
        env={"NETIRA_LLM_REQUEST_LIMIT": "6"},
    )
    assert result.exit_code == 3, result.output
    folder = Path(result.stdout.strip())
    assert "BUDGET_EXHAUSTED" in result.stderr
    assert f"netira --resume {folder.name} --language en" in result.stderr
    assert "--language pt-br" not in result.stderr


@pytest.mark.parametrize("code", ["MODEL_CONTEXT_EXCEEDED", "CHANNEL_ID_CHANGED"])
def test_terminal_failure_does_not_suggest_an_ineffective_resume(
    offline: Reader, monkeypatch: pytest.MonkeyPatch, code: str
) -> None:
    if code == "CHANNEL_ID_CHANGED":
        offline.text = "Follow @other"
        offline.failures["other"] = CollectionError(code)
    else:

        async def overflow(self: Model, request: ModelRequest) -> ModelResponse:
            raise ModelError(code)

        monkeypatch.setattr(Model, "generate", overflow)
    result = runner.invoke(cli.app, ["--seed", "@seed", "--quiet"])
    assert result.exit_code == 3, result.output
    assert "--resume" not in result.stderr
    assert code in result.stderr
    assert "new investigation" in result.stderr


@pytest.mark.parametrize("limit", [1, 2, 3])
def test_context_overflow_allows_retrying_collection_only_with_budget(
    offline: Reader, monkeypatch: pytest.MonkeyPatch, limit: int
) -> None:
    offline.text = "Follow @other"
    offline.failures["other"] = CollectionError("CHANNEL_NOT_FOUND")
    generate = Model.generate

    async def overflow(self: Model, request: ModelRequest) -> ModelResponse:
        if any(tool.name == "get_candidate_evidence" for tool in request.tools):
            return await generate(self, request)
        raise ModelError("MODEL_CONTEXT_EXCEEDED")

    monkeypatch.setattr(Model, "generate", overflow)
    result = runner.invoke(
        cli.app,
        ["--seed", "@seed", "--quiet"],
        env={"NETIRA_TELEGRAM_REQUEST_LIMIT": str(limit)},
    )
    assert result.exit_code == 3, result.output
    assert ("--resume" in result.stderr) == (limit == 3)


@pytest.mark.parametrize("language", ["en", "pt-br"])
def test_retrying_an_alias_can_complete_collection_without_model_budget(
    offline: Reader, language: str
) -> None:
    offline.text = "Follow @other"
    offline.failures["other"] = CollectionError("CHANNEL_NOT_FOUND")
    result = runner.invoke(
        cli.app,
        ["--seed", "@seed", "--quiet", "--language", language],
        env={"NETIRA_TELEGRAM_REQUEST_LIMIT": "3", "NETIRA_LLM_REQUEST_LIMIT": "5"},
    )
    assert result.exit_code == 3, result.output
    folder = Path(result.stdout.strip())
    assert "model request limit is exhausted" in result.stderr
    assert f"netira --resume {folder.name} --language en" in result.stderr

    offline.failures.clear()
    retry = runner.invoke(
        cli.app, ["--resume", folder.name, "--language", "en", "--quiet"]
    )
    assert retry.exit_code == 0, retry.output
    data = json.loads((folder / "dataset.json").read_bytes())
    assert data["issues"] == []
    assert data["run"]["llm_requests_used"] == 5
    assert data["run"]["telegram_requests_used"] == 3


@pytest.mark.parametrize("seed_failed", [True, False])
def test_exhausted_telegram_budget_does_not_suggest_impossible_resume(
    offline: Reader, seed_failed: bool
) -> None:
    offline.text = "Follow @other"
    if seed_failed:
        offline.failures["seed"] = CollectionError("CHANNEL_NOT_FOUND")
    result = runner.invoke(
        cli.app,
        ["--seed", "@seed", "--quiet"],
        env={"NETIRA_TELEGRAM_REQUEST_LIMIT": "1"},
    )
    assert result.exit_code == (1 if seed_failed else 3), result.output
    assert "--resume" not in result.stderr
    if seed_failed:
        assert "CHANNEL_NOT_FOUND" in result.stderr
        assert "NETIRA_TELEGRAM_REQUEST_LIMIT" not in result.stderr
    else:
        assert "NETIRA_TELEGRAM_REQUEST_LIMIT" in result.stderr
        data = json.loads((Path(result.stdout.strip()) / "dataset.json").read_bytes())
        assert data["channels"][0]["profile"]
        assert data["discovery"][0]["error_code"] == "BUDGET_EXHAUSTED"
