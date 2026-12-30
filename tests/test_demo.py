import json
import os
import socket
from functools import partial
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx2
import pytest
from typer.testing import CliRunner

from netira import cli, demo
from netira.ai.adapters import open_client
from netira.reporting.dataset import build_dataset
from netira.reporting.export import _strings
from netira.reporting.html import render_html
from netira.reporting.synthesis import _input_hash
from netira.storage import open_store

runner = CliRunner()
SAMPLE = Path("fixtures/scenario.json")
DEMO_DIR = Path("data/demo")
NOW = "2026-01-01T00:00:00Z"
type Record = dict[str, Any]


def _channel(cid: int, name: str, *, relay: bool) -> Record:
    posts = []
    results: list[Record] = []
    for pid in (4, 3, 2, 1):
        message = {
            "message_id": pid,
            "published_at": NOW,
            "text": f"River level at station {pid}.",
            "is_forwarded": relay,
            "forward_channel_id": 22 if relay else None,
        }
        posts.append({"messages": [message]})
        results.append({"post_id": pid, "findings": []})
    return {
        "snapshot": {
            "channel_id": cid,
            "title": name,
            "username": name.lower(),
            "observed_at": NOW,
            "posts": posts,
        },
        "classifications": {"posts": results},
        "assessment": {
            "classification_status": "unrelated",
            "primary_category": None,
            "topic_post_ids": [4, 3],
            "supporting_post_ids": [],
            "summary": {
                "first": "The sample contains river updates.",
                "second": "The posts give station numbers.",
            },
            "terms": [{"term": "River", "language": "en", "translation": None}],
            "shortfall_reason": "Only one term selected.",
        },
    }


@pytest.fixture(autouse=True)
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    for name in os.environ.copy():
        if name.upper().startswith(("NETIRA_", "OPENAI_")):
            monkeypatch.delenv(name)

    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("Unexpected network or provider access")

    monkeypatch.setattr(cli, "open_telegram_reader", unexpected)
    monkeypatch.setattr(cli, "open_client", unexpected)
    monkeypatch.setattr(socket, "getaddrinfo", unexpected)
    if os.name != "nt":  # Windows uses a loopback connection for the event loop.
        monkeypatch.setattr(socket.socket, "connect", unexpected)


@pytest.fixture
def sample(monkeypatch: pytest.MonkeyPatch) -> Record:
    monkeypatch.setattr(demo, "DEMO_DATA", SAMPLE.parent)
    choice = {
        "candidate_id": "c1",
        "target": "id:22",
        "rationale": "Repeated station updates.",
        "evidence": {
            "c1:r4": {
                "kind": "forward",
                "origin": "message",
                "post_id": 1,
                "message_id": 1,
                "answer_index": None,
            }
        },
    }
    data = {
        "taxonomy": {
            "name": "Weather",
            "version": "1",
            "categories": [{"id": "rain", "name": "Rain", "description": "Rainfall"}],
        },
        "channels": [
            _channel(11, "Relay", relay=True),
            _channel(22, "Stations", relay=False),
        ],
        "selection": {"discovered": 1, "inspected_ids": ["c1"], "choices": [choice]},
        "summary": {
            "observations": [
                {
                    "kind": "repeated_forwarding",
                    "evidence_ids": ["E1", "E2"],
                    "interpretation": "Repeated forwarding.",
                }
            ]
        },
    }
    SAMPLE.parent.mkdir(parents=True)
    SAMPLE.write_text(json.dumps(data))
    return data


@pytest.mark.parametrize(
    "args",
    [
        ["--demo", "--resume", str(uuid4())],
        ["--demo", "--live-llm", "--resume", str(uuid4())],
        ["--demo", "--seed", "@stations"],
        ["--demo", "--posts", "50"],
        ["--demo", "--taxonomy", "file.yaml"],
        ["--demo", "--language", "fr"],
        ["--seed", "@stations", "--live-llm"],
    ],
)
def test_bad_flags_stop_before_opening_storage(args: list[str]) -> None:
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 2
    assert "--demo" in result.stderr or "--language" in result.stderr
    assert not Path("data").exists()


def test_missing_sample_never_creates_a_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(demo, "DEMO_DATA", SAMPLE.parent)
    result = runner.invoke(cli.app, ["--demo"])
    assert result.exit_code == 2 and "scenario.json" in result.stderr
    assert not Path("data").exists()


def test_bundled_demo_runs_in_an_empty_directory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NETIRA_DATA_DIR", "output")
    result = runner.invoke(cli.app, ["--demo", "--language", "he", "--quiet"])
    assert result.exit_code == 0, result.output
    directory = Path(result.stdout.strip())
    assert directory.parent == Path("output/demo/runs")
    assert {p.name for p in directory.iterdir()} == {
        "dataset.json",
        "report.md",
        "report.html",
        "report.he.md",
        "report.he.html",
    }
    data = json.loads((directory / "dataset.json").read_bytes())
    assert data["run"]["mode"] == "demo_offline"
    assert [len(ch["posts"]) for ch in data["channels"]] == [50, 50]
    assert data["forwarding"][0]["posts"] == 46
    assert data["forwarding"][0]["total"] == 50
    reports = [
        (directory / name).read_text(encoding="utf-8")
        for name in ("report.md", "report.he.md")
    ]
    example = Path(__file__).resolve().parents[1] / "examples" / "demo"
    expected = json.loads((example / "dataset.json").read_bytes())
    assert (example / "report.html").read_text(encoding="utf-8") == render_html(
        expected, "en", {}
    )
    for key in ("id", "created_at"):
        expected["run"][key] = data["run"][key]
    assert data == expected
    assert reports[0] == (example / "report.md").read_text(encoding="utf-8")

    comparisons = [o for o in data["observations"] if o["kind"] == "shared_topic"]
    assert len(comparisons) == 2
    for comparison, seconds in zip(comparisons, (43, 17), strict=True):
        forward, *quotes = comparison["evidence_ids"]
        ref = data["evidence"][forward]
        assert ref["kind"] == "forward"
        pair = next(m for m in data["redistributions"] if forward in m["evidence_ids"])
        assert pair["delay_seconds"] == seconds
        assert {
            (data["evidence"][k]["channel_id"], data["evidence"][k]["post_id"])
            for k in quotes
        } == {
            (ref["channel_id"], ref["post_id"]),
            (ref["target_channel_id"], pair["target_post_id"]),
        }
        for text in reports:
            line = next(
                line
                for line in text.splitlines()
                if line.startswith("- **") and f"{seconds} s." in line
            )
            assert all(
                f"[{key}](#{key.lower()})" in line for key in comparison["evidence_ids"]
            )
    for channel in data["channels"]:
        profile = channel["profile"]
        for kind, ids, posts in (
            ("topic", channel["topic_evidence_ids"], profile["topic_post_ids"]),
            (
                "finding",
                channel["supporting_evidence_ids"],
                profile["supporting_post_ids"],
            ),
        ):
            citations = [data["evidence"][key] for key in ids]
            assert citations and all(c["kind"] == kind for c in citations)
            assert {c["post_id"] for c in citations} == set(posts)
            for text in reports:
                assert all(f"[{key}](#{key.lower()})" in text for key in ids)
    assert not list(Path.cwd().rglob("scenario.json"))
    assert not list(Path.cwd().rglob("he.json"))


def test_old_neutral_exports_keep_the_saved_summary_hash(
    sample: Record, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = runner.invoke(cli.app, ["--demo", "--quiet"])
    assert result.exit_code == 0, result.output
    path = Path(result.stdout.strip())
    run_id = UUID(path.name)
    original = json.loads((path / "dataset.json").read_bytes())
    with open_store(DEMO_DIR) as store:
        config = store.analysis.load_config(run_id)
        assert config
        legacy = config.model_copy(update={"rules_version": 6})
        monkeypatch.setattr(store.analysis, "load_config", lambda run: legacy)
        profiles = {}
        for channel in original["channels"]:
            cid = channel["channel_id"]
            profile = store.analysis.load_profile(run_id, cid)
            assert profile
            profiles[cid] = profile.model_copy(
                update={
                    "supporting_post_ids": profile.topic_post_ids,
                    "topic_post_ids": (),
                }
            )
            saved = channel["profile"]
            saved["supporting_post_ids"] = saved.pop("topic_post_ids")
            channel["supporting_evidence_ids"] = channel.pop("topic_evidence_ids")
        monkeypatch.setattr(
            store.analysis, "load_profile", lambda run, cid: profiles[cid]
        )
        rebuilt = build_dataset(store, run_id)
    assert rebuilt["channels"] == original["channels"]
    assert _input_hash(rebuilt) == _input_hash(original)


def test_offline_demo_isolated_repeated_and_localized(
    sample: Record, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = runner.invoke(cli.app, ["--demo", "--quiet"])
    assert first.exit_code == 0, first.output
    directory = Path(first.stdout.strip())
    assert directory.parent == Path("data/demo/runs")
    assert not first.stderr
    assert (DEMO_DIR / "netira.sqlite3").exists()
    assert not Path("data/netira.sqlite3").exists()
    data = json.loads((directory / "dataset.json").read_bytes())
    assert data["run"]["mode"] == "demo_offline"
    assert data["run"]["telegram_requests_used"] == 0
    assert data["run"]["model"] == "scripted"
    assert data["discovery"][0]["evidence_ids"] == ["E4"]
    markdown = (directory / "report.md").read_text(encoding="utf-8")
    for channel in data["channels"]:
        assert channel["supporting_evidence_ids"] == []
        ids = channel["topic_evidence_ids"]
        assert len(ids) == 2
        for key, pid in zip(ids, [4, 3], strict=True):
            citation = data["evidence"][key]
            assert citation["kind"] == "topic"
            assert citation["channel_id"] == channel["channel_id"]
            assert citation["post_id"] == citation["message_id"] == pid
            assert citation["quote"] == f"River level at station {pid}."
            assert f'<a id="{key.lower()}">' in markdown
        assert f"The sample contains river updates. [{ids[0]}]" in markdown
    assert data["forwarding"][0]["posts"] == 4
    assert all(r["url"] is None for r in data["evidence"].values())

    monkeypatch.setenv("NETIRA_OPENAI_API_KEY", "unused")
    monkeypatch.setenv("NETIRA_TELEGRAM_API_ID", "invalid")
    monkeypatch.setenv("NETIRA_LLM_API", "invalid")
    monkeypatch.setenv("NETIRA_CLASSIFICATION_BATCH_SIZE", "1")
    translations = {text: f"Local {text}" for text in _strings(data)}
    SAMPLE.with_name("he.json").write_text(json.dumps(translations))
    second = runner.invoke(cli.app, ["--demo", "--language", "he", "--verbose"])
    assert second.exit_code == 0, second.output
    assert second.stderr.count("tool=get_candidate_evidence outcome=OK") == 2
    assert second.stderr.count("tool=get_posts outcome=OK") == 2
    assert second.stderr.count("tool=check_terms outcome=OK") == 2
    assert "unused" not in second.output
    paths = set(directory.parent.iterdir()) - {directory}
    (new,) = paths
    assert "Local Offline demo" in (new / "report.he.md").read_text(encoding="utf-8")
    assert (new / "report.he.html").is_file()
    assert (
        json.loads((new / "dataset.json").read_bytes())["channels"] == data["channels"]
    )
    assert not list(Path("data").rglob("*.session*"))


def test_demo_cannot_be_resumed_as_an_ordinary_run(
    sample: Record, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = runner.invoke(cli.app, ["--demo", "--quiet"])
    resumed = runner.invoke(cli.app, ["--resume", Path(result.stdout.strip()).name])
    assert resumed.exit_code == 2 and "Unknown run ID" in resumed.stderr
    monkeypatch.setenv("NETIRA_DATA_DIR", str(DEMO_DIR))
    direct = runner.invoke(cli.app, ["--resume", Path(result.stdout.strip()).name])
    assert direct.exit_code == 2 and "Demo runs cannot be resumed" in direct.stderr


def test_missing_translation_exports_english_without_fallback(sample: Record) -> None:
    result = runner.invoke(cli.app, ["--demo", "--language", "he", "--quiet"])
    assert result.exit_code == 3 and "Hebrew" in result.stderr
    assert "--resume" not in result.stderr
    directory = Path(result.stdout.strip())
    assert {p.name for p in directory.iterdir()} == {
        "report.md",
        "report.html",
        "dataset.json",
    }


def test_mismatched_demo_evidence_stops_replay(sample: Record) -> None:
    sample["selection"]["choices"][0]["evidence"]["c1:r4"]["post_id"] = 2
    SAMPLE.write_text(json.dumps(sample))
    result = runner.invoke(cli.app, ["--demo"])
    assert result.exit_code != 0 and "citation" in result.stderr
    assert "--resume" not in result.stderr


def test_live_demo_requires_only_model_credentials(sample: Record) -> None:
    result = runner.invoke(cli.app, ["--demo", "--live-llm"])
    assert result.exit_code == 2 and "NETIRA_OPENAI_API_KEY" in result.stderr
    assert "NETIRA_TELEGRAM" not in result.stderr
    assert not (DEMO_DIR / "netira.sqlite3").exists()


def test_live_demo_keeps_selection_local_and_uses_provider_for_analysis(
    sample: Record, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NETIRA_OPENAI_API_KEY", "test")
    monkeypatch.setenv("NETIRA_LLM_MODEL", "demo-test")
    monkeypatch.setenv("NETIRA_TELEGRAM_API_ID", "invalid")
    monkeypatch.setenv("NETIRA_TELEGRAM_REQUEST_LIMIT", "invalid")
    tasks = []
    source = sample["channels"][0]

    def respond(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        assert body["model"] == "demo-test"
        task = body["text"]["format"]["name"]
        tasks.append(task)
        item: Record
        if task == "ClassifiedBatch" and len(body["input"]) == 2:
            item = {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "read",
                "name": "get_posts",
                "arguments": "{}",
            }
        else:
            answer: Record
            if task == "ClassifiedBatch":
                assert "River level" in body["input"][-1]["output"]
                answer = source["classifications"]
            elif task == "Assessment":
                answer = source["assessment"]
                answer["summary"]["first"] = "Provider assessment."
            elif task == "Observations":
                answer = {"observations": []}
            elif task == "Translation":
                fields = json.loads(body["input"][-1]["content"])["fields"]
                answer = {
                    "fields": [
                        {"id": key, "text": f"Translated {value}"}
                        for key, value in fields.items()
                    ]
                }
            else:
                pytest.fail(f"Unexpected provider task {task}")
            item = {
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": json.dumps(answer)}],
            }
        return httpx2.Response(
            200, json={"status": "completed", "model": "demo-test", "output": [item]}
        )

    monkeypatch.setattr(
        cli,
        "open_client",
        partial(open_client, transport=httpx2.MockTransport(respond)),
    )
    result = runner.invoke(
        cli.app, ["--demo", "--live-llm", "--language", "fr", "--quiet"]
    )
    assert result.exit_code == 0, result.output
    directory = Path(result.stdout.strip())
    data = json.loads((directory / "dataset.json").read_bytes())
    assert data["run"]["mode"] == "demo_live_llm"
    assert data["observations"] == []
    assert tasks.count("ClassifiedBatch") == 4
    assert tasks.count("Assessment") == 2
    assert tasks.count("Observations") == 1
    assert "Translation" in tasks
    translated = (directory / "report.fr.md").read_text(encoding="utf-8")
    assert "Translated The analysis found no evidence" in translated
    assert "Translated Provider assessment." in translated


def test_invalid_saved_summary_is_not_a_credentials_error(sample: Record) -> None:
    sample["summary"]["observations"][0]["evidence_ids"] = ["E1", "E98"]
    SAMPLE.write_text(json.dumps(sample))
    result = runner.invoke(cli.app, ["--demo"])
    assert result.exit_code == 1
    assert "Saved demo answer failed validation" in result.stderr
    assert "CREDENTIALS" not in result.stderr and "--resume" not in result.stderr


@pytest.mark.parametrize(
    "limit", ["NETIRA_LLM_TOOL_ROUND_LIMIT", "NETIRA_LLM_REQUEST_LIMIT"]
)
def test_selection_limits_never_send_a_partial_sample_to_provider(
    sample: Record, monkeypatch: pytest.MonkeyPatch, limit: str
) -> None:
    monkeypatch.setenv("NETIRA_OPENAI_API_KEY", "unused")
    monkeypatch.setenv(limit, "1")
    result = runner.invoke(cli.app, ["--demo", "--live-llm"])
    assert result.exit_code in (2, 3), result.output
    assert "limit" in result.stderr.lower()
    assert "--resume" not in result.stderr
