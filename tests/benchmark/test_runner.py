import asyncio
import json
import os
import subprocess
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path

import pytest

from evaluation import __main__ as cli
from evaluation.dataset import Case, Dataset, Scenario, load_dataset
from evaluation.report import render
from evaluation.runner import Rates, Run, evaluate
from evaluation.scoring import score, score_profile
from netira.ai.client import ModelRequest, ModelResponse, ToolCall, ToolResult
from netira.ai.errors import ModelError, TransientModelError
from netira.config import Settings
from netira.taxonomy import load_taxonomy

DATA = Dataset(
    cases=tuple(
        Case(
            id=f"hidden-{i}",
            text=f"Public news {i}",
            language="hidden-language",
            expected=(),
        )
        for i in range(2)
    ),
    scenarios=(
        Scenario(
            id="hidden-group",
            posts=("hidden-0", "hidden-1"),
            status="unrelated",
            primary=None,
        ),
    ),
)
GET = ToolCall("read", "get_posts", "{}")
PROFILE = json.dumps(
    {
        "classification_status": "unrelated",
        "primary_category": None,
        "topic_post_ids": [1],
        "supporting_post_ids": [],
        "summary": {"first": "Public news.", "second": "No findings."},
        "terms": [],
        "shortfall_reason": "Short post.",
    }
)


def batch(*ids: int) -> str:
    return json.dumps({"posts": [{"post_id": i, "findings": []} for i in ids]})


class Script:
    model = "test"

    def __init__(self, *responses: str | ToolCall | ModelError):
        self.responses = iter(responses)
        self.requests: list[ModelRequest] = []
        self.conversations = 0

    @asynccontextmanager
    async def open(self, settings: Settings) -> AsyncIterator["Script"]:
        self.conversations += 1
        yield self

    async def generate(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        turn = next(self.responses)
        if isinstance(turn, ModelError):
            raise turn
        return ModelResponse(turn, 100, 10, "provider-model")


def execute(script: Script, size: int = 2, limit: int = 40) -> Run:
    settings = Settings.model_construct(
        classification_batch_size=size, llm_request_limit=limit
    )
    return asyncio.run(
        evaluate(
            DATA,
            load_taxonomy(),
            settings,
            client_factory=script.open,
            rates=Rates(input_per_million=2, output_per_million=10),
        )
    )


def test_same_profile_for_two_batch_sizes_and_private_references() -> None:
    for size, script in [
        (1, Script(GET, batch(1), GET, batch(2), PROFILE)),
        (2, Script(GET, batch(1, 2), PROFILE)),
    ]:
        run = execute(script, size)
        assert not run.errors
        assert script.conversations == (2 // size) + 1
        assert score(run).exact == 2
        assert score_profile(run, DATA.scenarios[0]).status_correct
        assert run.profiles["hidden-group"].posts_analyzed == 2
        assert all("hidden-" not in str(r.input) for r in script.requests)
        result = script.requests[1].input
        assert isinstance(result, ToolResult)
        assert len(json.loads(result.output)["posts"]) == size
        assert run.estimated_usd() == pytest.approx(0.0003 * len(script.requests))
        assert {c.model for c in run.calls} == {"provider-model"}
        assert Run.model_validate_json(run.model_dump_json()) == run
        assert "hidden-group" in render(run)


@pytest.mark.parametrize("field", ["topic_post_ids", "supporting_post_ids"])
def test_saved_profile_cannot_cite_posts_outside_its_sample(field: str) -> None:
    data = execute(Script(GET, batch(1, 2), PROFILE)).model_dump()
    data["profiles"]["hidden-group"][field] = [3]
    with pytest.raises(ValueError, match="Profile does not match"):
        Run.model_validate(data)


def test_load_profile_saved_before_separate_topic_citations() -> None:
    data = execute(Script(GET, batch(1, 2), PROFILE)).model_dump()
    data["config"]["rules_version"] = 6
    profile = data["profiles"]["hidden-group"]
    profile["supporting_post_ids"] = profile.pop("topic_post_ids")
    run = Run.model_validate(data)
    saved = run.profiles["hidden-group"]
    assert saved.topic_post_ids == ()
    assert saved.supporting_post_ids == (1,)
    assert "<strong>Sources</strong> hidden-0" in render(run)


def test_evaluation_distinguishes_topic_and_assessment_citations() -> None:
    run = execute(Script(GET, batch(1, 2), PROFILE))
    run.profiles["hidden-group"].supporting_post_ids = (2,)
    html = render(run)
    assert "<strong>Topic sources</strong> hidden-0</p>" in html
    assert "<strong>Assessment sources</strong> hidden-1</p>" in html


def test_failed_correction_preserves_valid_siblings_and_skips_profile() -> None:
    run = execute(Script(GET, batch(1), batch()))
    assert set(run.posts) == {"hidden-0"}
    assert run.errors == {
        "batch 1": "INVALID_EVIDENCE",
        "profile hidden-group": "INCOMPLETE_POSTS",
    }
    assert not run.profiles
    assert score(run).exact == 1


def test_retries_charge_budget_and_incomplete_usage_hides_estimate() -> None:
    run = execute(
        Script(TransientModelError("TEMPORARY", retry_after=0), GET, batch(1, 2)),
        limit=3,
    )
    assert run.errors == {"profile hidden-group": "BUDGET_EXHAUSTED"}
    assert len(run.calls) == 3
    assert run.calls[0].error == "TEMPORARY"
    assert run.estimated_usd() is None
    assert "BUDGET_EXHAUSTED" in render(run)


def test_quota_stops_before_another_batch() -> None:
    script = Script(ModelError("MODEL_QUOTA"))
    result = execute(script, size=1)
    assert script.conversations == 1
    assert result.errors == {"batch 1": "MODEL_QUOTA"}
    assert not result.posts


def test_complete_holdout_through_production_tools_without_network() -> None:
    dataset = load_dataset("holdout")
    turns: list[str | ToolCall] = []
    for start in range(1, 251, 50):
        turns.extend([GET, batch(*range(start, start + 50))])
    ids = {case.id: i for i, case in enumerate(dataset.cases, 1)}
    for group in dataset.scenarios:
        answer = json.loads(PROFILE)
        answer["topic_post_ids"] = [ids[group.posts[0]]]
        turns.append(json.dumps(answer))
    script = Script(*turns)
    run = asyncio.run(
        evaluate(
            dataset,
            load_taxonomy(),
            Settings.model_construct(),
            client_factory=script.open,
        )
    )
    assert not run.errors
    assert len(run.profiles) == 8
    assert len(run.calls) == 18
    assert score(run).exact == 50
    assert score(run).categories.missed == 200
    assert score(run).endorsed_posts.missed == 50
    assert score(run).covered == 0
    assert 'class="review"' in render(run)


def test_compare_subprocess_without_credentials_or_valid_environment(
    tmp_path: Path,
) -> None:
    first = execute(Script(GET, batch(1, 2), PROFILE))
    second = execute(Script(GET, batch(1), batch()))
    paths = [tmp_path / "a.json", tmp_path / "b.json"]
    for path, run in zip(paths, [first, second], strict=True):
        path.write_text(run.model_dump_json(), encoding="utf-8")
    target = tmp_path / "out"
    command: list[str | Path] = [
        sys.executable,
        "-m",
        "evaluation",
        "compare",
        *paths,
        "--output",
        target,
    ]
    env = {**os.environ, "NETIRA_LLM_API": "unusable"}
    result = subprocess.run(
        command, check=False, capture_output=True, env=env, timeout=30
    )
    assert result.returncode == 0, result.stderr
    html = (target / "comparison.html").read_text(encoding="utf-8")
    assert html == render(first, second)
    assert (
        subprocess.run(
            command, check=False, capture_output=True, env=env, timeout=30
        ).returncode
        == 2
    )


def test_run_and_compare_cli_use_local_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NETIRA_OPENAI_API_KEY", "offline-test-key")
    monkeypatch.setenv("NETIRA_LLM_BASE_URL", "")
    monkeypatch.setenv("NETIRA_LLM_API", "responses")
    root = tmp_path / "fixtures"
    root.mkdir()
    (root / "cases.jsonl").write_text(
        "\n".join(c.model_dump_json() for c in DATA.cases), encoding="utf-8"
    )
    for name, script, code in [
        ("ok", Script(GET, batch(1, 2)), 0),
        ("partial", Script(GET, batch(1), batch()), 1),
    ]:
        monkeypatch.setattr(
            cli, "evaluate", partial(evaluate, client_factory=script.open)
        )
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "evaluation",
                "run",
                "--dataset",
                "fixtures",
                "--batch-size",
                "2",
                "--model",
                "test",
                "--rates",
                "2",
                "10",
                "--output",
                f"data/evaluation/{name}",
            ],
        )
        assert cli.main() == code
        folder = tmp_path / "data" / "evaluation" / name
        payload = (folder / "run.json").read_bytes()
        assert b"offline-test-key" not in payload
        result = Run.model_validate_json(payload)
        assert result.config.batch_size == 2 and result.config.model == "test"
        assert result.dataset_name == "fixtures"
        assert result.estimated_usd() is not None
        assert (folder / "report.html").read_text(encoding="utf-8") == render(result)
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluation", "compare", "ok", "partial", "--output", "comparison"],
    )
    assert cli.main() == 0
    assert (tmp_path / "comparison" / "comparison.html").exists()


def test_invalid_rates_fail_before_creating_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NETIRA_OPENAI_API_KEY", "offline-test-key")
    monkeypatch.setenv("NETIRA_LLM_BASE_URL", "")
    monkeypatch.setattr(sys, "argv", ["evaluation", "run", "--rates", "nan", "2"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert not (tmp_path / "data").exists()
