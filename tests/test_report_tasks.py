import asyncio
import json
import os
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from netira.ai.adapters import open_client
from netira.ai.client import LLMClient, ModelRequest, ModelResponse
from netira.ai.errors import ModelError
from netira.analysis.config import AnalysisConfig
from netira.analysis.profile import textless_profile
from netira.analysis.selection import Selection
from netira.config import ConfigurationError, Settings
from netira.domain import ChannelSnapshot, RunStatus
from netira.reporting.dataset import build_dataset
from netira.reporting.synthesis import ensure_summary, load_summary, synthesize
from netira.reporting.translation import translate
from netira.storage import BudgetExhaustedError, RunStore, StateError, open_store
from netira.storage.models import SynthesisRow
from netira.taxonomy import load_taxonomy

type Record = dict[str, Any]


class Script:
    model = "test"

    def __init__(self, *answers: Record | BaseException):
        self.answers = iter(answers)
        self.requests: list[ModelRequest] = []

    @asynccontextmanager
    async def open(self, settings: Settings) -> AsyncIterator[LLMClient]:
        yield self

    async def generate(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        answer = next(self.answers)
        if isinstance(answer, BaseException):
            raise answer
        return ModelResponse(json.dumps(answer))


@pytest.fixture(autouse=True)
def isolate_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    for name in list(os.environ):
        if name.upper().startswith("NETIRA_"):
            monkeypatch.delenv(name)


@pytest.fixture
def store(tmp_path: Path) -> Iterator[RunStore]:
    with open_store(tmp_path) as store:
        yield store


def collected(
    store: RunStore, limit: int = 5, *, config: AnalysisConfig | None = None
) -> UUID:
    run = store.create_run("@sample", llm_request_limit=limit, analysis_config=config)
    attempt = store.start_step(run.seed_step_id)
    store.bind_channel(attempt, 1)
    store.complete_collection(attempt, ChannelSnapshot(1, datetime.now(UTC), "Sample"))
    return run.id


def finding(channel: int, stance: str, category: str = "polls") -> Record:
    return {
        "kind": "finding",
        "channel_id": channel,
        "post_id": 1,
        "category_id": category,
        "quote": "Station 7",
        "stance": stance,
    }


def forward(post: int, target: int = 2) -> Record:
    return {
        "kind": "forward",
        "channel_id": 1,
        "post_id": post,
        "target_channel_id": target,
    }


def term(channel: int, post: int, text: str = "Gate") -> Record:
    return {
        "kind": "term",
        "channel_id": channel,
        "post_id": post,
        "term": text,
        "method": "whole_term",
        "translation": "Gate",
    }


def dataset(*refs: Record, mode: str = "endorsement") -> Record:
    return {
        "taxonomy": {"analysis_mode": mode},
        "channels": [
            {"channel_id": i, "title": f"Channel {i}", "profile": None}
            for i in (1, 2, 3)
        ],
        "evidence": {f"E{i}": ref for i, ref in enumerate(refs, 1)},
    }


def answer(kind: str, *ids: str) -> Record:
    return {
        "observations": [
            {
                "kind": kind,
                "evidence_ids": ids,
                "interpretation": "Supported interpretation.",
            }
        ]
    }


@pytest.mark.parametrize(
    "kind, refs",
    [
        ("shared_topic", [finding(1, "unclear"), finding(2, "reporting")]),
        ("shared_endorsement", [finding(1, "endorsement"), finding(2, "endorsement")]),
        ("contrasting_stances", [finding(1, "rejection"), finding(2, "endorsement")]),
        ("repeated_forwarding", [forward(1), forward(2)]),
        ("shared_expression", [term(1, 1), term(1, 2), term(2, 1, "gate"), term(2, 2)]),
    ],
)
def test_valid_observations_bind_sources_and_survive_reopening(
    tmp_path: Path, kind: str, refs: list[Record]
) -> None:
    data = dataset(*refs)
    script = Script(answer(kind, *data["evidence"]))
    with open_store(tmp_path) as store:
        run_id = collected(store)
        result = asyncio.run(synthesize(store, run_id, Settings(), script.open, data))
        assert result.status == "completed" and result.observations[0].kind == kind
        store.finish_run(run_id)
    with open_store(tmp_path) as store:
        data["run"] = {"status": "completed", "llm_requests_used": 1}
        assert load_summary(store, run_id, data) == result
        assert (
            asyncio.run(synthesize(store, run_id, Settings(), script.open, data))
            == result
        )
        with store._transaction() as session:
            saved = session.get(SynthesisRow, run_id)
            assert saved and saved.bindings == data["evidence"]
        data["evidence"]["E1"]["post_id"] = 20
        assert load_summary(store, run_id, data) is None
        assert store.get_run(run_id).llm_requests_used == 1


@pytest.mark.parametrize(
    "refs",
    [
        [forward(1), forward(1)],
        [forward(1, 4), forward(2, 4)],
        [forward(1, 1), forward(2, 1)],
        [finding(1, "endorsement"), finding(1, "rejection")],
        [finding(1, "endorsement"), finding(2, "endorsement", "ballots")],
        [term(1, 1), term(1, 2), term(2, 1), term(2, 1)],
        [term(1, 1), term(1, 2), term(2, 1, "Tor"), term(2, 2, "Tor")],
    ],
)
def test_no_eligible_evidence_costs_nothing(
    store: RunStore, refs: list[Record]
) -> None:
    run_id = collected(store)
    summary = asyncio.run(
        synthesize(store, run_id, Settings(), Script().open, dataset(*refs))
    )
    assert summary.status == "skipped"
    assert summary.error_code == "NO_ELIGIBLE_EVIDENCE"
    assert store.finish_run(run_id).status == RunStatus.COMPLETED
    assert store.get_run(run_id).llm_requests_used == 0


@pytest.mark.parametrize(
    "bad, mode",
    [
        (answer("shared_topic", "E1", "E7"), "endorsement"),
        (answer("shared_topic", "E1", "E2", "E2"), "endorsement"),
        (answer("shared_endorsement", "E1", "E2"), "endorsement"),
        (answer("contrasting_stances", "E1", "E2"), "topic"),
        (answer("shared_topic", "E1", "E3"), "endorsement"),
        (answer("repeated_forwarding", "E3", "E6"), "endorsement"),
        (answer("repeated_forwarding", "E3", "E4"), "endorsement"),
        (answer("shared_expression", "E8", "E9", "E10"), "endorsement"),
    ],
)
def test_invalid_observation_requires_correction(
    store: RunStore, bad: Record, mode: str
) -> None:
    run_id = collected(store)
    data = dataset(
        finding(1, "endorsement"),
        finding(2, "rejection"),
        forward(1),
        forward(1),
        forward(2),
        forward(3, 3),
        forward(1, 5),
        term(1, 1),
        term(1, 2),
        term(2, 1),
        term(2, 2),
        forward(4, 3),
        mode=mode,
    )
    script = Script(bad, {"observations": []})
    result = asyncio.run(synthesize(store, run_id, Settings(), script.open, data))
    assert result.status == "completed" and result.observations == ()
    assert isinstance(script.requests[0].input, str)
    assert "E7" not in json.loads(script.requests[0].input)["evidence"]
    assert isinstance(script.requests[1].input, str)
    assert script.requests[1].input.startswith("INVALID_EVIDENCE")
    assert store.finish_run(run_id).llm_requests_used == 2


def test_failed_synthesis_is_resumable(store: RunStore) -> None:
    run_id = collected(store)
    data = dataset(forward(1), forward(2))
    bad = answer("shared_topic", "E1", "E2")
    script = Script(bad, bad, {"observations": []})
    result = asyncio.run(synthesize(store, run_id, Settings(), script.open, data))
    assert result.status == "failed" and result.error_code == "INVALID_EVIDENCE"
    assert store.finish_run(run_id).status == RunStatus.PARTIAL
    store.resume_run(run_id)
    assert load_summary(store, run_id, data) == result
    asyncio.run(synthesize(store, run_id, Settings(), script.open, data))
    assert store.finish_run(run_id).status == RunStatus.COMPLETED
    assert store.get_run(run_id).llm_requests_used == 3


def test_interrupted_synthesis_preserves_budget_on_resume(tmp_path: Path) -> None:
    data = dataset(forward(1), forward(2))
    with open_store(tmp_path) as store:
        run_id = collected(store, 1)
        with pytest.raises(InterruptedError):
            asyncio.run(
                synthesize(
                    store, run_id, Settings(), Script(InterruptedError()).open, data
                )
            )
    with open_store(tmp_path) as store:
        assert store.get_run(run_id).status == RunStatus.INTERRUPTED
        saved = load_summary(store, run_id, data)
        assert saved and saved.error_code == "INTERRUPTED"
        store.resume_run(run_id)
        result = asyncio.run(synthesize(store, run_id, Settings(), Script().open, data))
        assert result.error_code == "BUDGET_EXHAUSTED"
        assert store.finish_run(run_id).status == RunStatus.PARTIAL


def test_translation_reuses_only_exact_input_and_language(tmp_path: Path) -> None:
    fields = {"title": "Station", "note": "North"}
    reply = {
        "fields": [{"id": "note", "text": "צפון"}, {"id": "title", "text": "תחנה"}]
    }
    script = Script(reply)
    with open_store(tmp_path) as store:
        run_id = collected(store, 1)
        with pytest.raises(StateError):
            store.reserve_translation_request(run_id)
        store.finish_run(run_id)
        result = asyncio.run(
            translate(store, run_id, Settings(), script.open, "he", fields)
        )
        assert result == {"title": "תחנה", "note": "צפון"}
    with open_store(tmp_path) as store:
        assert (
            asyncio.run(translate(store, run_id, Settings(), script.open, "he", fields))
            == result
        )
        for language, changed in (("ru", fields), ("he", {"title": "Changed"})):
            with pytest.raises(BudgetExhaustedError):
                asyncio.run(
                    translate(store, run_id, Settings(), script.open, language, changed)
                )
        run = store.get_run(run_id)
        assert run.status == RunStatus.COMPLETED
        assert run.llm_requests_used == 1


def test_missing_or_duplicate_translations_cannot_replace_the_original(
    store: RunStore,
) -> None:
    run_id = collected(store)
    store.finish_run(run_id)
    item = {"id": "note", "text": "צפון"}
    script = Script({"fields": [item]}, {"fields": [item, item]})
    fields = {"title": "Station", "note": "North"}
    with pytest.raises(ModelError, match="INVALID_EVIDENCE"):
        asyncio.run(translate(store, run_id, Settings(), script.open, "he", fields))
    assert fields == {"title": "Station", "note": "North"}
    assert store.get_run(run_id).status == RunStatus.COMPLETED
    assert store.get_run(run_id).llm_requests_used == 2


def test_new_translation_cannot_send_report_to_another_endpoint(
    store: RunStore,
) -> None:
    config = AnalysisConfig.capture(Settings(), load_taxonomy())
    run = store.create_run("@sample", analysis_config=config)
    changed = Settings.model_validate({"llm_base_url": "https://other.invalid"})
    with pytest.raises(ModelError, match="MODEL_CONFIG_CHANGED"):
        asyncio.run(
            translate(store, run.id, changed, Script().open, "he", {"title": "Report"})
        )
    assert store.get_run(run.id).llm_requests_used == 0


def test_missing_credentials_do_not_consume_requests(store: RunStore) -> None:
    run_id = collected(store)
    data = dataset(forward(1), forward(2))
    result = asyncio.run(synthesize(store, run_id, Settings(), open_client, data))
    assert result.error_code == "MODEL_CREDENTIALS"
    assert store.finish_run(run_id).status == RunStatus.PARTIAL
    with pytest.raises(ModelError, match="MODEL_CREDENTIALS"):
        asyncio.run(
            translate(store, run_id, Settings(), open_client, "fr", {"name": "Road"})
        )
    assert store.get_run(run_id).llm_requests_used == 0


def test_new_evidence_invalidates_cached_translation_even_when_text_is_unchanged(
    store: RunStore,
) -> None:
    run_id = collected(store)
    data = dataset(forward(1), forward(2))
    script = Script(
        {"fields": [{"id": "title", "text": "Rapport"}]},
        {"observations": []},
        {"fields": [{"id": "title", "text": "Rapport"}]},
    )
    failed = asyncio.run(
        synthesize(store, run_id, Settings(), script.open, data, "MODEL_QUOTA")
    )
    assert failed.error_code == "MODEL_QUOTA" and not script.requests
    store.finish_run(run_id)
    fields = {"title": "Report"}
    asyncio.run(translate(store, run_id, Settings(), script.open, "fr", fields))
    store.resume_run(run_id)
    data["evidence"]["E3"] = forward(3)
    asyncio.run(synthesize(store, run_id, Settings(), script.open, data))
    assert store.finish_run(run_id).status == RunStatus.COMPLETED
    asyncio.run(translate(store, run_id, Settings(), script.open, "fr", fields))
    assert store.get_run(run_id).llm_requests_used == 3


def completed_analysis(store: RunStore, *, exhausted: bool = False) -> UUID:
    config = AnalysisConfig.capture(Settings(), load_taxonomy())
    run_id = collected(store, 1, config=config)
    store.analysis.save_selection(
        run_id, Selection(discovered=0, inspected_ids=(), choices=())
    )
    store.analysis.plan_batches(run_id, 1)
    store.analysis.save_profile(run_id, 1, textless_profile(config.taxonomy, ()))
    if exhausted:
        store.reserve_llm_request(run_id)
    assert store.finish_run(run_id).status == RunStatus.COMPLETED
    return run_id


def test_completed_run_without_eligible_evidence_backfills_locally(
    store: RunStore,
) -> None:
    run_id = completed_analysis(store, exhausted=True)
    data = build_dataset(store, run_id)
    before = store.get_run(run_id)
    assert load_summary(store, run_id, data) is None
    changed = Settings(llm_model="different")
    result = asyncio.run(ensure_summary(store, run_id, changed, open_client, data))
    assert result.status == "skipped"
    assert load_summary(store, run_id, data) == result
    assert store.get_run(run_id) == before


def test_backfill_checks_saved_configuration_then_reuses_only_synthesis(
    store: RunStore,
) -> None:
    run_id = completed_analysis(store)
    before = store.list_steps(run_id)
    data = dataset(forward(1), forward(2))
    changed = Settings.model_validate({"llm_base_url": "https://other.invalid"})
    script = Script(answer("repeated_forwarding", "E1", "E2"))
    with pytest.raises(ConfigurationError, match="endpoint"):
        asyncio.run(ensure_summary(store, run_id, changed, script.open, data))
    assert store.get_run(run_id).status == RunStatus.COMPLETED
    assert not script.requests
    result = asyncio.run(ensure_summary(store, run_id, Settings(), script.open, data))
    assert result.status == "completed"
    cached = asyncio.run(ensure_summary(store, run_id, changed, open_client, data))
    assert cached == result
    assert store.list_steps(run_id) == before
    assert store.get_run(run_id).llm_requests_used == len(script.requests) == 1
    updated = asyncio.run(
        ensure_summary(store, run_id, Settings(), script.open, dataset())
    )
    assert updated.status == "skipped"
    assert load_summary(store, run_id, data) is None
    assert store.get_run(run_id).llm_requests_used == len(script.requests) == 1
    assert store.get_run(run_id).status == RunStatus.COMPLETED


def test_backfill_cannot_reset_an_exhausted_run(store: RunStore) -> None:
    run_id = completed_analysis(store, exhausted=True)
    data = dataset(forward(1), forward(2))
    result = asyncio.run(ensure_summary(store, run_id, Settings(), Script().open, data))
    assert result.error_code == "BUDGET_EXHAUSTED"
    assert store.get_run(run_id).status == RunStatus.PARTIAL
    assert store.get_run(run_id).llm_requests_used == 1


def test_cancelled_backfill_closes_the_run_and_preserves_charge(
    store: RunStore,
) -> None:
    run_id = completed_analysis(store)
    script = Script(asyncio.CancelledError())
    data = dataset(forward(1), forward(2))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(ensure_summary(store, run_id, Settings(), script.open, data))
    run = store.get_run(run_id)
    assert run.status == RunStatus.INTERRUPTED
    assert run.llm_requests_used == 1


def test_synthesis_separates_overlap_and_identical_text_from_citations(
    store: RunStore,
) -> None:
    data = dataset(
        forward(1), forward(2), finding(1, "unclear"), finding(2, "endorsement")
    )
    pair = {
        "channel_id": 1,
        "target_channel_id": 2,
        "posts": 2,
        "total": 3,
        "links": 1,
        "mentions": 0,
    }
    match = {
        "channel_id": 1,
        "target_channel_id": 2,
        "post_id": 1,
        "target_post_id": 1,
        "delay_seconds": 17,
        "shared_categories": ["polls"],
    }
    data["forwarding"] = [{**pair, "evidence_ids": ["E1", "E2"]}]
    data["redistributions"] = [
        {**match, "evidence_ids": ["E1", "E3", "E4"]},
        {**match, "post_id": 2, "shared_categories": [], "evidence_ids": ["E2"]},
    ]
    script = Script(answer("shared_topic", "E3", "E4"))
    run_id = collected(store)
    summary = asyncio.run(synthesize(store, run_id, Settings(), script.open, data))
    assert summary.status == "completed"
    prompt = script.requests[0].input
    assert isinstance(prompt, str)
    payload = json.loads(prompt)
    assert payload["forwarding"] == [pair]
    assert payload["redistributions"] == [
        {k: v for k, v in match.items() if k != "delay_seconds"}
    ]
    assert load_summary(store, run_id, data) == summary
    data["redistributions"][0]["delay_seconds"] += 1
    assert load_summary(store, run_id, data) is None


def test_pre_comparison_summary_can_be_exported_without_another_request(
    store: RunStore,
) -> None:
    from netira.reporting.store import digest

    data = dataset(forward(1), forward(2))
    run_id = collected(store)
    script = Script(answer("repeated_forwarding", "E1", "E2"))
    result = asyncio.run(synthesize(store, run_id, Settings(), script.open, data))
    store.finish_run(run_id)
    with store._transaction() as session:
        row = session.get(SynthesisRow, run_id)
        assert row
        row.input_hash = digest(
            [
                data["taxonomy"],
                data["evidence"],
                [(c["channel_id"], c["title"], c["profile"]) for c in data["channels"]],
            ]
        )
    assert load_summary(store, run_id, data) == result
    data["evidence"]["E1"]["post_id"] = 99
    assert load_summary(store, run_id, data) is None


def test_mixed_forward_and_category_citations_get_specific_feedback(
    store: RunStore,
) -> None:
    data = dataset(
        finding(1, "unclear"),
        finding(2, "endorsement"),
        finding(1, "unclear", "access"),
        finding(2, "endorsement", "access"),
        forward(1),
        forward(2),
    )
    run_id = collected(store)
    good = answer("repeated_forwarding", "E5", "E6")["observations"][0]
    mixed = answer("shared_topic", "E1", "E2", "E3", "E4", "E5")["observations"][0]
    corrected = answer("shared_topic", "E1", "E2")["observations"][0]
    script = Script(
        {"observations": [good, mixed]}, {"observations": [good, corrected]}
    )
    result = asyncio.run(synthesize(store, run_id, Settings(), script.open, data))
    feedback = script.requests[1].input
    assert isinstance(feedback, str)
    assert "Observation 2 (shared_topic)" in feedback
    assert "one category_id" in feedback
    assert "Observation 1" not in feedback
    assert [o.evidence_ids for o in result.observations] == [("E5", "E6"), ("E1", "E2")]


def test_translation_retries_only_the_unfinished_part(store: RunStore) -> None:
    run_id = collected(store, 3)
    store.finish_run(run_id)
    fields = {"first": "a" * 4000, "second": "b" * 4000}
    script = Script(
        {"fields": [{"id": "first", "text": "Première"}]},
        ModelError("MODEL_QUOTA"),
        {"fields": [{"id": "second", "text": "Deuxième"}]},
    )
    with pytest.raises(ModelError, match="MODEL_QUOTA"):
        asyncio.run(translate(store, run_id, Settings(), script.open, "fr", fields))
    for _ in range(2):
        result = asyncio.run(
            translate(store, run_id, Settings(), script.open, "fr", fields)
        )
        assert result == {"first": "Première", "second": "Deuxième"}
    assert len(script.requests) == 3
    assert script.requests[1].input == script.requests[2].input
    assert store.get_run(run_id).llm_requests_used == 3


def test_translation_checks_remaining_budget_before_sending_parts(
    store: RunStore,
) -> None:
    run_id = collected(store, 1)
    store.finish_run(run_id)
    fields = {"title": "a" * 4000, "note": "b" * 4000}
    script = Script()
    with pytest.raises(BudgetExhaustedError):
        asyncio.run(translate(store, run_id, Settings(), script.open, "es", fields))
    assert not script.requests
    assert store.get_run(run_id).llm_requests_used == 0


def test_long_translation_field_keeps_its_context_and_own_batch(
    store: RunStore,
) -> None:
    run_id = collected(store, 3)
    store.finish_run(run_id)
    fields = {"title": "Station", "quote": "駅" * 4096, "note": "North"}
    script = Script(*({"fields": [{"id": k, "text": v}]} for k, v in fields.items()))
    translated = asyncio.run(
        translate(store, run_id, Settings(), script.open, "ja", fields)
    )
    assert translated == fields
    assert len(script.requests) == 3
    payload = script.requests[1].input
    assert isinstance(payload, str)
    assert json.loads(payload)["fields"] == {"quote": fields["quote"]}


@pytest.mark.parametrize(
    "claim",
    [
        "Channel 2 forwarded the post from Channel 1 after 900 seconds.",
        "Channel 1 forwards the text from Channel 2.",
        "The News post is a direct forward from River.",
        "Both channels repost the same warning.",
        "News republished the River post.",
        "Both channels forward the same statement.",
        "Both channels share a claim with a delay of 900 seconds.",
        "The same post appeared 900 seconds later.",
        "The same text appeared after 900 seconds.",
        "The same text appeared with a 900-second delay.",
    ],
)
def test_synthesis_rejects_forwarding_claims_in_thematic_prose(
    store: RunStore, claim: str
) -> None:
    data = dataset(
        finding(1, "unclear"),
        finding(2, "endorsement"),
        dict(finding(1, "endorsement"), post_id=2),
    )
    invalid = answer("shared_topic", "E1", "E2", "E3")
    invalid["observations"][0]["interpretation"] = claim
    corrected = answer("shared_topic", "E1", "E2")
    script = Script(invalid, corrected)
    run_id = collected(store)
    summary = asyncio.run(synthesize(store, run_id, Settings(), script.open, data))
    assert summary.status == "completed"
    assert len(script.requests) == 2
    assert "forwarding" in str(script.requests[1].input)
    assert summary.observations[0].interpretation == "Supported interpretation."


def test_shared_expression_replaces_the_claim_before_saving(store: RunStore) -> None:
    data = dataset(term(1, 1), term(1, 2), term(2, 1), term(2, 2))
    claim = answer("shared_expression", "E1", "E2", "E3", "E4")
    claim["observations"][0]["interpretation"] = (
        "Channel 3 forwarded a different expression."
    )
    script = Script(claim)
    run_id = collected(store)
    summary = asyncio.run(synthesize(store, run_id, Settings(), script.open, data))
    assert len(script.requests) == 1
    assert (
        summary.observations[0].interpretation
        == '"Gate" · Channels · Channel 1, Channel 2'
    )
    assert load_summary(store, run_id, data) == summary


def test_shared_topic_cannot_claim_shared_endorsement(store: RunStore) -> None:
    data = dataset(finding(1, "unclear"), finding(2, "endorsement"))
    invalid = answer("shared_topic", "E1", "E2")
    invalid["observations"][0]["interpretation"] = "Both channels endorse the claim."
    valid = answer("shared_topic", "E1", "E2")
    valid["observations"][0]["interpretation"] = "Both channels discuss the claim."
    script = Script(invalid, valid)
    summary = asyncio.run(
        synthesize(store, collected(store), Settings(), script.open, data)
    )
    assert summary.observations[0].interpretation == "Both channels discuss the claim."
