import asyncio
import json
import os
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

import pytest
from pydantic import SecretStr

from netira.ai.client import (
    LLMClient,
    ModelRequest,
    ModelResponse,
    ToolCall,
    ToolResult,
)
from netira.ai.errors import ModelError
from netira.analysis.config import AnalysisConfig
from netira.analysis.pipeline import AnalysisPipeline
from netira.analysis.prompts import load_prompt, prompt_hashes
from netira.analysis.selection import resolutions
from netira.config import Settings
from netira.domain import Attempt, ChannelSnapshot, MessageSnapshot, RunStatus
from netira.reporting.dataset import build_dataset
from netira.storage import RunStore, open_store
from netira.taxonomy import Taxonomy, load_taxonomy
from netira.telegram.collector import TelegramCollector
from netira.telegram.errors import CollectionError
from netira.telegram.reader import HistoryItem, HistoryPage

NOW = datetime(2026, 1, 15, tzinfo=UTC)


class Reader:
    def __init__(self, store: RunStore, *texts: str | None):
        self.store = store
        self.channels = {
            1: tuple(MessageSnapshot(i, NOW, text) for i, text in enumerate(texts, 1))
        }
        self.targets: list[str | int] = []
        self.run_id: UUID | None = None

    async def resolve_channel(self, attempt: Attempt, target: str | int) -> int:
        self.store.reserve_telegram_request(attempt)
        self.run_id = self.store.get_step(attempt.step_id).run_id
        self.targets.append(target)
        if target == "missing":
            raise CollectionError("NOT_FOUND")
        if isinstance(target, int):
            return target
        return 1 if target == "seed" else 2

    async def get_channel_details(
        self, attempt: Attempt, channel_id: int
    ) -> ChannelSnapshot:
        self.store.reserve_telegram_request(attempt)
        return ChannelSnapshot(channel_id, NOW, "Private metadata")

    async def get_history(
        self, attempt: Attempt, channel_id: int, offset_id: int
    ) -> HistoryPage:
        self.store.reserve_telegram_request(attempt)
        return HistoryPage(
            tuple(
                HistoryItem(m.message_id, m)
                for m in reversed(self.channels[channel_id])
            ),
            complete=True,
        )


type Turn = ToolCall | str | BaseException


class Script:
    model = "test"

    def __init__(self, *turns: Turn):
        self.turns = iter(turns)
        self.requests: list[ModelRequest] = []
        self.sessions = 0

    @asynccontextmanager
    async def open(self, settings: Settings) -> AsyncIterator[LLMClient]:
        self.sessions += 1
        yield self

    async def generate(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        turn = next(self.turns)
        if isinstance(turn, BaseException):
            raise turn
        return ModelResponse(turn)

    def pipeline(
        self,
        reader: Reader,
        settings: Settings | None = None,
        taxonomy: Taxonomy | None = None,
    ) -> AnalysisPipeline:
        return AnalysisPipeline(
            reader.store,
            TelegramCollector(reader.store, reader),
            settings or Settings(),
            client_factory=self.open,
            taxonomy=taxonomy,
        )


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[RunStore]:
    monkeypatch.chdir(tmp_path)
    for key in list(os.environ):
        if key.upper().startswith("NETIRA_"):
            monkeypatch.delenv(key)
    with open_store(tmp_path) as store:
        yield store


def test_empty_sample_needs_no_client(store: RunStore) -> None:
    reader = Reader(store, None, " ")
    script = Script()
    run = asyncio.run(script.pipeline(reader).run("@seed"))
    assert run.status == RunStatus.COMPLETED
    assert run.llm_requests_used == script.sessions == 0
    selection = store.analysis.load_selection(run.id)
    assert selection and not selection.choices and selection.discovered == 0
    profile = store.analysis.load_profile(run.id, 1)
    assert profile and profile.classification_status == "insufficient_evidence"


def test_seed_failure_stops_before_selection(store: RunStore) -> None:
    script = Script()
    run = asyncio.run(script.pipeline(Reader(store)).run("@missing"))
    assert run.status == RunStatus.FAILED
    assert script.sessions == 0
    assert store.analysis.load_selection(run.id) is None


def test_legacy_run_cannot_acquire_a_new_analysis_config(store: RunStore) -> None:
    run = store.create_run("@seed")
    interrupted = store.finish_run(run.id, RunStatus.INTERRUPTED)
    with pytest.raises(ValueError, match="Collection-only"):
        asyncio.run(Script().pipeline(Reader(store)).resume(run.id))
    assert store.get_run(run.id) == interrupted


def test_configuration_is_checked_before_resume(
    store: RunStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    api_key = "test-key-not-for-storage"
    settings = Settings(openai_api_key=SecretStr(api_key), classification_batch_size=2)
    config = AnalysisConfig.capture(settings, load_taxonomy())
    run = store.create_run("@seed", analysis_config=config)
    interrupted = store.finish_run(run.id, RunStatus.INTERRUPTED)
    assert api_key not in config.model_dump_json()
    assert len(set(prompt_hashes().values())) == 3
    for task in config.prompt_hashes:
        assert load_prompt(task).strip()
    script = Script()
    reader = Reader(store)
    for field, other in (
        ("batch_size", Settings(classification_batch_size=3)),
        ("model", Settings(llm_model="changed")),
        ("api", Settings(llm_api="chat_completions")),
        (
            "endpoint",
            Settings.model_validate({"llm_base_url": "https://other.invalid"}),
        ),
    ):
        with pytest.raises(ValueError, match=field):
            asyncio.run(script.pipeline(reader, other).resume(run.id))
    changed = config.taxonomy.model_copy(update={"version": "other"})
    with pytest.raises(ValueError, match="taxonomy"):
        asyncio.run(script.pipeline(reader, taxonomy=changed).resume(run.id))
    with monkeypatch.context() as patch:
        patch.setattr("netira.ai.agent._DATA_BOUNDARY", "Changed shared instructions")
        with pytest.raises(ValueError, match="prompt_hashes"):
            asyncio.run(script.pipeline(reader).resume(run.id))
    assert store.get_run(run.id) == interrupted
    assert not reader.targets and not script.sessions
    rotated = Settings(openai_api_key=SecretStr("rotated"), llm_timeout_seconds=20)
    assert (
        asyncio.run(script.pipeline(reader, rotated).resume(run.id)).status
        == RunStatus.COMPLETED
    )


GET_POSTS = ToolCall("a", "get_posts", "{}")
NEUTRAL = json.dumps(
    {
        "classification_status": "unrelated",
        "primary_category": None,
        "topic_post_ids": [1],
        "supporting_post_ids": [],
        "summary": {
            "first": "These posts report local news.",
            "second": "The sample has no clear connection to the topic.",
        },
        "terms": [],
        "shortfall_reason": "The sample has no recurring terms.",
    }
)


NO_TOPIC = json.dumps({**json.loads(NEUTRAL), "topic_post_ids": []})


def neutral_batch(*ids: int) -> str:
    return json.dumps({"posts": [{"post_id": i, "findings": []} for i in ids]})


def test_selection_failure_and_empty_selection_are_distinct(store: RunStore) -> None:
    reader = Reader(store, "@alias")
    script = Script(
        "invalid", "invalid", GET_POSTS, neutral_batch(1), NO_TOPIC, '{"choices":[]}'
    )
    pipeline = script.pipeline(reader)
    run = asyncio.run(pipeline.run("@seed", post_limit=1))
    assert run.status == RunStatus.PARTIAL
    assert store.analysis.load_selection(run.id) is None
    assert reader.targets == ["seed"]
    assert run.llm_requests_used == 5
    assert store.analysis.load_profile(run.id, 1)
    resumed = asyncio.run(pipeline.resume(run.id))
    assert resumed.status == RunStatus.COMPLETED
    assert resumed.llm_requests_used == 6
    selection = store.analysis.load_selection(run.id)
    assert selection and not selection.choices and selection.discovered == 1
    assert asyncio.run(pipeline.resume(run.id)) == resumed


@pytest.mark.parametrize("code", ["MODEL_QUOTA", "MODEL_CREDENTIALS"])
def test_provider_wide_error_stops_remaining_calls(store: RunStore, code: str) -> None:
    script = Script(ModelError(code))
    run = asyncio.run(script.pipeline(Reader(store, "@alias")).run("@seed"))
    assert run.status == RunStatus.PARTIAL
    assert run.llm_requests_used == 1
    assert store.analysis.load_selection(run.id) is None
    assert store.analysis.load_profile(run.id, 1) is None


def test_exhausted_budget_survives_resume(
    store: RunStore, caplog: pytest.LogCaptureFixture
) -> None:
    script = Script(ToolCall("a", "get_posts", "{}"))
    reader = Reader(store, "Public statement")
    run = asyncio.run(
        script.pipeline(reader, Settings(llm_request_limit=1)).run("@seed")
    )
    assert "at least 3 model requests" in caplog.text
    assert run.status == RunStatus.PARTIAL
    assert run.llm_requests_used == 1
    resumed = asyncio.run(script.pipeline(reader).resume(run.id))
    assert resumed == run
    assert reader.targets == ["seed"]
    assert script.sessions == 1
    assert store.analysis.load_profile(run.id, 1) is None


def test_interruption_after_nine_batches_reuses_saved_work(store: RunStore) -> None:
    reader = Reader(store, *(f"News item {i}" for i in range(10)))
    turns: list[Turn] = []
    for post_id in range(10, 1, -1):
        turns.extend([GET_POSTS, neutral_batch(post_id)])
    first = Script(*turns, asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(
            first.pipeline(reader, Settings(classification_batch_size=1)).run("@seed")
        )
    run_id = reader.run_id
    assert run_id
    run = store.get_run(run_id)
    assert run.status == RunStatus.INTERRUPTED
    assert run.llm_requests_used == 19
    second = Script(GET_POSTS, neutral_batch(1), ModelError("MODEL_REFUSAL"))
    partial = asyncio.run(second.pipeline(reader).resume(run_id))
    assert partial.status == RunStatus.PARTIAL
    assert partial.llm_requests_used == 22
    final = Script(NEUTRAL)
    complete = asyncio.run(final.pipeline(reader).resume(run_id))
    assert complete.status == RunStatus.COMPLETED
    assert complete.llm_requests_used == 23
    assert reader.targets == ["seed"]
    assert first.sessions == 10 and second.sessions == 2 and final.sessions == 1
    assert store.analysis.load_profile(run_id, 1)


def test_partial_batch_reports_and_retries_only_the_unresolved_post(
    store: RunStore,
) -> None:
    reader = Reader(store, *(f"Local news {i}" for i in range(50)))
    ids = list(range(50, 0, -1))
    partial = neutral_batch(*(pid for pid in ids if pid not in (19, 27)))
    correction = json.dumps(
        {
            "posts": [
                {
                    "post_id": 27,
                    "findings": [
                        {
                            "category_id": "classic_tropes",
                            "stance": "reporting",
                            "rationale": "Reports a claim.",
                            "evidence": [
                                {
                                    "source_id": "27:message_text",
                                    "quote": "Local news 26",
                                    "language": "en",
                                    "translation": None,
                                }
                            ],
                        }
                    ],
                }
            ]
        }
    )
    first = Script(GET_POSTS, partial, correction)
    run = asyncio.run(first.pipeline(reader).run("@seed"))
    assert run.status == RunStatus.PARTIAL
    assert store.analysis.load_profile(run.id, 1) is None
    data = build_dataset(store, run.id)
    posts = data["channels"][0]["posts"]
    assert sum(p["classification_status"] == "analyzed" for p in posts) == 49
    assert [p["post_id"] for p in posts if p["classification_status"] == "failed"] == [
        19
    ]
    errors = [i for i in data["issues"] if i["stage"] == "classification"]
    assert [(e["post_id"], e["code"]) for e in errors] == [(19, "INVALID_EVIDENCE")]
    assert data["evidence"]["E1"]["quote"] == "Local news 26"

    failed = Script(GET_POSTS, ModelError("MODEL_REFUSAL"))
    retry = asyncio.run(failed.pipeline(reader).resume(run.id))
    assert retry.status == RunStatus.PARTIAL
    assert store.analysis.load_profile(run.id, 1) is None
    assert store.analysis.load_batches(run.id, 1)[0].pending_ids == (19,)

    reported = json.dumps({**json.loads(NEUTRAL), "supporting_post_ids": [27]})
    final = Script(GET_POSTS, neutral_batch(19), reported)
    completed = asyncio.run(final.pipeline(reader).resume(run.id))
    assert completed.status == RunStatus.COMPLETED
    assert completed.telegram_requests_used == run.telegram_requests_used
    assert completed.llm_requests_used == 8
    for script in (failed, final):
        response = script.requests[1].input
        assert isinstance(response, ToolResult)
        assert [p["post_id"] for p in json.loads(response.output)["posts"]] == [19]
    profile = store.analysis.load_profile(run.id, 1)
    assert profile and profile.posts_analyzed == 50
    assert profile.topic_post_ids == (1,)
    assert profile.supporting_post_ids == (27,)
    assert profile.narratives["classic_tropes"].count == 1
    (batch,) = store.analysis.load_batches(run.id, 1)
    assert batch.result and [p.post_id for p in batch.result.posts] == ids
    assert not build_dataset(store, run.id)["issues"]


def test_valid_posts_survive_interruption_during_correction(store: RunStore) -> None:
    reader = Reader(store, "First", "Second", "Third")
    first = Script(GET_POSTS, neutral_batch(2), asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(first.pipeline(reader).run("@seed"))
    run_id = reader.run_id
    assert run_id is not None
    (batch,) = store.analysis.load_batches(run_id, 1)
    assert batch.pending_ids == (3, 1)
    assert batch.error_code is None
    resumed = Script(GET_POSTS, neutral_batch(1), neutral_batch(3), NEUTRAL)
    run = asyncio.run(resumed.pipeline(reader).resume(run_id))
    assert run.status == RunStatus.COMPLETED
    (batch,) = store.analysis.load_batches(run_id, 1)
    assert batch.result and [p.post_id for p in batch.result.posts] == [3, 2, 1]


def test_budget_shortage_on_selected_channel_keeps_seed_profile(
    store: RunStore,
) -> None:
    script = Script(
        ToolCall(
            "inspect",
            "get_candidate_evidence",
            '{"candidate_ids":["c1"],"cursor":null}',
        ),
        '{"choices":[{"candidate_id":"c1","rationale":"A direct link.","evidence_ids":["c1:r1"]}]}',
        GET_POSTS,
        neutral_batch(1),
        NO_TOPIC,
    )
    reader = Reader(store, "@alias")
    run = asyncio.run(
        script.pipeline(reader, Settings(telegram_request_limit=3)).run("@seed")
    )
    assert run.status == RunStatus.PARTIAL
    assert run.telegram_requests_used == 3
    assert run.llm_requests_used == 5
    assert store.analysis.load_profile(run.id, 1)
    steps = store.list_steps(run.id)
    assert steps[1].error_code == "BUDGET_EXHAUSTED"
    assert asyncio.run(script.pipeline(reader).resume(run.id)) == run
    assert store.list_steps(run.id) == steps


def test_one_hop_with_two_aliases_and_cited_findings(store: RunStore) -> None:
    taxonomy = Taxonomy.model_validate(
        {
            "name": "Election reports",
            "version": "1",
            "categories": [
                {
                    "id": "polls",
                    "name": "Polls",
                    "description": "Polling station closures.",
                }
            ],
        }
    )
    reader = Reader(store, "Follow @alias")
    reader.channels[1] = (
        MessageSnapshot(
            1, NOW, "Follow @alias", is_forwarded=True, forward_channel_id=2
        ),
    )
    reader.channels[2] = (
        MessageSnapshot(1, NOW, "Local polling station closed. @third"),
        MessageSnapshot(2, NOW, "Another polling station closed."),
    )
    selection = json.dumps(
        {
            "choices": [
                {
                    "candidate_id": c,
                    "rationale": "The seed cites this source.",
                    "evidence_ids": [f"{c}:r1"],
                }
                for c in ("c1", "c2")
            ]
        }
    )
    classification = json.dumps(
        {
            "posts": [
                {
                    "post_id": post_id,
                    "findings": [
                        {
                            "category_id": "polls",
                            "stance": None,
                            "rationale": "Reports a closure.",
                            "evidence": [
                                {
                                    "source_id": f"{post_id}:message_text",
                                    "quote": "polling station closed",
                                    "language": "en",
                                    "translation": None,
                                }
                            ],
                        }
                    ],
                }
                for post_id in (2, 1)
            ]
        }
    )
    profile = json.dumps(
        {
            "classification_status": "classified",
            "primary_category": "polls",
            "topic_post_ids": [1, 2],
            "supporting_post_ids": [1, 2],
            "summary": {
                "first": "Both posts report closures.",
                "second": "They mention polling stations.",
            },
            "terms": [
                {"term": "polling station", "language": "en", "translation": None}
            ],
            "shortfall_reason": "Only one relevant expression recurs.",
        }
    )
    script = Script(
        ToolCall(
            "inspect",
            "get_candidate_evidence",
            '{"candidate_ids":["c1","c2"],"cursor":null}',
        ),
        selection,
        GET_POSTS,
        neutral_batch(1),
        NEUTRAL,
        GET_POSTS,
        classification,
        ToolCall("verify", "check_terms", '{"terms":["polling station"]}'),
        profile,
    )
    run = asyncio.run(script.pipeline(reader, taxonomy=taxonomy).run("@seed"))
    assert run.status == RunStatus.COMPLETED
    assert reader.targets == ["seed", 2, "alias"]
    assert script.sessions == 5
    assert run.llm_requests_used == 9
    choices = store.analysis.load_selection(run.id)
    assert choices and len(choices.inspected_ids) == len(choices.choices) == 2
    links = resolutions(store.list_steps(run.id))
    assert [link.outcome for link in links] == ["included", "duplicate"]
    assert [link.identity for link in links] == ["verified", "unverified"]
    saved = store.analysis.load_profile(run.id, 2)
    assert saved and saved.primary_category == "polls"
    (batch,) = store.analysis.load_batches(run.id, 2)
    assert batch.result
    source = store.load_channel_snapshot(run.id, 2)
    for result, post in zip(batch.result.posts, source.posts, strict=True):
        assert result.post_id == post.first_message_id
        citation = result.findings[0].evidence[0]
        message = post.messages[0]
        assert citation.source_id == f"{message.message_id}:message_text"
        assert message.text and citation.quote in message.text
    link = choices.choices[0].evidence["c1:r1"]
    assert link.kind == "forward" and link.message_id == link.post_id == 1
    assert store.analysis.load_profile(run.id, 1)
    assert [r.tools[0].name for r in script.requests] == [
        "get_candidate_evidence",
        "get_candidate_evidence",
        "get_posts",
        "get_posts",
        "check_terms",
        "get_posts",
        "get_posts",
        "check_terms",
        "check_terms",
    ]
    for request in script.requests:
        assert "Private metadata" not in str(request.input)
        assert "antisemitism" not in (str(request.input) + request.instructions).lower()
    for index, call_id in [(1, "inspect"), (3, "a"), (6, "a"), (8, "verify")]:
        reply = script.requests[index].input
        assert isinstance(reply, ToolResult) and reply.call_id == call_id
    assert "@third" not in str(script.requests[3].input)
    assert "@third" in str(script.requests[6].input)


@pytest.mark.parametrize("task", ["selection", "classification", "profile"])
def test_context_overflow_is_terminal_for_that_input(
    store: RunStore, task: str
) -> None:
    error = ModelError("MODEL_CONTEXT_EXCEEDED")
    reader = Reader(store, "@alias" if task == "selection" else "News")
    turns: list[Turn] = [GET_POSTS, neutral_batch(1)]
    if task == "selection":
        turns = [error, *turns, NO_TOPIC]
    elif task == "classification":
        turns = [error]
    else:
        turns.append(error)
    script = Script(*turns)
    pipeline = script.pipeline(reader)
    run = asyncio.run(pipeline.run("@seed"))
    assert run.status == RunStatus.PARTIAL
    assert run.llm_requests_used == len(turns)
    assert asyncio.run(pipeline.resume(run.id)) == run
    assert len(script.requests) == len(turns)


def test_six_collections_resume_only_two_missing_profiles(store: RunStore) -> None:
    reader = Reader(store)
    reader.channels[1] = tuple(
        MessageSnapshot(
            i, NOW, f"News item {i}", is_forwarded=True, forward_channel_id=i + 1
        )
        for i in range(1, 6)
    )
    for channel_id in range(2, 7):
        reader.channels[channel_id] = (MessageSnapshot(1, NOW, "Weather news"),)
    candidates = [f"c{i}" for i in range(1, 6)]
    turns: list[Turn] = [
        ToolCall(
            "inspect",
            "get_candidate_evidence",
            json.dumps({"candidate_ids": candidates, "cursor": None}),
        ),
        json.dumps(
            {
                "choices": [
                    {
                        "candidate_id": c,
                        "rationale": "A direct forward.",
                        "evidence_ids": [f"{c}:r1"],
                    }
                    for c in candidates
                ]
            }
        ),
        GET_POSTS,
        neutral_batch(5, 4, 3, 2, 1),
        NEUTRAL,
    ]
    for i in range(5):
        turns.extend(
            [
                GET_POSTS,
                neutral_batch(1),
                NEUTRAL if i < 3 else ModelError("MODEL_REFUSAL"),
            ]
        )
    script = Script(*turns)
    run = asyncio.run(script.pipeline(reader).run("@seed"))
    assert run.status == RunStatus.PARTIAL
    assert (
        sum(store.analysis.load_profile(run.id, i) is not None for i in range(1, 7))
        == 4
    )
    retry = Script(NEUTRAL, NEUTRAL)
    resumed = asyncio.run(retry.pipeline(reader).resume(run.id))
    assert resumed.status == RunStatus.COMPLETED
    assert len(reader.targets) == 6
    assert resumed.telegram_requests_used == run.telegram_requests_used
    assert resumed.llm_requests_used == run.llm_requests_used + 2
    assert all(store.analysis.load_profile(run.id, i) for i in range(1, 7))


def test_resume_preserves_selection_failure_when_no_budget_remains(
    store: RunStore,
) -> None:
    reader = Reader(store, "@alias")
    script = Script(
        ToolCall(
            "inspect",
            "get_candidate_evidence",
            '{"candidate_ids":["c1"],"cursor":null}',
        ),
        ModelError("MODEL_REFUSAL"),
    )
    pipeline = script.pipeline(reader, Settings(llm_request_limit=2))
    run = asyncio.run(pipeline.run("@seed"))
    assert run.status == RunStatus.PARTIAL
    assert store.analysis.selection_error(run.id) == "MODEL_REFUSAL"
    assert asyncio.run(pipeline.resume(run.id)) == run
    assert store.analysis.selection_error(run.id) == "MODEL_REFUSAL"
    assert script.sessions == 1


def test_resume_exhausted_telegram_budget_does_not_restart_the_seed(
    store: RunStore,
) -> None:
    reader = Reader(store, "News")
    pipeline = Script().pipeline(reader, Settings(telegram_request_limit=1))
    run = asyncio.run(pipeline.run("@seed"))
    assert run.status == RunStatus.FAILED
    step = store.get_step(run.seed_step_id)
    assert step.error_code == "BUDGET_EXHAUSTED"
    assert asyncio.run(pipeline.resume(run.id)) == run
    assert store.get_step(run.seed_step_id) == step


def test_conflicting_identity_is_never_retried(store: RunStore) -> None:
    class Mismatch(Reader):
        async def resolve_channel(self, attempt: Attempt, target: str | int) -> int:
            resolved = await super().resolve_channel(attempt, target)
            return 3 if resolved == 2 else resolved

    reader = Mismatch(store)
    reader.channels[1] = (
        MessageSnapshot(1, NOW, is_forwarded=True, forward_channel_id=2),
    )
    script = Script(
        ToolCall(
            "inspect",
            "get_candidate_evidence",
            '{"candidate_ids":["c1"],"cursor":null}',
        ),
        '{"choices":[{"candidate_id":"c1","rationale":"Direct forward.","evidence_ids":["c1:r1"]}]}',
    )
    pipeline = script.pipeline(reader)
    run = asyncio.run(pipeline.run("@seed"))
    assert run.status == RunStatus.PARTIAL
    assert asyncio.run(pipeline.resume(run.id)) == run
    assert reader.targets == ["seed", 2]
    (link,) = resolutions(store.list_steps(run.id))
    assert link.identity == "suspicious" and link.outcome == "conflict"


def test_textless_target_gets_a_profile_even_if_selection_spent_last_request(
    store: RunStore,
) -> None:
    script = Script(
        ToolCall(
            "inspect",
            "get_candidate_evidence",
            '{"candidate_ids":["c1"],"cursor":null}',
        ),
        '{"choices":[{"candidate_id":"c1","rationale":"A mention.","evidence_ids":["c1:r1"]}]}',
    )
    reader = Reader(store, "@alias")
    reader.channels[2] = ()
    pipeline = script.pipeline(reader, Settings(llm_request_limit=2))
    run = asyncio.run(pipeline.run("@seed"))
    assert run.status == RunStatus.PARTIAL
    assert store.analysis.load_profile(run.id, 1) is None
    target = store.analysis.load_profile(run.id, 2)
    assert target and target.classification_status == "insufficient_evidence"
    assert asyncio.run(pipeline.resume(run.id)) == run
    assert script.sessions == 1


def test_textless_seed_gets_a_profile_even_if_selection_hits_quota(
    store: RunStore,
) -> None:
    reader = Reader(store)
    reader.channels[1] = (
        MessageSnapshot(1, NOW, is_forwarded=True, forward_channel_id=2),
    )
    script = Script(ModelError("MODEL_QUOTA"))
    run = asyncio.run(script.pipeline(reader).run("@seed"))
    assert run.status == RunStatus.PARTIAL
    assert store.analysis.selection_error(run.id) == "MODEL_QUOTA"
    seed = store.analysis.load_profile(run.id, 1)
    assert seed and seed.posts_without_text == 1 and seed.needs_review


@pytest.mark.parametrize("invalid", ["{", neutral_batch()])
def test_overflow_during_repair_can_resume_without_a_checkpoint(
    store: RunStore, invalid: str
) -> None:
    reader = Reader(store, "News")
    first = Script(GET_POSTS, invalid, ModelError("MODEL_CONTEXT_EXCEEDED"))
    run = asyncio.run(first.pipeline(reader).run("@seed"))
    assert run.status == RunStatus.PARTIAL
    (batch,) = store.analysis.load_batches(run.id, 1)
    assert batch.error_code == "CORRECTION_CONTEXT_EXCEEDED"
    assert batch.pending_ids == (1,)

    retry = Script(GET_POSTS, neutral_batch(1), NEUTRAL)
    resumed = asyncio.run(retry.pipeline(reader).resume(run.id))
    assert resumed.status == RunStatus.COMPLETED
    assert resumed.llm_requests_used == 6


def test_overflow_after_checkpoint_still_allows_smaller_resume(store: RunStore) -> None:
    reader = Reader(store, "First", "Second")
    overflow = ModelError("MODEL_CONTEXT_EXCEEDED")
    first = Script(GET_POSTS, neutral_batch(2), overflow)
    run = asyncio.run(first.pipeline(reader).run("@seed"))
    assert run.status == RunStatus.PARTIAL
    (batch,) = store.analysis.load_batches(run.id, 1)
    assert batch.error_code == "CORRECTION_CONTEXT_EXCEEDED"
    assert batch.pending_ids == (1,)

    retry = Script(GET_POSTS, neutral_batch(1), NEUTRAL)
    resumed = asyncio.run(retry.pipeline(reader).resume(run.id))
    assert resumed.status == RunStatus.COMPLETED
    request = retry.requests[1].input
    assert isinstance(request, ToolResult)
    assert [p["post_id"] for p in json.loads(request.output)["posts"]] == [1]
