import asyncio
import json
from collections import Counter
from datetime import UTC, datetime
from unittest.mock import Mock
from uuid import uuid4

import pytest

from evaluation.comparison import compare
from evaluation.dataset import Case, Dataset, Reference, Scenario, load_dataset
from evaluation.report import render
from evaluation.runner import Run
from evaluation.scoring import Counts, score, score_profile
from netira.ai.agent import Agent
from netira.analysis.classification import BatchResult, Finding, PostClassification
from netira.analysis.config import AnalysisConfig
from netira.analysis.evidence import Citation
from netira.analysis.profile import Assessment, profile
from netira.analysis.summary import Summary
from netira.config import Settings
from netira.domain import MessageSnapshot, PostSnapshot
from netira.taxonomy import Category, Taxonomy, load_taxonomy

TOPIC = Taxonomy(
    name="Transit",
    version="1",
    categories=(Category(id="bus", name="Bus", description="Bus routes"),),
)
A = Reference(category="classic_tropes", stance="endorsement", anchors=("claim",))
B = Reference(
    category="conspiracy_theories", stance="rejection", anchors=("claim", "denied")
)


def prediction(i: int, *items: Reference) -> PostClassification:
    citation = Citation(
        source_id=f"{i}:message_text", quote="claim", language="en", translation=None
    )
    return PostClassification(
        post_id=i,
        findings=tuple(
            Finding(
                category_id=r.category,
                stance=r.stance,
                rationale="test",
                evidence=(citation,),
            )
            for r in items
        ),
    )


def sample() -> Run:
    rows = ((A, B), (B,), (), (A,), None, ())
    dataset = Dataset(
        cases=tuple(
            Case(id=str(i), text="claim denied", expected=expected)
            for i, expected in enumerate(rows, 1)
        )
    )
    return Run(
        started=datetime.now(UTC),
        dataset=dataset,
        config=AnalysisConfig.capture(Settings.model_construct(), load_taxonomy()),
        posts={
            "1": prediction(1, A, B),
            "2": prediction(2, A),
            "3": prediction(3, B),
            "5": prediction(5, A),
        },
    )


def test_partial_results_multiple_labels_and_unlabeled_controls() -> None:
    run = sample()
    result = score(run)
    assert (result.total, result.answered, result.labeled, result.exact) == (6, 4, 5, 1)
    assert result.findings == Counts(correct=2, extra=2, missed=2)
    assert (
        result.findings.f1 == result.findings.precision == result.findings.recall == 0.5
    )
    assert result.endorsed_posts == Counts(correct=1, extra=1, missed=1)
    assert result.by_category["violent_incitement"].precision is None
    assert result.confusion["absent", "endorsement"] == 1
    assert result.confusion["endorsement", "missing"] == 1
    assert (result.covered, result.anchored) == (1, 4)
    assert (result.valid, result.submitted) == (5, 5)
    assert [r.outcomes[0] for r in compare(run)] == [
        "evidence",
        "mismatch",
        "mismatch",
        "missing",
        "unlabeled",
        "missing",
    ]
    run.posts["1"].findings[0].evidence = ()
    assert score(run).valid == 4
    assert score(run).covered == 0


def test_wrong_category_does_not_invent_a_false_publisher_attribution() -> None:
    run = sample()
    run.posts["4"] = prediction(4, Reference(category=B.category, stance="endorsement"))
    assert score(run).endorsements == Counts(1, 2, 1)
    assert score(run).endorsed_posts == Counts(2, 1, 0)


def test_threshold_counts_distinct_posts_not_duplicate_findings() -> None:
    run = sample()
    group = Scenario(
        id="Threshold", posts=("1", "2"), status="insufficient_evidence", primary=None
    )
    assert score_profile(run, group).eligible == {A.category}
    assert score_profile(run, group).expected == set()
    run.posts["1"] = prediction(1, A, A)
    run.posts["2"] = prediction(2, B)
    assert score_profile(run, group).eligible == set()
    del run.posts["1"]
    assert score_profile(run, group).eligible is None


def test_compare_pairs_on_inputs_and_labels_but_allows_model_changes() -> None:
    run = sample()
    other = Run.model_validate_json(run.model_dump_json())
    other.config = other.config.model_copy(update={"model": "second", "batch_size": 25})
    other.posts["6"] = prediction(6)
    assert [r.key for r in compare(run, other) if r.changed] == ["6"]
    other.dataset = Dataset(cases=other.dataset.cases[::-1])
    with pytest.raises(ValueError, match="identical"):
        compare(run, other)
    other.dataset = run.dataset
    other.config = other.config.model_copy(update={"taxonomy": TOPIC})
    with pytest.raises(ValueError, match="identical"):
        compare(run, other)


def test_topic_mode_and_invalid_references() -> None:
    ref = Reference(category="bus", stance=None)
    case = Case(id="1", text="claim", expected=(ref,))
    dataset = Dataset(cases=(case,))
    run = Run(
        started=datetime.now(UTC),
        dataset=dataset,
        config=AnalysisConfig.capture(Settings.model_construct(), TOPIC),
        posts={"1": prediction(1, ref)},
    )
    assert score(run).exact == 1
    assert "Endorsement F1" not in render(run)
    with pytest.raises(ValueError, match="taxonomy"):
        dataset.validate_taxonomy(load_taxonomy())
    with pytest.raises(ValueError, match="Duplicate case"):
        Dataset(cases=(case, case))
    with pytest.raises(ValueError, match="Unknown evidence"):
        Case(id="2", text="missing", expected=(A,))
    with pytest.raises(ValueError, match="bare forward"):
        Case(id="2", text="claim", expected=(A,), forwarded=True)
    with pytest.raises(ValueError, match="Missing labeled post"):
        Dataset(
            cases=(case,),
            scenarios=(
                Scenario(id="x", posts=("absent",), status="unrelated", primary=None),
            ),
        )


def test_fixture_balance_and_exact_source_evidence() -> None:
    holdout = load_dataset("holdout")
    regression = load_dataset("regression")
    for d in (holdout, regression):
        d.validate_taxonomy(load_taxonomy())
    assert len(regression.cases) == 364
    assert len(holdout.cases) == 250
    assert len(holdout.scenarios) == 8
    assert len({c.text for c in holdout.cases}) == 250
    assert not {c.text for c in holdout.cases} & {c.text for c in regression.cases}
    for i in range(0, 250, 25):
        batch = holdout.cases[i : i + 25]
        assert Counter(c.language for c in batch) == dict.fromkeys(
            ["he", "ar", "ru", "en", "mixed"], 5
        )
        assert sum(c.expected == () for c in batch) == 5
        assert (
            len({(r.category, r.stance) for c in batch for r in c.expected or ()}) == 20
        )
    counts = Counter(
        (c.language, r.category, r.stance)
        for c in holdout.cases
        for r in c.expected or ()
    )
    assert len(counts) == 100 and set(counts.values()) == {2}
    assert all(r.anchors for case in holdout.cases for r in case.expected or ())


def test_changed_evidence_is_visible_without_counting_a_label_change() -> None:
    first = sample()
    second = first.model_copy(deep=True)
    second.posts["1"].findings[1].evidence[0].quote = "claim denied"
    row = compare(first, second)[0]
    assert row.outcomes == ("evidence", "match")
    assert row.changed and row.evidence_changed and not row.labels_changed
    assert "Labels changed on 0 of 4" in render(first, second)


def test_validate_saved_answers_even_without_reference_excerpts() -> None:
    run = sample()
    run.posts["5"].findings[0].evidence = ()
    assert compare(run)[4].outcomes == ("evidence",)
    run.posts["5"].findings[0].category_id = "unknown"
    with pytest.raises(ValueError, match="Invalid finding"):
        Run.model_validate_json(run.model_dump_json())


def test_album_is_one_supporting_post_even_with_two_citations() -> None:
    album = PostSnapshot(
        tuple(MessageSnapshot(i, datetime.now(UTC), "claim") for i in [1, 2]),
        grouped_id=1,
    )
    post = prediction(1, A)
    finding = post.findings[0]
    finding.evidence += (
        finding.evidence[0].model_copy(update={"source_id": "2:message_text"}),
    )
    agent = Mock(spec=Agent)
    agent.run.return_value = Assessment(
        classification_status="insufficient_evidence",
        primary_category=None,
        topic_post_ids=(1,),
        supporting_post_ids=(1,),
        summary=Summary(first="One album.", second="Review."),
        terms=(),
        shortfall_reason="Short post.",
    )
    result = asyncio.run(
        profile(
            agent,
            Mock(),
            uuid4(),
            load_taxonomy(),
            (album,),
            (BatchResult(posts=(post,)),),
        )
    )
    assert result.narratives[A.category].qualifying_post_ids == (1,)
    assert result.posts_analyzed == 1
    assert json.loads(agent.run.call_args.kwargs["prompt"])["eligible"] == []


def test_empty_findings_require_neutral_reference_only_for_new_runs() -> None:
    run = sample()
    group = Scenario(
        id="Empty", posts=("3", "6"), status="insufficient_evidence", primary=None
    )
    run.dataset = Dataset(cases=run.dataset.cases, scenarios=(group,))
    with pytest.raises(ValueError, match="Expected unrelated"):
        run.dataset.validate_taxonomy(run.config.taxonomy)
    with pytest.raises(ValueError, match="Expected unrelated"):
        Run.model_validate_json(run.model_dump_json())

    run.config = run.config.model_copy(update={"rules_version": 4})
    assert Run.model_validate_json(run.model_dump_json()).dataset == run.dataset


def test_link_only_sample_requires_insufficient_evidence_since_rules_seven() -> None:
    case = Case(id="link", text="https://t.me/Library", expected=())
    group = Scenario(id="links", posts=("link",), status="unrelated", primary=None)
    data = Dataset(cases=(case,), scenarios=(group,))
    taxonomy = load_taxonomy()
    data.validate_taxonomy(taxonomy, rules_version=6)
    with pytest.raises(ValueError, match="Expected insufficient_evidence"):
        data.validate_taxonomy(taxonomy)

    updated = group.model_copy(update={"status": "insufficient_evidence"})
    data = Dataset(cases=(case,), scenarios=(updated,))
    data.validate_taxonomy(taxonomy)
    with pytest.raises(ValueError, match="Expected unrelated"):
        data.validate_taxonomy(taxonomy, rules_version=6)
