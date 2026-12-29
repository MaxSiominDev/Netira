import json
from pathlib import Path

import pytest

from netira.reporting.markdown import render_markdown

SNAPSHOT = Path(__file__).parent / "snapshots" / "dataset.json"


@pytest.mark.parametrize(
    ("username", "alias"),
    [("actual_name", r"@actual\_name · "), ("@ReLaY", ""), (None, "")],
)
def test_seed_shows_resolved_channel_before_summary(
    username: str | None, alias: str
) -> None:
    data = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    data["channels"][0].update(username=username, title="News\n[local]")
    header = render_markdown(data, {}).split("## Executive Summary")[0]
    assert header.startswith("# Netira · @relay")
    assert rf"Channel · News \[local\] · {alias}ID 11" in header


def test_quote_translation_requires_an_english_source_or_explicit_translation() -> None:
    data = json.loads(SNAPSHOT.read_bytes())
    data["evidence"]["E1"]["language"] = "de"
    data["evidence"]["E2"].update(language="de", translation="Station Seven")
    translations = {
        "Station 7": "Estación 7",
        "Station Seven": "Estación siete",
        "Station 7 update": "Wrong context",
    }
    lines = render_markdown(data, translations).splitlines()

    def citation(key: str) -> str:
        return next(line for line in lines if line.startswith(f'<a id="{key}">'))

    assert "Estación 7" not in citation("e1")
    assert "Estación siete" in citation("e2")
    assert "Estación 7" in citation("e3")
    assert "Wrong context" not in citation("e5")


def test_multiple_mentions_show_which_handle_each_citation_supports() -> None:
    data = json.loads(SNAPSHOT.read_bytes())
    text = "Report from @station and @external"
    for edge in data["relationships"][1:]:
        edge["target_channel_id"] = 22
        ref = data["evidence"][edge["evidence_ids"][0]]
        ref.update(quote=text, target_channel_id=22)
    report = render_markdown(data, {})
    for target in ("station", "external"):
        assert f'"{text}" → `@{target}`' in report


def test_forwarding_summary_distinguishes_matching_text_from_the_source() -> None:
    data = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    data["forwarding"][0].update(mentions=1, evidence_ids=["E5", "E6", "E7"])
    data["redistributions"] = [
        {
            "channel_id": 11,
            "target_channel_id": 22,
            "post_id": 1,
            "target_post_id": 1,
            "delay_seconds": 0,
            "evidence_ids": ["E6"],
            "shared_categories": [],
        },
        {
            "channel_id": 11,
            "target_channel_id": 22,
            "post_id": 2,
            "target_post_id": 2,
            "delay_seconds": 17,
            "evidence_ids": ["E5", "E1", "E3"],
            "shared_categories": ["polls"],
        },
    ]

    text = render_markdown(data, {})
    lead, network = text.split("## Channel Network")
    assert "One circulating text" in lead
    assert "Relay #2 · Matched text in North Gate #2" in lead
    assert "17 s · Poll closures" in lead
    assert "North Gate #1" not in lead
    assert "Among these forwards · 0 with links · 1 with mentions" in network
    assert "Counts by type overlap" in network

    data["redistributions"][1].update(channel_id=22, target_channel_id=11)
    assert "One circulating text" not in render_markdown(data, {})

    data["redistributions"][1].update(
        channel_id=11, target_channel_id=22, shared_categories=[]
    )
    assert "One circulating text" not in render_markdown(data, {})


def test_relationship_examples_use_distinct_posts_and_preserve_counts() -> None:
    data = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    evidence = data["evidence"]
    for key, post_id in (("E903", 2), ("E904", 2), ("E905", 1), ("E906", 3)):
        evidence[key] = dict(
            evidence["E5"], kind="link", post_id=post_id, message_id=post_id
        )
    data["relationships"].append(
        {
            "channel_id": 11,
            "target": "northgate",
            "target_channel_id": 22,
            "kind": "link",
            "verified": False,
            "evidence_ids": ["E903", "E904", "E905", "E906"],
        }
    )

    text = render_markdown(data, {})
    assert "Link × 3 · Unverified handle [E903](#e903) [E905](#e905)" in text
    assert "E904" not in text and "E906" not in text


def test_review_includes_both_sides_of_conflicts_without_fabricating_findings() -> None:
    data = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    relay, source = data["channels"]
    first = relay["posts"][1]
    other = source["posts"][0]
    first["findings"] = []
    first["review_peers"] = [{"channel_id": 22, "post_id": 2}]
    other["review_peers"] = [{"channel_id": 11, "post_id": 2}]
    other["findings"][0]["needs_review"] = False

    text = render_markdown(data, {})
    review = text.split("## Human Review")[1].split("## Evidence")[0]
    assert "**Posts for review** 4 · **Flagged findings** 2" in review
    assert (
        "Relay #2 · Identical text with different categories · North Gate #2 · No findings"
        in review
    )
    assert (
        "North Gate #2 · Identical text with different categories · Relay #2" in review
    )
    assert "[E3](#e3)" in review and "[E1](#e1)" not in review


def test_long_forwarding_observations_keep_two_distinct_citations() -> None:
    data = json.loads(SNAPSHOT.read_text())
    data["evidence"]["E903"] = data["evidence"]["E5"].copy()
    data["evidence"]["E904"] = dict(data["evidence"]["E5"], post_id=3)
    data["observations"] = [
        {
            "kind": "repeated_forwarding",
            "evidence_ids": ["E5", "E903", "E6", "E904"],
            "interpretation": "Several updates were forwarded.",
        }
    ]
    text = render_markdown(data, {})
    assert "Several updates were forwarded. [E5](#e5) [E6](#e6)" in text
    assert "[E903]" not in text and "[E904]" not in text
    assert len(data["observations"][0]["evidence_ids"]) == 4


def test_selection_context_does_not_change_finding_quotes() -> None:
    data = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    data["evidence"]["E5"]["quote"] = "Station 7 up"
    text = render_markdown(data, {})
    assert "c1 · **North Gate (id:22)**" in text
    assert '"Station 7 update"' in text.split('id="e5"')[1].splitlines()[0]
    assert '"Station 7"' in text.split('id="e1"')[1].splitlines()[0]
    assert data["evidence"]["E5"]["quote"] == "Station 7 up"


def test_single_channel_summary_uses_the_profile_and_its_citations() -> None:
    data = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    channel = data["channels"][0]
    data.update(
        channels=[channel],
        discovery=[],
        relationships=[],
        forwarding=[],
        observations=[],
        synthesis_status="skipped",
    )
    text = render_markdown(data, {})
    summary, network = text.split("## Channel Network")
    assert "1 channel · 2/3 posts analyzed" in summary
    assert "The forwards provide updates on Station 7." in summary
    assert "[E1](#e1) [E2](#e2)" in summary
    assert "Only one channel was collected" in network
    assert text.count("The text does not establish support for early closure.") == 1

    channel["profile"] = None
    summary = render_markdown(data, {}).split("## Channel Network")[0]
    assert "Profile unavailable" in summary
    assert "[E1]" not in summary


def test_single_forward_is_secondary_to_a_cross_channel_finding() -> None:
    data = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    data["forwarding"][0].update(posts=1, evidence_ids=["E5"])
    summary = render_markdown(data, {}).split("## Channel Network")[0]
    assert "Two posts mention Station 7. [E1](#e1) [E3](#e3)" in summary
    data["observations"] = []
    summary = render_markdown(data, {}).split("## Channel Network")[0]
    assert "1/3 posts (33.33%)" in summary


def test_assessment_depends_on_qualifying_posts_not_citation_count() -> None:
    data = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    data["taxonomy"]["analysis_mode"] = "topic"
    profile = data["channels"][1]["profile"]
    text = render_markdown(data, {})
    assert "Matching posts · 2/2 · Check both cited posts." in text
    assert text.count("two-post minimum") == 1

    profile["posts_analyzed"] = 5
    profile["narratives"]["polls"]["qualifying_post_ids"] = [1, 2, 3]
    text = render_markdown(data, {})
    assert "Matching posts · 3/5" in text
    assert "two-post minimum" not in text


def test_neutral_assessment_links_the_sample_and_keeps_finding_citations() -> None:
    data = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    channel = data["channels"][0]
    profile = channel["profile"]
    profile.update(classification_status="unrelated", primary_category=None)
    text = render_markdown(data, {})
    assert "**Elections · Unrelated** [E1](#e1) [E2](#e2)" in text
    assert "Endorsing posts · 0/2 · [dataset.json · 11](dataset.json)" in text
    assert "[E13](#e13) [E14](#e14)" in text


def test_neutral_sample_without_findings_uses_no_invented_citations() -> None:
    data = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    data["taxonomy"]["analysis_mode"] = "topic"
    channel = data["channels"][0]
    channel["profile"].update(
        classification_status="unrelated", primary_category=None, narratives={}
    )
    channel["supporting_evidence_ids"] = []
    for post in channel["posts"]:
        post["findings"] = []
    data.update(
        channels=[channel],
        forwarding=[],
        relationships=[],
        observations=[],
        discovery=[],
    )
    summary = render_markdown(data, {}).split("## Channel Network")[0]
    assert "Matching posts · 0/2 · [dataset.json · 11](dataset.json)" in summary
    assert "[E1]" not in summary and "[E2]" not in summary
    assert "[E13](#e13) [E14](#e14)" in summary

    channel["profile"].update(
        classification_status="insufficient_evidence", posts_analyzed=0
    )
    text = render_markdown(data, {})
    assert "Matching posts" not in text and "0/0" not in text


def test_publication_dates_exclude_idle_days_and_empty_channels() -> None:
    data = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    first, second = data["channels"]
    first["profile"].update(classification_status="unrelated", primary_category=None)
    first["metrics"]["observation_end"] = "2026-12-27"
    empty = second.copy()
    empty.update(
        channel_id=33,
        title="Empty",
        posts=[],
        profile=None,
        metrics=dict(
            second["metrics"],
            posts_collected=0,
            posts_with_known_views=0,
            mean_views=None,
            median_views=None,
            forwarded_posts=0,
            average_posts_per_day=None,
            observation_days=0,
            observation_start=None,
            observation_end="2026-12-28",
        ),
    )
    data["channels"].append(empty)
    second["metrics"]["observation_end"] = "2026-12-27"
    text = render_markdown(data, {})
    assert "Published · 2026-01-01 UTC" in text
    assert "Collected · 2026-12-27 / 2026-12-28 UTC" in text
    assert "**Elections · Unrelated**" in text
    assert "Observation period · 2026-01-01 / 2026-12-27 UTC" in text
    assert "No posts collected." in text
    data.update(
        channels=[empty],
        observations=[],
        evidence={},
        forwarding=[],
        discovery=[],
        relationships=[],
        redistributions=[],
        synthesis_status="skipped",
    )
    report = render_markdown(data, {})
    assert "No posts collected." in report
    assert "0/0" not in report


def test_clock_skew_keeps_dates_without_a_backwards_interval() -> None:
    data = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    data["channels"][0]["metrics"].update(
        observation_end="2025-12-30", observation_days=0, average_posts_per_day=None
    )
    report = render_markdown(data, {})
    assert "Observation period · Unknown" in report
    assert "Collected · 2025-12-30 UTC" in report
    assert "2026-01-01 / 2025-12-30" not in report


def test_forward_citation_shows_both_timestamps_and_header_message_id() -> None:
    data = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    msg = data["channels"][0]["posts"][1]["messages"][0]
    msg.update(forward_message_id=7, forward_published_at="2025-12-31T23:45:00Z")
    lines = render_markdown(data, {}).splitlines()
    forward = next(line for line in lines if line.startswith('<a id="e5">'))
    assert "2026-01-01 00:00:00 UTC" in forward
    assert (
        "Forwarded from North Gate · ID 22 · Message 7 · 2025-12-31 23:45:00 UTC"
        in forward
    )
    other = next(line for line in lines if line.startswith('<a id="e6">'))
    assert "Forwarded from North Gate · ID 22" in other
    assert "23:45:00" not in other


def test_distinguishes_namesakes_in_network_and_citations() -> None:
    data = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    for channel in data["channels"]:
        channel["title"] = "News"
    text = render_markdown(data, {})
    assert "News (11) → News (22)" in text
    assert "Forwarded from News (22) [E5]" in text
    assert "[News (11) · 2026" in text
    assert "[News (22) · 2026" in text
    assert "News (22) · ID 22" not in text


def test_metrics_distinguish_small_positive_values_from_zero_and_missing() -> None:
    data = json.loads(SNAPSHOT.read_bytes())
    data["channels"][0]["metrics"].update(
        average_posts_per_day=3 / 1000, forwards_per_1000_views=1000 / 500000
    )
    data["channels"][1]["metrics"].update(
        average_posts_per_day=0.01, forwards_per_1000_views=0
    )
    report = render_markdown(data, {})
    assert "Relay | 100 | <0.01 | 1/3 | 5 | 5 | 2/3 | <0.01" in report
    assert "North Gate | ? | 0.01 | 0/2 | ? | ? | 0/2 | 0" in report


@pytest.mark.parametrize("with_post", [False, True])
def test_description_is_not_a_post_in_the_network(with_post: bool) -> None:
    data = json.loads(SNAPSHOT.read_bytes())
    edge = data["relationships"][2]
    edge["target_channel_id"] = 22
    if with_post:
        edge["evidence_ids"].append("E7")
    report = render_markdown(data, {})
    line = next(
        line for line in report.splitlines() if "→ North Gate · Mention" in line
    )
    assert "Description" in line and "[E8]" in line
    if with_post:
        assert "Mention × 1" in line and "[E7]" in line
    else:
        assert "×" not in line
