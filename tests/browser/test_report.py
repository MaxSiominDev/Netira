import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Browser, Page, expect, sync_playwright

from netira.reporting.html import render_html

pytestmark = pytest.mark.browser


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        yield browser
        browser.close()


@pytest.fixture
def page(browser: Browser) -> Iterator[Page]:
    page = browser.new_page(offline=True)
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on(
        "request",
        lambda r: errors.append(r.url) if not r.url.startswith("file:") else None,
    )
    yield page
    page.close()
    assert not errors


@pytest.fixture
def dataset() -> dict[str, Any]:
    snapshot = Path(__file__).parents[1] / "snapshots" / "dataset.json"
    data: dict[str, Any] = json.loads(snapshot.read_text(encoding="utf-8"))
    return data


def open_report(
    page: Page,
    directory: Path,
    data: dict[str, Any],
    language: str = "en",
    translations: dict[str, str] | None = None,
) -> None:
    report = directory / "report.html"
    report.write_text(render_html(data, language, translations or {}), encoding="utf-8")
    page.goto(report.as_uri())


@pytest.mark.parametrize(
    ("username", "alias"),
    [("actual_name", "@actual_name · "), ("@ReLaY", ""), (None, "")],
)
def test_seed_keeps_resolved_channel_identity(
    page: Page,
    tmp_path: Path,
    dataset: dict[str, Any],
    username: str | None,
    alias: str,
) -> None:
    dataset["channels"][0].update(username=username, title="חדשות <img>")
    open_report(page, tmp_path, dataset)
    expect(page.locator("h1")).to_have_text("@relay")
    expect(page.locator("#source")).to_have_text(
        f"Channel · חדשות <img> · {alias}ID 11"
    )
    expect(page.locator("#source img")).to_have_count(0)


def test_network_and_citations(
    page: Page, tmp_path: Path, dataset: dict[str, Any]
) -> None:
    open_report(page, tmp_path, dataset)
    expect(page.locator("h1")).to_have_text("@relay")
    expect(page.locator("#source")).to_have_text("Channel · Relay · ID 11")
    page.get_by_role("button", name="Switch to dark mode").click()
    expect(page.locator("html")).to_have_attribute("data-scheme", "dark")
    page.locator("#chart .edge").press("Enter")
    dialog = page.get_by_role("dialog")
    expect(dialog).to_contain_text("Verified identity")
    expect(dialog).to_contain_text("Repeated forwards.")
    expect(dialog.locator(".snippet")).to_have_count(2)
    dialog.locator(".snippet").first.click()
    dialog.get_by_role("button", name="E1", exact=True).click()
    expect(dialog.locator("mark")).to_have_text("Station 7")
    expect(dialog.get_by_role("link")).to_have_attribute("href", "https://t.me/relay/2")
    page.keyboard.press("Escape")
    page.get_by_role("button", name="Table").click()
    page.locator(".linkrow").filter(has_text="station").press("Space")
    expect(dialog).to_contain_text("Unverified handle")
    dialog.locator(".snippet").click()
    expect(dialog.locator("mark")).to_have_text("@station")
    expect(dialog).to_contain_text("Where?")
    page.keyboard.press("Escape")
    page.locator(".linkrow").filter(has_text="external").click()
    dialog.locator(".snippet").click()
    expect(dialog.locator("mark")).to_contain_text("@external")


def test_alias_of_the_seed_does_not_count_as_an_external_channel(
    page: Page, tmp_path: Path, dataset: dict[str, Any]
) -> None:
    dataset["relationships"][1]["target_channel_id"] = 11
    dataset["evidence"]["E7"]["target_channel_id"] = 11
    open_report(page, tmp_path, dataset)
    expect(page.locator("#network .legend")).to_contain_text("Outside the sample · 1")


@pytest.mark.parametrize("key, target", [("E7", "station"), ("E8", "external")])
def test_mention_dialog_identifies_the_target_in_a_shared_excerpt(
    page: Page, tmp_path: Path, dataset: dict[str, Any], key: str, target: str
) -> None:
    text = "Report from @station and @external"
    channel = dataset["channels"][0]
    channel["description"] = text
    poll = channel["posts"][2]["messages"][0]["poll"]
    poll["answers"][0]["text"] = text
    dataset["evidence"][key]["quote"] = text
    open_report(page, tmp_path, dataset)
    page.get_by_role("button", name="Table").click()
    page.locator(".linkrow").filter(has_text=target).click()
    dialog = page.get_by_role("dialog")
    dialog.locator(".snippet").click()
    expect(dialog).to_contain_text(f"→ @{target}")
    expect(dialog.locator("mark")).to_have_text(text)


def test_album_and_profile(page: Page, tmp_path: Path, dataset: dict[str, Any]) -> None:
    open_report(page, tmp_path, dataset)
    page.locator("#chart .node").last.press("Space")
    dialog = page.get_by_role("dialog")
    expect(dialog).to_contain_text("Unknown")
    expect(dialog).to_contain_text("Only one recurring term.")
    dialog.get_by_role("button", name="E3", exact=True).click()
    expect(dialog.locator("mark")).to_have_text("Station 7")
    expect(dialog).to_contain_text("#3")
    expect(dialog.get_by_role("link")).to_have_attribute(
        "href", "https://t.me/northgate/2"
    )
    dialog.get_by_role("button", name="Back", exact=True).click()
    expect(dialog).to_contain_text("Recurring terms")


def test_matrix_and_filters(
    page: Page, tmp_path: Path, dataset: dict[str, Any]
) -> None:
    open_report(page, tmp_path, dataset)
    cells = page.locator(".heatmap .cell")
    expect(cells.first).to_contain_text("100%2/2")
    page.get_by_role("button", name="Endorsement", exact=True).click()
    expect(cells.first).to_contain_text("0%0/2")
    expect(cells.last).to_contain_text("100%2/2")
    cells.last.click()
    expect(page.locator(".snippet")).to_have_count(2)
    page.keyboard.press("Escape")
    rows = page.locator(".postrow")
    expect(rows).to_have_count(5)
    expect(rows.first).to_contain_text("Textless")
    page.locator("#allReview").click()
    expect(rows).to_have_count(4)
    page.get_by_role("searchbox").fill("E7")
    rows.click()
    expect(page.locator("mark")).to_have_text("@station")
    page.keyboard.press("Escape")
    page.get_by_role("button", name="Clear filters").click()
    page.locator("#topic").select_option("polls")
    page.locator("#stance").select_option("endorsement")
    expect(rows).to_have_count(2)
    page.locator("#who").select_option("11")
    expect(rows).to_have_count(0)
    page.locator("#stance").select_option("unclear")
    expect(rows).to_have_count(2)


def test_matrix_opens_the_matching_stance(
    page: Page, tmp_path: Path, dataset: dict[str, Any]
) -> None:
    post = dataset["channels"][1]["posts"][0]
    source = dataset["evidence"]["E3"]
    dataset["evidence"]["E903"] = dict(source, stance="rejection", quote="is closed")
    post["findings"].insert(
        0, dict(post["findings"][0], stance="rejection", evidence_ids=["E903"])
    )
    open_report(page, tmp_path, dataset)
    page.get_by_role("button", name="Endorsement", exact=True).click()
    page.locator(".heatmap .cell").last.click()
    page.locator(".snippet").first.click()
    expect(page.locator("#detailtitle")).to_have_text("Evidence E3")
    expect(page.locator("mark")).to_have_text("Station 7")


def test_search_matches_evidence_ids_exactly(
    page: Page, tmp_path: Path, dataset: dict[str, Any]
) -> None:
    open_report(page, tmp_path, dataset)
    search = page.get_by_role("searchbox")
    rows = page.locator(".postrow")
    search.fill(" e1 ")
    expect(rows).to_have_count(1)
    expect(rows.locator(".ref")).to_have_text("E1")
    search.fill("E12")
    expect(rows.locator(".ref")).to_have_text("E12")
    search.fill("STATION 7")
    expect(rows).to_have_count(4)


def test_search_description_evidence_respects_filters(
    page: Page, tmp_path: Path, dataset: dict[str, Any]
) -> None:
    open_report(page, tmp_path, dataset)
    page.get_by_role("searchbox").fill("e8")
    rows = page.locator(".postrow")
    expect(page.locator("#found")).to_have_text("Description · 1")
    expect(rows.locator(".ref")).to_have_text("E8")
    rows.click()
    expect(page.locator("#detailtitle")).to_have_text("Evidence E8")
    expect(page.locator("mark")).to_have_text("News from @external")
    page.keyboard.press("Escape")
    for selector, value in [
        ("#who", "22"),
        ("#topic", "polls"),
        ("#stance", "unclear"),
    ]:
        page.locator(selector).select_option(value)
        expect(rows).to_have_count(0)
        page.locator(selector).select_option("")
        expect(rows).to_have_count(1)
    page.locator("#who").select_option("11")
    expect(rows).to_have_count(1)
    page.locator("#flagged").click()
    expect(page.locator("#found")).to_have_text("Description · 0")
    expect(rows).to_have_count(0)
    page.locator("#reset").click()
    expect(page.locator("#found")).to_have_text("5/5")


def test_conflicting_post_without_findings_or_citations(
    page: Page, tmp_path: Path, dataset: dict[str, Any]
) -> None:
    first, second = dataset["channels"]
    missing = first["posts"][0]
    match = second["posts"][1]
    missing["classification_status"] = "analyzed"
    missing["messages"][0]["text"] = match["messages"][0]["text"]
    missing["review_peers"] = [{"channel_id": 22, "post_id": 1}]
    match["review_peers"] = [{"channel_id": 11, "post_id": 3}]
    dataset["redistributions"] = [
        {
            "channel_id": 11,
            "post_id": 3,
            "target_channel_id": 22,
            "target_post_id": 1,
            "delay_seconds": 18,
            "evidence_ids": ["E4"],
            "shared_categories": [],
        }
    ]
    open_report(page, tmp_path, dataset)
    expect(page.locator(".lead")).not_to_contain_text("One circulating text")
    expect(page.locator("#review .count").first).to_have_text("5")
    page.locator(".review").first.click()
    dialog = page.get_by_role("dialog")
    expect(dialog).to_contain_text("Identical text received different narrative labels")
    expect(dialog).to_contain_text("No findings")
    dialog.get_by_role("button", name="North Gate #1").click()
    expect(dialog).to_contain_text("Reports on the north gate.")
    dialog.get_by_role("button", name="Relay #3").click()
    expect(page.locator("#detailtitle")).to_have_text("Post #3")
    page.keyboard.press("Escape")
    page.locator("#allReview").click()
    expect(page.locator(".postrow")).to_have_count(5)


def test_forward_lead_and_overlap(
    page: Page, tmp_path: Path, dataset: dict[str, Any]
) -> None:
    dataset["forwarding"] = [
        {
            "channel_id": 11,
            "target_channel_id": 22,
            "posts": 2,
            "total": 3,
            "links": 0,
            "mentions": 1,
            "evidence_ids": ["E5", "E6"],
        }
    ]
    dataset["redistributions"] = [
        {
            "channel_id": 11,
            "post_id": 2,
            "target_channel_id": 22,
            "target_post_id": 1,
            "delay_seconds": 17,
            "evidence_ids": ["E1", "E4", "E5"],
            "shared_categories": ["polls"],
        }
    ]
    seed = dataset["channels"][0]
    seed["posts"][1]["messages"][0]["text"] = "Station 7 closed before noon"
    seed["metrics"]["observation_start"] = "2025-12-30"
    open_report(page, tmp_path, dataset)
    lead = page.locator(".lead")
    expect(lead).to_contain_text(
        "Relay · 2/3 Posts (66.67%) · Forwarded from North Gate"
    )
    expect(lead).to_contain_text("Relay #2 · Matched text in North Gate #1")
    expect(lead).to_contain_text("Time between posts 17 s")
    lead.get_by_role("button", name="Relay #2").click()
    expect(page.locator("#detailtitle")).to_have_text("Post #2")
    page.keyboard.press("Escape")
    page.locator("#chart .edge").click()
    expect(page.get_by_role("dialog")).to_contain_text(
        "mentioning the same channel · 1"
    )
    page.keyboard.press("Escape")
    page.locator("#chart .node").first.click()
    dialog = page.get_by_role("dialog")
    expect(dialog).to_contain_text("2025-12-30 / 2026-01-01 UTC · Analyzed posts 2/3")
    expect(dialog).to_contain_text("Recurring vocabulary describes the sample")


def test_term_is_not_a_verbatim_quote(
    page: Page, tmp_path: Path, dataset: dict[str, Any]
) -> None:
    dataset["channels"][0]["posts"][1]["messages"][0]["text"] = "STATION    7 update"
    open_report(page, tmp_path, dataset)
    page.locator("#chart .node").first.click()
    page.get_by_role("dialog").get_by_role("button", name="E9", exact=True).click()
    expect(page.locator("#detailbody")).to_contain_text(
        "Matched term · Station 7 · Whole term"
    )
    expect(page.locator("mark")).to_have_count(0)


def test_partial_run_with_missing_analysis(
    page: Page, tmp_path: Path, dataset: dict[str, Any]
) -> None:
    dataset["run"]["status"] = "partial"
    dataset["synthesis_status"] = "failed"
    dataset["observations"] = []
    dataset["forwarding"] = []
    dataset["issues"] = [
        {"stage": "classification", "channel_id": 11, "code": "BATCH_FAILED"}
    ]
    channel = dataset["channels"][0]
    channel["profile"] = None
    for post in channel["posts"][1:]:
        post.update(classification_status="failed", findings=[])
    open_report(page, tmp_path, dataset)
    expect(page.locator("#issues")).to_contain_text("BATCH_FAILED")
    expect(page.locator(".lead")).to_have_text("Summary unavailable")
    expect(page.locator(".heatmap .cell").first).to_be_disabled()
    expect(page.locator(".heatmap .cell").last).to_be_enabled()


def test_matching_text_in_another_language_does_not_inherit_a_translation(
    page: Page, tmp_path: Path, dataset: dict[str, Any]
) -> None:
    dataset["forwarding"] = []
    dataset["evidence"]["E1"]["language"] = "de"
    open_report(page, tmp_path, dataset, "es", {"Station 7": "Estación 7"})
    dialog = page.get_by_role("dialog")
    page.locator(".lead .cite").first.click()
    expect(dialog.locator("mark")).to_have_text("Station 7")
    expect(dialog).not_to_contain_text("Estación 7")
    page.keyboard.press("Escape")
    page.locator(".lead .cite").last.click()
    expect(dialog).to_contain_text("Estación 7")


def test_translated_topic_report_treats_untrusted_data_as_text(
    page: Page, tmp_path: Path, dataset: dict[str, Any]
) -> None:
    payload = '</script><img src="https://invalid.example/" onerror="alert(1)">'
    channel = dataset["channels"][0]
    channel["title"] = payload
    channel["posts"][1]["messages"][0]["text"] += payload
    dataset["taxonomy"]["analysis_mode"] = "topic"
    dataset["evidence"]["E1"]["url"] = "javascript:alert(1)"
    dataset["observations"][0]["interpretation"] = payload
    dataset["forwarding"] = []
    page.set_viewport_size({"width": 390, "height": 844})
    open_report(
        page, tmp_path, dataset, "he", {"Station 7": "תחנה 7", "Posts": "פוסטים"}
    )
    expect(page.locator("html")).to_have_attribute("dir", "rtl")
    expect(page.locator(".facts")).to_contain_text("פוסטים")
    expect(page.locator(".lead")).to_contain_text(payload)
    expect(page.locator("#stance")).to_be_hidden()
    expect(page.locator("#narratives .switch")).to_be_hidden()
    page.locator(".lead .cite").first.click()
    dialog = page.get_by_role("dialog")
    expect(dialog.locator("blockquote")).to_contain_text(payload)
    expect(dialog).to_contain_text("תחנה 7")
    expect(dialog.get_by_role("link")).to_have_count(0)
    expect(page.locator("img")).to_have_count(0)


def test_channel_profile_uses_included_candidate_before_duplicate(
    page: Page, tmp_path: Path, dataset: dict[str, Any]
) -> None:
    included = next(d for d in dataset["discovery"] if d["outcome"] == "included")
    dataset["discovery"].insert(
        0,
        dict(
            included,
            candidate_id="c9",
            target="northgate",
            outcome="duplicate",
            rationale="Duplicate alias.",
        ),
    )
    open_report(page, tmp_path, dataset)
    page.get_by_role("button", name="View profile").last.click()
    dialog = page.get_by_role("dialog")
    expect(dialog).to_contain_text("Repeated forwards.")
    expect(dialog).not_to_contain_text("Duplicate alias.")


def test_single_channel_summary_opens_profile_evidence(
    page: Page, tmp_path: Path, dataset: dict[str, Any]
) -> None:
    channel = dataset["channels"][0]
    dataset.update(
        channels=[channel],
        discovery=[],
        relationships=[],
        forwarding=[],
        observations=[],
        synthesis_status="skipped",
    )
    open_report(page, tmp_path, dataset)
    expect(page.locator("#coverage")).to_contain_text("Analyzed posts 2/3")
    lead = page.locator(".lead")
    expect(lead).to_contain_text("The forwards provide updates on Station 7.")
    expect(page.locator("#network .legend")).to_contain_text("Only one channel")
    lead.get_by_role("button", name="E1", exact=True).click()
    expect(page.locator("mark")).to_have_text("Station 7")

    page.keyboard.press("Escape")
    lead.get_by_role("button", name="E13", exact=True).click()
    expect(page.locator("mark")).to_have_text("Station 7 update")

    channel["profile"] = None
    dataset["issues"] = [{"stage": "profile", "code": "PROFILE_PENDING"}]
    open_report(page, tmp_path, dataset)
    expect(lead).to_have_text("Profile unavailable")
    expect(page.locator("#issues")).to_contain_text("PROFILE_PENDING")


def test_observation_precedes_an_isolated_forward(
    page: Page, tmp_path: Path, dataset: dict[str, Any]
) -> None:
    dataset["forwarding"][0].update(posts=1, evidence_ids=["E5"])
    open_report(page, tmp_path, dataset)
    lead = page.locator(".lead")
    expect(lead).to_contain_text("Two posts mention Station 7.")
    expect(lead.locator(".cite")).to_have_text(["E1", "E3"])

    dataset["observations"] = []
    open_report(page, tmp_path, dataset)
    expect(lead).to_contain_text("1/3")
    expect(lead).to_contain_text("Forwarding alone does not establish endorsement.")


def test_profile_distinguishes_endorsement_from_presence(
    page: Page, tmp_path: Path, dataset: dict[str, Any]
) -> None:
    open_report(page, tmp_path, dataset)
    rows = page.locator(".strip tbody tr")
    expect(rows.first).not_to_contain_text("Endorsing posts")
    expect(rows.last).to_contain_text("Endorsing posts · 2/2")
    rows.last.get_by_role("button", name="View profile").click()
    dialog = page.get_by_role("dialog")
    expect(dialog).to_contain_text("Check both cited posts.")
    dialog.get_by_role("button", name="E4", exact=True).click()
    expect(page.locator("#detailtitle")).to_have_text("Evidence E4")


def test_explorer_opens_the_filtered_finding(
    page: Page, tmp_path: Path, dataset: dict[str, Any]
) -> None:
    post = dataset["channels"][1]["posts"][0]
    post["findings"][0]["needs_review"] = False
    dataset["taxonomy"]["categories"].append(
        dict(dataset["taxonomy"]["categories"][0], id="hours", name="Opening hours")
    )
    dataset["evidence"]["E903"] = dict(
        dataset["evidence"]["E3"],
        category_id="hours",
        stance="rejection",
        quote="is closed",
    )
    post["findings"].append(
        dict(
            post["findings"][0],
            category_id="hours",
            stance="rejection",
            needs_review=True,
            evidence_ids=["E903"],
        )
    )
    open_report(page, tmp_path, dataset)
    rows = page.locator(".postrow")
    page.locator("#topic").select_option("hours")
    expect(rows.locator(".ref")).to_have_text("E903")
    expect(rows).to_contain_text("Rejection")
    rows.click()
    expect(page.locator("mark")).to_have_text("is closed")
    page.keyboard.press("Escape")
    page.locator("#topic").select_option("")
    page.locator("#stance").select_option("rejection")
    expect(rows.locator(".ref")).to_have_text("E903")
    page.locator("#query").fill("E3")
    expect(rows).to_have_count(0)
    page.locator("#allReview").click()
    expect(rows.filter(has_text="is closed").locator(".ref")).to_have_text("E903")
    page.locator("#stance").select_option("endorsement")
    expect(rows.filter(has_text="is closed")).to_have_count(0)
    page.locator("#stance").select_option("")
    page.locator("#query").fill("E3")
    expect(rows).to_have_count(0)
    page.locator("#flagged").click()
    expect(rows.locator(".ref")).to_have_text("E3")


def test_term_post_list_opens_the_term_reference(
    page: Page, tmp_path: Path, dataset: dict[str, Any]
) -> None:
    open_report(page, tmp_path, dataset)
    page.locator("#chart .node").first.click()
    dialog = page.get_by_role("dialog")
    dialog.get_by_role("button", name="Station 7", exact=True).click()
    dialog.locator(".snippet").first.click()
    expect(page.locator("#detailtitle")).to_have_text("Evidence E9")
    expect(dialog).to_contain_text("Matched term · Station 7 · Whole term")
    expect(dialog.locator("mark")).to_have_count(0)


def test_forward_lead_excludes_reverse_direction(
    page: Page, tmp_path: Path, dataset: dict[str, Any]
) -> None:
    dataset["redistributions"] = [
        {
            "channel_id": 22,
            "target_channel_id": 11,
            "post_id": 1,
            "target_post_id": 2,
            "delay_seconds": 25,
            "shared_categories": ["polls"],
            "evidence_ids": ["E4", "E1"],
        }
    ]
    open_report(page, tmp_path, dataset)
    lead = page.locator(".lead")
    expect(lead).to_contain_text("Forwarded from North Gate")
    expect(lead).not_to_contain_text("One circulating text")


def test_publication_range_is_distinct_from_collection_and_taxonomy_is_visible(
    page: Page, tmp_path: Path, dataset: dict[str, Any]
) -> None:
    first, second = dataset["channels"]
    first["profile"].update(classification_status="unrelated", primary_category=None)
    for channel in (first, second):
        channel["metrics"]["observation_end"] = "2026-12-27"
    second["posts"][0]["messages"][-1]["published_at"] = "2026-01-02T00:01:00Z"
    open_report(page, tmp_path, dataset)
    expect(page.locator("#dates")).to_have_text(
        "Published · 2026-01-01 / 2026-01-02 UTC"
    )
    expect(page.locator("#coverage")).to_contain_text("Collected · 2026-12-27 UTC")
    row = page.locator(".strip tbody tr").first
    expect(row).to_contain_text("Elections · Unrelated")
    row.get_by_role("button", name="View profile").click()
    dialog = page.get_by_role("dialog")
    expect(dialog).to_contain_text("Published · 2026-01-01 UTC")
    expect(dialog).to_contain_text("Observation period · 2026-01-01 / 2026-12-27 UTC")


def test_clock_skew_does_not_invent_an_observation_period(
    page: Page, tmp_path: Path, dataset: dict[str, Any]
) -> None:
    dataset["channels"][0]["metrics"].update(
        observation_end="2025-12-30", observation_days=0, average_posts_per_day=None
    )
    open_report(page, tmp_path, dataset)
    page.locator(".strip tbody tr").first.get_by_role(
        "button", name="View profile"
    ).click()
    dialog = page.get_by_role("dialog")
    expect(dialog).to_contain_text("Observation period · Unknown")
    expect(dialog).to_contain_text("Published · 2026-01-01 UTC")
    expect(dialog).to_contain_text("Collected · 2025-12-30 UTC")


def test_empty_sample_shows_no_ratios(
    page: Page, tmp_path: Path, dataset: dict[str, Any]
) -> None:
    channel = dataset["channels"][0]
    channel.update(posts=[], profile=None, supporting_evidence_ids=[])
    channel["metrics"].update(
        observation_start=None,
        observation_days=0,
        average_posts_per_day=None,
        posts_collected=0,
        posts_with_known_views=0,
        forwarded_posts=0,
        mean_views=None,
        median_views=None,
    )
    dataset.update(
        channels=[channel],
        observations=[],
        discovery=[],
        evidence={},
        relationships=[],
        forwarding=[],
        redistributions=[],
        synthesis_status="skipped",
    )
    open_report(page, tmp_path, dataset)
    expect(page.locator("#dates")).to_have_text("No posts collected.")
    expect(page.locator("#found")).to_have_text("0")
    cell = page.locator(".heatmap .cell")
    expect(cell).to_be_disabled()
    expect(cell).to_have_text("Unknown")
    expect(cell).to_have_accessible_name("Relay, Poll closures, Presence, Unknown")
    expect(page.locator("body")).not_to_contain_text("0/0")
    page.locator(".strip button.textlink").click()
    dialog = page.get_by_role("dialog")
    expect(dialog).to_contain_text("Views available · Unknown")
    expect(dialog).to_contain_text("Forwarded posts · Unknown")
    expect(dialog).not_to_contain_text("0/0")


@pytest.mark.parametrize("legacy", [False, True])
def test_neutral_topic_citation_opens_the_post(
    page: Page, tmp_path: Path, dataset: dict[str, Any], legacy: bool
) -> None:
    channel = dataset["channels"][0]
    dataset["taxonomy"]["analysis_mode"] = "topic"
    dataset.update(
        channels=[channel],
        discovery=[],
        relationships=[],
        forwarding=[],
        observations=[],
        synthesis_status="skipped",
    )
    for post in channel["posts"]:
        post["findings"] = []
    channel["profile"].update(
        classification_status="unrelated",
        primary_category=None,
        narratives={},
        summary={
            "first": "The posts describe Station 7.",
            "second": "No narratives were identified.",
        },
    )
    if legacy:
        channel.pop("topic_evidence_ids")
        channel["supporting_evidence_ids"] = ["E1"]
    else:
        channel["topic_evidence_ids"] = ["E1"]
        channel["supporting_evidence_ids"] = []
    dataset["evidence"] = {"E1": dict(dataset["evidence"]["E1"], kind="topic")}
    open_report(page, tmp_path, dataset)
    lead = page.locator(".lead")
    expect(lead).to_contain_text(
        "The posts describe Station 7. E1 No narratives were identified."
    )
    expect(lead).to_contain_text("Matching posts · 0/2")
    lead.get_by_role("button", name="Analyzed posts").click()
    dialog = page.get_by_role("dialog")
    expect(dialog.locator(".snippet")).to_have_count(2)
    dialog.locator(".snippet").last.click()
    expect(dialog).to_contain_text("Station 7 news")
    page.keyboard.press("Escape")
    lead.get_by_role("button", name="E1", exact=True).click()
    expect(page.locator("mark")).to_have_text("Station 7")


def test_neutral_rebuttals_keep_both_citations_and_sample_access(
    page: Page, tmp_path: Path, dataset: dict[str, Any]
) -> None:
    channel = dataset["channels"][0]
    profile = channel["profile"]
    profile.update(classification_status="unrelated", primary_category=None)
    profile["narratives"]["polls"]["stance_counts"] = {"rejection": 2}
    for post in channel["posts"]:
        for finding in post["findings"]:
            finding["stance"] = "rejection"
            for key in finding["evidence_ids"]:
                dataset["evidence"][key]["stance"] = "rejection"
    open_report(page, tmp_path, dataset)
    row = page.locator(".strip tbody tr").first
    expect(row).to_contain_text("Endorsing posts · 0/2")
    row.get_by_role("button", name="View profile").click()
    dialog = page.get_by_role("dialog")
    expect(dialog).to_contain_text("Endorsing posts · 0/2")
    expect(dialog.get_by_role("button", name="E1", exact=True)).to_be_visible()
    expect(dialog.get_by_role("button", name="E13", exact=True)).to_be_visible()
    dialog.get_by_role("button", name="Analyzed posts").click()
    expect(dialog.locator(".snippet")).to_have_count(2)
    expect(dialog).not_to_contain_text("North Gate")


def test_masked_link_keeps_visible_label_and_normalized_target(
    page: Page, tmp_path: Path, dataset: dict[str, Any]
) -> None:
    dataset["evidence"]["E7"].update(
        kind="link", target="library", value="https://t.me/Library/2?single"
    )
    dataset["relationships"][1].update(kind="link", target="library")
    open_report(page, tmp_path, dataset)
    page.get_by_role("button", name="Table").click()
    page.locator(".linkrow").filter(has_text="library").click()
    dialog = page.get_by_role("dialog")
    expect(dialog.locator(".snippet")).to_contain_text("t.me/library")
    dialog.locator(".snippet").click()
    expect(dialog.locator("mark")).to_have_text("@station")
    expect(dialog).to_contain_text("t.me/library")
    expect(dialog).not_to_contain_text("?single")


def test_forward_details_in_post_dialog(
    page: Page, tmp_path: Path, dataset: dict[str, Any]
) -> None:
    message = dataset["channels"][0]["posts"][1]["messages"][0]
    message.update(forward_message_id=7, forward_published_at="2025-12-31T23:45:00Z")
    open_report(page, tmp_path, dataset)
    page.get_by_role("button", name="E5", exact=True).first.click()
    dialog = page.get_by_role("dialog")
    expect(dialog.locator("mark")).to_have_text("Station 7 update")
    expect(dialog).to_contain_text("2026-01-01 00:00:00 UTC")
    expect(dialog).to_contain_text(
        "Forwarded from North Gate · ID 22 · Message 7 · 2025-12-31 23:45:00 UTC"
    )


def test_forwarded_poll_highlights_the_question_only(
    page: Page, tmp_path: Path, dataset: dict[str, Any]
) -> None:
    message = dataset["channels"][0]["posts"][1]["messages"][0]
    question = "Station 7 update?"
    message.update(
        text=None,
        poll={"question": {"text": question}, "answers": [{"text": question}]},
    )
    dataset["evidence"]["E5"]["quote"] = question
    open_report(page, tmp_path, dataset)
    page.get_by_role("button", name="E5", exact=True).first.click()
    blocks = page.get_by_role("dialog").locator("blockquote")
    expect(blocks.first.locator("mark")).to_have_text(question)
    expect(blocks.last.locator("mark")).to_have_count(0)


def test_network_and_dialog_distinguish_channels_with_the_same_title(
    page: Page, tmp_path: Path, dataset: dict[str, Any]
) -> None:
    for channel in dataset["channels"]:
        channel["title"] = "Central News Network"
    open_report(page, tmp_path, dataset)
    lead = page.locator(".lead")
    expect(lead).to_contain_text("Central News Network (11)")
    expect(lead).to_contain_text("Forwarded from Central News Network (22)")
    expect(page.locator("#chart .node").first).to_contain_text("ID 11")
    expect(page.locator("#chart .node").last).to_contain_text("ID 22")
    lead.get_by_role("button", name="E5", exact=True).click()
    expect(page.get_by_role("dialog")).to_contain_text("Central News Network (11)")
    assert dataset["channels"][0]["title"] == "Central News Network"


def test_profile_preserves_small_positive_rates(
    page: Page, tmp_path: Path, dataset: dict[str, Any]
) -> None:
    dataset["channels"][1]["metrics"].update(
        average_posts_per_day=2 / 748, forwards_per_1000_views=1000 / 500000
    )
    open_report(page, tmp_path, dataset)
    page.locator("#chart .node").last.press("Space")
    dialog = page.get_by_role("dialog")
    expect(dialog).to_contain_text("Posts per day · <0.01")
    expect(dialog).to_contain_text("Forwards per 1,000 views · <0.01")


def test_description_is_separate_from_post_counts(
    page: Page, tmp_path: Path, dataset: dict[str, Any]
) -> None:
    edge = dataset["relationships"][2]
    edge.update(target_channel_id=22, evidence_ids=["E8", "E7"])
    open_report(page, tmp_path, dataset)
    graph = page.locator("#chart .edge").last
    expect(graph.locator("text")).to_have_text("1?")
    expect(graph.locator("title")).to_contain_text("Description")
    graph.press("Enter")
    dialog = page.get_by_role("dialog")
    expect(dialog).to_contain_text("Distinct posts · 1 · References · 2")
    expect(dialog.locator(".snippet")).to_have_count(2)


def test_failed_leads_show_their_own_error_code(
    page: Page, tmp_path: Path, dataset: dict[str, Any]
) -> None:
    errors = {"station": "CHANNEL_PRIVATE", "external": "CHANNEL_NOT_FOUND"}
    for lead in dataset["discovery"][1:]:
        lead.update(
            selected=True, outcome="unavailable", error_code=errors[lead["target"]]
        )
    open_report(page, tmp_path, dataset)
    page.get_by_role("button", name="Table").click()
    for target, code in errors.items():
        row = page.locator(".linkrow").filter(has_text=target)
        if target == "external":
            expect(row).to_contain_text("Description")
        row.click()
        dialog = page.get_by_role("dialog")
        expect(dialog).to_contain_text(code)
        page.keyboard.press("Escape")
