from datetime import UTC, datetime
from pathlib import Path

import pytest
from playwright.sync_api import expect, sync_playwright

from evaluation.dataset import Case, Dataset
from evaluation.report import render
from evaluation.runner import Run
from netira.analysis.classification import PostClassification
from netira.analysis.config import AnalysisConfig
from netira.config import Settings
from netira.taxonomy import load_taxonomy


@pytest.mark.browser
def test_evaluation_filters_and_navigation_offline(tmp_path: Path) -> None:
    payload = '</div><script>throw Error("unexpected script")</script>'
    dataset = Dataset(
        cases=(
            Case(id="one", text=payload, language="en", expected=()),
            Case(id="two", text="דיווח", language="he", expected=None),
        )
    )
    run = Run(
        started=datetime.now(UTC),
        dataset=dataset,
        config=AnalysisConfig.capture(Settings.model_construct(), load_taxonomy()),
        posts={"two": PostClassification(post_id=2, findings=())},
    )
    second = run.model_copy(deep=True)
    second.posts["one"] = PostClassification(post_id=1, findings=())
    path = tmp_path / "comparison.html"
    path.write_text(render(run, second), encoding="utf-8")
    errors: list[str] = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(offline=True, viewport={"width": 360, "height": 700})
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on(
            "request",
            lambda r: errors.append(r.url) if not r.url.startswith("file:") else None,
        )
        page.set_default_timeout(4000)
        page.goto(path.as_uri())
        expect(page.locator("output")).to_have_text("2 / 2")
        page.get_by_label("Outcome").select_option("changed")
        expect(page.locator("output")).to_have_text("1 / 2")
        page.get_by_role("combobox", name="Language").select_option("he")
        expect(page.locator("output")).to_have_text("0 / 2")
        page.get_by_role("link", name="Open one").click()
        expect(page.locator("#post-1 .source")).to_have_text(payload)
        expect(page.locator("output")).to_have_text("2 / 2")
        page.get_by_role("searchbox").fill("דיווח")
        expect(page.locator("#post-2")).to_be_visible()
        expect(page.locator("#post-1")).to_be_hidden()
        page.locator("details").first.locator("summary").click()
        assert page.evaluate("document.documentElement.scrollWidth") == 360
        browser.close()
    assert not errors
