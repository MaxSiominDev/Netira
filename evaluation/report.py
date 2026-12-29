import re
from collections.abc import Iterable
from html import escape
from pathlib import Path
from statistics import median

from .comparison import Row, compare
from .dataset import Case, Scenario
from .runner import Run
from .scoring import Counts, Scores, ratio, score, score_profile


def _percent(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.1%}"


def _fraction(n: int, total: int) -> str:
    return f"{n}/{total} ({_percent(ratio(n, total))})" if total else "N/A"


def _table(headers: list[str], rows: Iterable[Iterable[str]]) -> str:
    head = "".join(f"<th>{escape(title)}</th>" for title in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(v)}</td>" for v in row) + "</tr>" for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _metrics(run: Run, data: Scores) -> dict[str, str]:
    rates = run.estimated_usd()
    result = {
        "Answered posts": _fraction(data.answered, data.total),
        "Exact sets on labeled posts": _fraction(data.exact, data.labeled),
        "Category precision": _percent(data.categories.precision),
        "Category recall": _percent(data.categories.recall),
        "Category F1": _percent(data.categories.f1),
        "Category and stance F1": _percent(data.findings.f1),
    }
    if run.config.taxonomy.analysis_mode == "endorsement":
        result.update(
            {
                "Posts falsely marked as endorsing": str(data.endorsed_posts.extra)
                if data.labeled
                else "N/A",
                "Missed endorsing posts": str(data.endorsed_posts.missed)
                if data.labeled
                else "N/A",
                "Endorsement F1 by category": _percent(data.endorsements.f1),
                "Posts with unclear stance": _fraction(data.unclear, data.answered),
            }
        )
    result.update(
        {
            "Valid evidence on returned findings": _fraction(
                data.valid, data.submitted
            ),
            "Findings with all reference excerpts": _fraction(
                data.covered, data.anchored
            ),
            "Recorded calls": str(len(run.calls)) if run.calls else "N/A",
            "Median call time": f"{median(c.seconds for c in run.calls):.2f} s"
            if run.calls
            else "N/A",
            "Elapsed time": f"{run.seconds:.2f} s" if run.calls else "N/A",
            "Estimated cost": f"${rates:.5f}" if rates is not None else "N/A",
        }
    )
    if run.dataset.scenarios:
        profiles = [
            score_profile(run, s) for s in run.dataset.scenarios if not s.diagnostic
        ]
        complete = [p for p in profiles if p.eligible is not None]
        result.update(
            {
                "Profiles returned": _fraction(
                    len(run.profiles), len(run.dataset.scenarios)
                ),
                "Insufficient evidence": _fraction(
                    sum(
                        p.classification_status == "insufficient_evidence"
                        for p in run.profiles.values()
                    ),
                    len(run.profiles),
                ),
                "Correct eligibility sets": _fraction(
                    sum(p.expected == p.eligible for p in complete), len(complete)
                ),
                "Correct status and primary category": _fraction(
                    sum(bool(p.status_correct and p.primary_correct) for p in profiles),
                    len(profiles),
                ),
            }
        )
    return result


def _counts(title: str, values: Counts) -> list[str]:
    return [
        title,
        str(values.correct),
        str(values.extra),
        str(values.missed),
        _percent(values.precision),
        _percent(values.recall),
        _percent(values.f1),
    ]


def _breakdown(run: Run, data: Scores, languages: list[str], title: str) -> str:
    parts = [f"<h3>{escape(title)}</h3>"]
    parts.append(
        _table(
            ["Category", "Hits", "Extra", "Missed", "P", "R", "F1"],
            (_counts(k, v) for k, v in data.by_category.items()),
        )
    )
    parts.append(
        _table(
            ["Language", "Answered", "Exact", "F1", "Excerpts"],
            (
                [
                    lang,
                    _fraction(s.answered, s.total),
                    _fraction(s.exact, s.labeled),
                    _percent(s.findings.f1),
                    _fraction(s.covered, s.anchored),
                ]
                for lang in languages
                for s in [score(run, lang)]
            ),
        )
    )
    if data.confusion:
        parts.append(
            _table(
                ["Expected stance", "Observed", "Cases"],
                ([a, b, str(n)] for (a, b), n in sorted(data.confusion.items())),
            )
        )
    info = run.config
    parts.append(
        f"<p>{escape(info.api)} / rules {info.rules_version} / {run.started.isoformat()}</p>"
    )
    for task in ("classification", "profile"):
        parts.append(
            f"<div>{task} <code>{escape(info.prompt_hashes.get(task, 'unknown'))}</code></div>"
        )
    if run.rates:
        parts.append(
            f"<p>USD per million tokens, input {run.rates.input_per_million:g}, output {run.rates.output_per_million:g}.</p>"
        )
    if run.calls:
        parts.append(
            "<details><summary>Provider calls</summary>"
            + _table(
                ["Stage", "Model", "Input", "Output", "Seconds", "Result"],
                (
                    [
                        c.stage,
                        c.model,
                        str(c.input_tokens) if c.input_tokens is not None else "N/A",
                        str(c.output_tokens) if c.output_tokens is not None else "N/A",
                        f"{c.seconds:.2f}",
                        c.error or "OK",
                    ]
                    for c in run.calls
                ),
            )
            + "</details>"
        )
    return "".join(parts)


def _profile(group: Scenario, run: Run, title: str) -> str:
    result = score_profile(run, group)
    profile = run.profiles.get(group.id)
    eligible = (
        "missing"
        if result.eligible is None
        else ", ".join(sorted(result.eligible)) or "none"
    )
    title = f"<h3>{escape(title)}</h3>"
    label: str | None = "missing"
    if profile:
        label = (
            profile.primary_category
            if profile.classification_status == "classified"
            else profile.classification_status
        )
    outcome = (
        "match"
        if (
            result.eligible == result.expected
            and result.primary_correct
            and result.status_correct
            and not result.unsupported
        )
        else "mismatch"
    )
    if profile is None:
        outcome = "missing"
    elif group.diagnostic:
        outcome = "review"
    details = f'<p class="{outcome}">{escape(label or "missing")} / {outcome}</p>'
    details += f"<p>Eligible: {escape(eligible)}</p>"
    if profile:
        if profile.summary:
            details += f"<p>{escape(profile.summary.first)} {escape(profile.summary.second)}</p>"
        if run.config.rules_version < 7:
            sources = {"Sources": profile.supporting_post_ids}
        else:
            sources = {
                "Topic sources": profile.topic_post_ids,
                "Assessment sources": profile.supporting_post_ids,
            }
        for heading, ids in sources.items():
            keys = [key for key, post in run.posts.items() if post.post_id in ids]
            details += (
                f"<p><strong>{heading}</strong> {escape(', '.join(keys) or 'none')}</p>"
            )
    if result.unsupported:
        details += f'<p class="mismatch">Unsupported attribution: {escape(", ".join(result.unsupported))}</p>'
    return f"<section>{title}{details}</section>"


def _profiles(runs: list[Run], titles: list[str]) -> str:
    first = runs[0]
    if not first.dataset.scenarios:
        return ""
    index = {case.id: i for i, case in enumerate(first.dataset.cases, 1)}
    parts = [
        "<h2>Channel profiles</h2><p>Eligibility uses distinct supporting posts. Only complete post sets enter the eligibility score. Diagnostic cases are excluded from both correctness scores.</p>"
    ]
    for group in first.dataset.scenarios:
        expected = score_profile(first, group).expected
        links = " ".join(
            f'<a href="#post-{index[key]}">{escape(key)}</a>' for key in group.posts
        )
        parts.append(
            f"<details><summary>{escape(group.id)}</summary>Reference: {escape(group.primary or group.status)}. "
            f"Eligible: {escape(', '.join(sorted(expected)) or 'none')}.<p>{links}</p>"
        )
        parts.append(
            '<div class="split">'
            + "".join(
                _profile(group, run, title)
                for run, title in zip(runs, titles, strict=True)
            )
            + "</div></details>"
        )
    return "".join(parts)


def _answer(run: Run, key: str, title: str) -> str:
    post = run.posts.get(key)
    parts = [f"<h3>{escape(title)}</h3>"]
    if not post:
        parts.append("<p>Missing response</p>")
    elif not post.findings:
        parts.append("<p>No findings</p>")
    else:
        for f in post.findings:
            parts.append(
                f"<p><strong>{escape(f.category_id)} {escape(f.stance or '')}</strong></p>"
            )
            for c in f.evidence:
                parts.append(f'<blockquote dir="auto">{escape(c.quote)}</blockquote>')
            parts.append(f'<p dir="auto">{escape(f.rationale)}</p>')
    return "<section>" + "".join(parts) + "</section>"


def _case(case: Case, row: Row, number: int, runs: list[Run], titles: list[str]) -> str:
    status = "".join(
        f'<b class="{v}">{chr(65 + i)} {v}</b>' for i, v in enumerate(row.outcomes)
    )
    filters = " ".join(row.outcomes) + (" changed" if row.changed else "")
    refs = case.expected or ()
    expected = ", ".join(f"{r.category} {r.stance or ''}" for r in refs)
    if not expected:
        expected = "unlabeled" if case.expected is None else "no findings"
    text = escape(case.text)
    anchors = [re.escape(a) for r in refs for a in r.anchors]
    if anchors:
        fragments = re.split("(" + "|".join(anchors) + ")", case.text)
        text = "".join(
            f"<mark>{escape(v)}</mark>" if i % 2 else escape(v)
            for i, v in enumerate(fragments)
        )
    outputs = "".join(
        _answer(run, case.id, title) for run, title in zip(runs, titles, strict=True)
    )
    return f"""<details class="case" id="post-{number}" data-language="{escape(case.language)}" data-filters="{filters}">
    <summary><code>{escape(case.id)}</code><small>{escape(case.language)}</small>{status}
    <span>{escape(expected)}</span></summary>
    <p>Reference: {escape(expected)}{" (forwarded)" if case.forwarded else ""}</p>
    <div class="source" dir="auto">{text}</div>
    <div class="split">{outputs}</div></details>"""


def render(first: Run, second: Run | None = None) -> str:
    rows = compare(first, second)
    runs = [first, second] if second else [first]
    languages = sorted({case.language for case in first.dataset.cases})
    scores = [score(run) for run in runs]
    metrics = [_metrics(run, data) for run, data in zip(runs, scores, strict=True)]
    titles = [
        f"{chr(65 + i)} / {r.config.model} / batch {r.config.batch_size}"
        for i, r in enumerate(runs)
    ]
    parts = [f"<h1>{escape(first.config.taxonomy.name)}</h1>"]
    parts.append(
        f"<p>{escape(first.dataset_name)} / {len(rows)} posts / taxonomy {escape(first.config.taxonomy.version)}</p>"
    )
    if second:
        paired = first.posts.keys() & second.posts.keys()
        changed = sum(row.labels_changed and row.key in paired for row in rows)
        parts.append(
            f"<p>Labels changed on {changed} of {len(paired)} posts answered by both runs. Agreement alone does not establish accuracy.</p>"
        )
    for i, run in enumerate(runs):
        if run.errors:
            errors = ", ".join(f"{stage}: {code}" for stage, code in run.errors.items())
            parts.append(f'<p class="mismatch">{chr(65 + i)} / {escape(errors)}</p>')
    parts.append(
        _table(
            ["Measure", *titles],
            ([name] + [m[name] for m in metrics] for name in metrics[0]),
        )
    )
    parts.append("""<p class="muted">Micro scores count each distinct label per post. Missing answers lose exact credit and count toward missed labels. Unlabeled posts only affect coverage, diagnostics and agreement.</p>
    <p class="muted">Highlighted excerpts are reference text. Coverage requires the correct finding and every excerpt verbatim. Alternative wording needs review. Valid quotations alone cannot prove the interpretation.</p>
    <details><summary>Categories, languages, stance confusion and usage</summary><div class="split">""")
    parts.extend(
        _breakdown(run, data, languages, title)
        for run, data, title in zip(runs, scores, titles, strict=True)
    )
    parts.append("</div></details>" + _profiles(runs, titles))
    parts.append(
        "<h2>Post review</h2><p>Each cell opens a post from the last run shown. "
        '<span class="match">Match</span> / <span class="mismatch">Mismatch</span> / '
        '<span class="evidence">Evidence issue</span> / Gray for unlabeled / Outline for missing.</p><div id="map">'
    )
    parts.extend(
        f'<a href="#post-{i}" class="{row.outcomes[-1]}" title="{escape(row.key)} / {row.outcomes[-1]}" aria-label="Open {escape(row.key)}"></a>'
        for i, row in enumerate(rows, 1)
    )
    options = "".join(f"<option>{escape(lang)}</option>" for lang in languages)
    changed_option = (
        '<option value="changed">Labels, evidence checks or coverage changed</option>'
        if second
        else ""
    )
    parts.append(f"""</div><form onsubmit="return false"><label>Search posts and answers<input name="query" type="search"></label>
    <label>Language<select name="language"><option value="">All</option>{options}</select></label>
    <label>Outcome<select name="status"><option value="">All</option>{changed_option}
    <option value="mismatch">Mismatch</option><option value="evidence">Evidence issue</option>
    <option value="missing">Missing</option><option value="unlabeled">Unlabeled</option>
    <option value="match">Match</option></select></label><output></output></form>""")
    parts.extend(
        _case(case, row, n, runs, titles)
        for n, (case, row) in enumerate(zip(first.dataset.cases, rows, strict=True), 1)
    )
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    return template.replace("<!-- content -->", "".join(parts))
