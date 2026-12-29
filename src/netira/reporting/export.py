import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from shutil import copy2, rmtree
from tempfile import NamedTemporaryFile, mkdtemp
from uuid import UUID

from netira.ai.adapters import open_client
from netira.ai.errors import ModelError
from netira.analysis import RULES_VERSION
from netira.analysis.pipeline import ClientFactory
from netira.config import Settings
from netira.domain import RunStatus
from netira.storage import BudgetExhaustedError, RunStore

from . import html, markdown
from .comparison import channel_names
from .dataset import Record, build_dataset, report_issue
from .synthesis import (
    Summary,
    claims_shared_stance,
    expression_text,
    has_forwarding_claim,
    load_summary,
)
from .translation import translate


@dataclass(frozen=True)
class ExportResult:
    directory: Path
    files: tuple[Path, ...]
    errors: tuple[str, ...]
    posts: int
    analyzed: int
    citations: int
    review: int
    review_posts: int
    profiles: int
    channels: int
    write_failed: bool
    terminal_blockers: frozenset[str]
    retryable_collection: bool
    archived_directory: Path | None = None
    translation_budget_blocked: bool = False


def _terminal_blockers(
    issues: list[Record], *, telegram_exhausted: bool
) -> frozenset[str]:
    # A pending profile cannot run until every batch in that channel succeeds.
    blocked_channels = {
        i["channel_id"]
        for i in issues
        if i["stage"] == "classification" and i["code"] == "MODEL_CONTEXT_EXCEEDED"
    }
    codes = set()
    for issue in issues:
        code = issue["code"]
        if code == "PROFILE_PENDING" and issue["channel_id"] in blocked_channels:
            continue
        if code not in {"MODEL_CONTEXT_EXCEEDED", "CHANNEL_ID_CHANGED"} and not (
            telegram_exhausted and issue["stage"] == "collection"
        ):
            return frozenset()
        codes.add(code)
    return frozenset(codes)


def _forwarding_text(
    data: Record, evidence_id: str, translations: dict[str, str] | None = None
) -> str:
    ref = data["evidence"][evidence_id]
    channel, source = ref["channel_id"], ref["target_channel_id"]
    pair = next(
        p
        for p in data["forwarding"]
        if p["channel_id"] == channel and p["target_channel_id"] == source
    )
    names = channel_names(data["channels"])
    posts, total = pair["posts"], pair["total"]
    links, mentions = pair["links"], pair["mentions"]
    if translations is None:
        text = f"{names[channel]} forwarded {posts} of its {total} sampled posts from {names[source]}."
        if links or mentions:
            text += f" Of those posts, {links} linked to the source handle and {mentions} mentioned it."
        return text

    text = (
        f"{names[channel]} · {posts}/{total} {translations['posts']} · "
        f"{translations['Forwarded from']} {names[source]}"
    )
    if links or mentions:
        text += (
            f" · {translations['Among these forwards']} · {links} {translations['with links']}"
            f" · {mentions} {translations['with mentions']}"
        )
    return text


def _redistribution_text(
    names: dict[int, str], match: Record, translations: dict[str, str] | None
) -> str:
    relay = names[match["channel_id"]]
    source = names[match["target_channel_id"]]

    def label(text: str) -> str:
        return translations[text] if translations else text

    return (
        f"{relay} #{match['post_id']} · {label('Forwarded from')} {source} · "
        f"{label('Matched text in')} {source} #{match['target_post_id']} · "
        f"{label('Time between posts')} {match['delay_seconds']} s."
    )


def _observations(
    data: Record, summary: Summary, translations: dict[str, str] | None = None
) -> list[Record]:
    findings = {
        key: finding
        for channel in data["channels"]
        for post in channel["posts"]
        for finding in post["findings"]
        for key in finding["evidence_ids"]
    }
    evidence = data["evidence"]
    names = channel_names(data["channels"])
    records = []
    for item in summary.observations:
        ids: dict[str, None] = {}
        for key in item.evidence_ids:
            # The allegation and the author's response can be separate quotes.
            if key in findings:
                ids.update(dict.fromkeys(findings[key]["evidence_ids"]))
            else:
                ids[key] = None
        record = item.model_dump(mode="json")
        record["evidence_ids"] = list(ids)
        if item.kind == "repeated_forwarding":
            record["interpretation"] = _forwarding_text(
                data, item.evidence_ids[0], translations
            )
        elif item.kind == "shared_expression":
            # Older runs stored the model wording, which can contradict the citations
            label = translations["Channels"] if translations else "Channels"
            record["interpretation"] = expression_text(data, item.evidence_ids, label)
        else:
            # A comparison may cite other posts alongside a matched pair.
            facts = []
            forwards = []
            reasons = dict.fromkeys(ids)
            for pair in data.get("redistributions", []):
                cited = ids.keys() & set(pair["evidence_ids"])
                if len({evidence[k]["channel_id"] for k in cited}) != 2:
                    continue
                forward = next(
                    k for k in pair["evidence_ids"] if evidence[k]["kind"] == "forward"
                )
                forwards.append(forward)
                facts.append(_redistribution_text(names, pair, translations))
                if item.kind == "shared_topic":
                    # Explain the same text once, using the source finding.
                    for k in cited:
                        if evidence[k]["channel_id"] == pair["channel_id"]:
                            reasons.pop(k, None)
            compare_stances = item.kind in ("shared_endorsement", "contrasting_stances")
            if (
                facts
                or compare_stances
                or claims_shared_stance(item)
                or has_forwarding_claim(item.interpretation)
            ):
                rationales = dict.fromkeys(
                    (
                        evidence[k]["channel_id"],
                        evidence[k]["post_id"],
                        findings[k]["stance"] if compare_stances else None,
                        findings[k]["rationale"],
                    )
                    for k in reasons
                )
                for channel, post, stance, rationale in rationales:
                    text = translations[rationale] if translations else rationale
                    if stance:
                        label = stance.capitalize()
                        text = (
                            f"{translations[label] if translations else label} · {text}"
                        )
                    if len(rationales) > 1:
                        text = f"{names[channel]} #{post} · {text}"
                    facts.append(text)
                record["evidence_ids"] = [*forwards, *ids]
                record["interpretation"] = " ".join(facts)
        records.append(record)
    return records


def _strings(
    data: Record, summary: Summary | None = None, *, rules_version: int = RULES_VERSION
) -> Iterator[str]:
    yield from html.LABELS
    yield from markdown.LABELS
    yield from data["run"].get("demo", {}).values()
    for category in data["taxonomy"]["categories"]:
        yield category["name"]
    # Cached translation batches depend on the exact field order before rendering.
    for index, item in enumerate(data["observations"]):
        if item["kind"] == "repeated_forwarding":
            continue
        if (
            rules_version >= 8
            and data["evidence"][item["evidence_ids"][0]]["kind"] == "forward"
        ):
            continue
        if rules_version >= 9 and item["kind"] in (
            "shared_expression",
            "shared_endorsement",
            "contrasting_stances",
        ):
            continue
        if summary and rules_version < 9:
            yield summary.observations[index].interpretation
        else:
            yield item["interpretation"]
    for candidate in data["discovery"]:
        if candidate["rationale"]:
            yield candidate["rationale"]
    for ch in data["channels"]:
        profile = ch["profile"]
        if profile:
            if profile["summary"]:
                yield from profile["summary"].values()
            if profile["shortfall_reason"]:
                yield profile["shortfall_reason"]
        for post in ch["posts"]:
            for finding in post["findings"]:
                yield finding["rationale"]
    for item in data["evidence"].values():
        if item.get("translation"):
            yield item["translation"]
        elif item.get("language") == "en":
            yield item["quote"] or item["term"]


def _report_name(path: Path) -> bool:
    if path.suffix not in {".md", ".html"}:
        return False
    if path.stem == "report":
        return True
    prefix, _, language = path.stem.partition(".")
    if prefix != "report" or not language:
        return False
    try:
        return language == Settings.normalize_language(language)
    except ValueError:
        return False


def _previous_files(
    directory: Path, data: Record, destinations: set[Path]
) -> list[Path]:
    dataset = directory / "dataset.json"
    for path in (directory.parent, directory, dataset):
        if path.is_symlink() or path.is_junction():
            raise OSError("Linked export path")
    if not directory.exists():
        return []

    reports = []
    for path in destinations.union(directory.iterdir()):
        if not _report_name(path):
            continue
        if path.is_symlink() or path.is_junction():
            raise OSError("Linked report")
        if path.is_file():
            # A local note such as report.dev.md also matches the language pattern.
            with path.open("rb") as f:
                head = f.read(512)
            if path.suffix == ".md":
                generated = (
                    head.startswith("# Netira · ".encode())
                    and b"[dataset.json](dataset.json)" in head
                )
            else:
                generated = b"<title>Investigation report | Netira</title>" in head
            if generated:
                reports.append(path)
            elif path in destinations:
                raise FileExistsError(
                    f"Refusing to overwrite an unrecognized report at {path}"
                )

    if dataset.exists():
        try:
            previous = json.loads(dataset.read_bytes())
        except ValueError:
            previous = None
        if isinstance(previous, dict) and isinstance(previous.get("run"), dict):
            # Translating the same investigation only changes this counter.
            previous["run"]["llm_requests_used"] = data["run"]["llm_requests_used"]
            if previous == data:
                return []
        reports.append(dataset)
    return reports


def _archive(directory: Path, paths: list[Path]) -> Path:
    archive = Path(mkdtemp(prefix="archive-", dir=directory))
    try:
        for path in paths:
            copy2(path, archive, follow_symlinks=False)
    except OSError:
        rmtree(archive, ignore_errors=True)
        raise
    return archive


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", newline="\n", delete=False
    ) as f:
        tmp = Path(f.name)
        try:
            f.write(text)
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


async def export_run(
    store: RunStore,
    run_id: UUID,
    settings: Settings,
    language: str,
    *,
    client_factory: ClientFactory = open_client,
    offline_translations: dict[str, str] | None = None,
) -> ExportResult:
    language = Settings.normalize_language(language)
    run = store.get_run(run_id)
    if run.status in (RunStatus.RUNNING, RunStatus.INTERRUPTED):
        raise ValueError("Finish the investigation before exporting it")
    directory = settings.data_dir / "runs" / str(run_id)
    files: list[Path] = []
    errors: list[str] = []
    data = build_dataset(store, run_id)
    summary = load_summary(store, run_id, data)
    data["observations"] = _observations(data, summary) if summary else []
    data["synthesis_status"] = summary.status if summary else "failed"
    data["synthesis_reason"] = summary.error_code if summary else "SUMMARY_NOT_SAVED"
    if data["synthesis_status"] == "failed":
        code = data["synthesis_reason"]
        data["issues"].append(report_issue("synthesis", code))
        errors.append(f"Summary unavailable ({code})")
    terminal_blockers = _terminal_blockers(
        data["issues"],
        telegram_exhausted=run.telegram_requests_used >= run.telegram_request_limit,
    )

    stop = next(
        (
            issue["code"]
            for issue in data["issues"]
            if issue["code"] in {"MODEL_QUOTA", "MODEL_CREDENTIALS"}
        ),
        None,
    )
    translated = {}
    translation_budget_blocked = False
    if language != "en" and run.status == RunStatus.FAILED:
        errors.append("Translation unavailable for a failed investigation")
    elif language != "en" and data["run"]["mode"] == "demo_offline":
        saved = offline_translations or {}
        texts = dict.fromkeys(_strings(data))
        if language != "he":
            errors.append("The offline demo supports English and Hebrew only.")
        elif not all(saved.get(text, "").strip() for text in texts):
            errors.append("The offline Hebrew translation is missing or incomplete.")
        else:
            translated = {text: saved[text] for text in texts}
    elif language != "en":
        config = store.analysis.load_config(run_id)
        version = config.rules_version if config else RULES_VERSION
        texts = dict.fromkeys(_strings(data, summary, rules_version=version))
        fields = {f"f{i}": text for i, text in enumerate(texts, 1)}
        try:
            values = await translate(
                store,
                run_id,
                settings,
                client_factory,
                language,
                fields,
                skip_error=stop,
            )
        except BudgetExhaustedError as exc:
            translation_budget_blocked = True
            errors.append(
                f"Translation unavailable for {language} (BUDGET_EXHAUSTED). {exc}"
            )
        except ModelError as exc:
            terminal_blockers = frozenset()
            errors.append(f"Translation unavailable for {language} ({exc.code})")
        else:
            visible = set(_strings(data))
            translated = {
                text: values[key] for key, text in fields.items() if text in visible
            }
        run = store.get_run(run_id)
        data["run"]["llm_requests_used"] = run.llm_requests_used

    if translated and summary:
        localized = _observations(data, summary, translated)
        for item, rendered in zip(data["observations"], localized, strict=True):
            if item["interpretation"] != rendered["interpretation"]:
                translated[item["interpretation"]] = rendered["interpretation"]

    if run.llm_requests_used >= run.llm_request_limit:
        model_issues = [
            issue["code"]
            for issue in data["issues"]
            if issue["stage"] in {"selection", "classification", "profile", "synthesis"}
        ]
        if model_issues and "BUDGET_EXHAUSTED" not in model_issues:
            data["issues"].append(report_issue("model", "BUDGET_EXHAUSTED"))

    write_failed = False
    archive = None

    def write(name: str, render: Callable[[], str]) -> None:
        nonlocal write_failed
        path = directory / name
        try:
            _write(path, render())
        except (OSError, ValueError, KeyError) as exc:
            write_failed = True
            errors.append(f"Could not write {name} ({type(exc).__name__})")
        else:
            files.append(path)

    destinations = {directory / "report.md", directory / "report.html"}
    if translated:
        destinations.update(
            {directory / f"report.{language}.md", directory / f"report.{language}.html"}
        )
    try:
        previous = _previous_files(directory, data, destinations)
        if previous:
            archive = _archive(directory, previous)
            # Retire reports before their relative dataset link can change meaning.
            for path in previous:
                if path.name != "dataset.json":
                    path.unlink()
    except FileExistsError as exc:
        write_failed = True
        errors.append(str(exc))
    except OSError as exc:
        write_failed = True
        errors.append(f"Could not archive previous reports ({type(exc).__name__})")
    else:
        write(
            "dataset.json",
            lambda: (
                json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            ),
        )
    if not write_failed:
        write("report.md", lambda: markdown.render_markdown(data, {}))
        write("report.html", lambda: html.render_html(data, "en", {}))
        if translated:
            write(
                f"report.{language}.md",
                lambda: markdown.render_markdown(data, translated),
            )
            write(
                f"report.{language}.html",
                lambda: html.render_html(data, language, translated),
            )

    channels = data["channels"]
    posts = [p for ch in channels for p in ch["posts"]]
    return ExportResult(
        directory=directory,
        files=tuple(files),
        errors=tuple(errors),
        posts=len(posts),
        analyzed=sum(p["classification_status"] == "analyzed" for p in posts),
        citations=sum(e["kind"] == "finding" for e in data["evidence"].values()),
        review=sum(f["needs_review"] for p in posts for f in p["findings"]),
        review_posts=sum(
            bool(p.get("review_peers")) or any(f["needs_review"] for f in p["findings"])
            for p in posts
        ),
        profiles=sum(ch["profile"] is not None for ch in channels),
        channels=len(channels),
        write_failed=write_failed,
        terminal_blockers=terminal_blockers,
        retryable_collection=run.telegram_requests_used < run.telegram_request_limit
        and any(
            issue["stage"] == "collection" and issue["code"] != "CHANNEL_ID_CHANGED"
            for issue in data["issues"]
        ),
        archived_directory=archive,
        translation_budget_blocked=translation_budget_blocked,
    )
