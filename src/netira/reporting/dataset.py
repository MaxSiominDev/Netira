from collections import defaultdict
from dataclasses import asdict
from typing import Any
from uuid import UUID

from pydantic import TypeAdapter

from netira.analysis.classification import Finding
from netira.analysis.config import DemoMode
from netira.analysis.profile import ChannelProfile, RecurringTerm
from netira.analysis.selection import Resolution, Selection, resolutions
from netira.analysis.summary import topic_excerpts
from netira.analysis.terms import TermIndex, normalized
from netira.domain import ChannelSnapshot, StepStatus
from netira.domain.candidate import is_handle
from netira.extraction import extract_candidates
from netira.metrics import calculate_metrics, post_has_text
from netira.storage import RunStore

from .comparison import compare_posts, forwarding_counts

type Record = dict[str, Any]


def report_issue(
    stage: str, code: str, channel_id: int | None = None, post_id: int | None = None
) -> Record:
    return {"stage": stage, "code": code, "channel_id": channel_id, "post_id": post_id}


class _Evidence:
    def __init__(
        self,
        snapshots: list[ChannelSnapshot],
        resolved: dict[str, Resolution],
        *,
        rules_version: int,
    ) -> None:
        self.items: dict[str, Record] = {}
        self.handles: dict[str, int | None] = {}
        for channel in snapshots:
            if channel.username:
                handle = channel.username.removeprefix("@").lower()
                # A handle can change hands between snapshots. Neither channel
                # has a reliable public message URL in that case
                link = resolved.get(handle)
                changed = (
                    link is not None
                    and link.step.resolved_channel_id is not None
                    and link.step.resolved_channel_id != channel.channel_id
                )
                if rules_version >= 9 and (handle in self.handles or changed):
                    self.handles[handle] = None
                else:
                    self.handles[handle] = channel.channel_id

    def add(
        self,
        channel: ChannelSnapshot,
        kind: str,
        post_id: int | None,
        message_id: int | None,
        field: str,
        answer_index: int | None = None,
        *,
        quote: str | None = None,
        language: str | None = None,
        translation: str | None = None,
        **details: Any,
    ) -> str:
        key = f"E{len(self.items) + 1}"
        handle = (channel.username or "").removeprefix("@")
        url = (
            f"https://t.me/{handle}/{message_id}"
            if message_id
            and is_handle(handle)
            and self.handles.get(handle.lower()) is not None
            else None
        )
        self.items[key] = dict(
            channel_id=channel.channel_id,
            kind=kind,
            post_id=post_id,
            message_id=message_id,
            field=field,
            answer_index=answer_index,
            url=url,
            quote=quote,
            language=language,
            translation=translation,
            **details,
        )
        return key

    def cite(
        self,
        channel: ChannelSnapshot,
        kind: str,
        post_id: int,
        source_id: str,
        **details: Any,
    ) -> str:
        message, field, *index = source_id.split(":")
        return self.add(
            channel,
            kind,
            post_id,
            int(message),
            field,
            int(index[0]) if index else None,
            **details,
        )

    def finding(
        self,
        channel: ChannelSnapshot,
        post_id: int,
        finding: Finding,
        flagged: set[str],
    ) -> Record:
        details = finding.model_dump(exclude={"evidence"})
        ids = [
            self.cite(
                channel,
                "finding",
                post_id,
                citation.source_id,
                **details,
                quote=citation.quote,
                language=citation.language,
                translation=citation.translation,
            )
            for citation in finding.evidence
        ]
        return dict(
            **details,
            evidence_ids=ids,
            needs_review=finding.category_id in flagged or finding.stance == "unclear",
        )


def _terms(
    channel: ChannelSnapshot,
    terms: dict[str, RecurringTerm],
    evidence: _Evidence,
    *,
    rules_version: int,
) -> dict[str, list[str]]:
    posts = {p.first_message_id: p for p in channel.posts if post_has_text(p)}
    if not posts or not terms:
        return {}
    # Rebuild citations with the rules used to compute the saved term counts.
    index = TermIndex(tuple(posts.values()), rules_version=rules_version)
    result = {}
    for key, term in terms.items():
        matches = index.matching_sources(term.term)
        if len(matches) < 2:
            continue
        ids = []
        for pid, source in matches.items():
            ids.append(
                evidence.cite(
                    channel,
                    "term",
                    pid,
                    source.source_id,
                    term=term.term,
                    method=term.method,
                    language=term.language,
                    translation=term.translation,
                )
            )
        result[key] = ids
    return result


def _channel(
    store: RunStore,
    run_id: UUID,
    snapshot: ChannelSnapshot,
    profile: ChannelProfile | None,
    flagged: set[str],
    evidence: _Evidence,
    issues: list[Record],
) -> Record:
    cid = snapshot.channel_id
    batches = store.analysis.load_batches(run_id, cid)
    classified = {p.post_id: p for b in batches if b.result for p in b.result.posts}
    failed = {
        pid: b.error_code for b in batches if b.error_code for pid in b.pending_ids
    }
    if not profile:
        code = store.analysis.profile_error(run_id, cid)
        issues.append(report_issue("profile", code or "PROFILE_PENDING", cid))

    support: list[str] = []
    posts = []
    for post in snapshot.posts:
        pid = post.first_message_id
        findings = []
        if pid in classified:
            status = "analyzed"
            for finding in classified[pid].findings:
                item = evidence.finding(snapshot, pid, finding, flagged)
                findings.append(item)
                if (
                    profile
                    and pid in profile.supporting_post_ids
                    and (
                        profile.classification_status != "classified"
                        or (
                            profile.primary_category == finding.category_id
                            and finding.stance in (None, "endorsement")
                        )
                    )
                ):
                    support.extend(item["evidence_ids"])
        elif not post_has_text(post):
            status = "textless"
        else:
            status = "failed" if pid in failed else "pending"
            issues.append(
                report_issue(
                    "classification", failed.get(pid, "BATCH_PENDING"), cid, pid
                )
            )
        raw = asdict(post)
        # Keep older exports stable when the forward header was never collected
        for message in raw["messages"]:
            for key in ("forward_message_id", "forward_published_at"):
                if message[key] is None:
                    del message[key]
        posts.append(
            dict(
                **raw,
                post_id=pid,
                classification_status=status,
                findings=findings,
            )
        )
    return {
        "channel_id": cid,
        "username": snapshot.username,
        "title": snapshot.title,
        "description": snapshot.description,
        "subscribers": snapshot.subscribers,
        "observed_at": snapshot.observed_at,
        "metrics": asdict(calculate_metrics(snapshot)),
        "profile": profile.model_dump(mode="json", exclude={"serious_findings"})
        if profile
        else None,
        "supporting_evidence_ids": support,
        "posts": posts,
    }


def _network(
    snapshots: list[ChannelSnapshot],
    selection: Selection | None,
    resolved: dict[str, Resolution],
    evidence: _Evidence,
    issues: list[Record],
    *,
    rules_version: int,
) -> tuple[list[Record], list[Record]]:
    choices = {c.candidate_id: c for c in selection.choices} if selection else {}
    discovery = []
    edges = []
    for snapshot in snapshots:
        candidates = extract_candidates(snapshot, rules_version=rules_version)
        for i, candidate in enumerate(candidates, 1):
            target = candidate.target
            key = f"c{i}"
            link = resolved.get(target)
            numeric = target.startswith("id:")
            target_id = int(target[3:]) if numeric else evidence.handles.get(target)
            if link and not numeric:
                target_id = (
                    link.step.resolved_channel_id
                    if link.step.status == StepStatus.COMPLETED
                    else None
                )
            refs: dict[str, list[str]] = defaultdict(list)
            ids = {}
            for n, ref in enumerate(candidate.references, 1):
                field = "message_text" if ref.origin == "message" else ref.origin
                eid = evidence.add(
                    snapshot,
                    ref.kind,
                    ref.post_id,
                    ref.message_id,
                    "forward_channel_id" if ref.kind == "forward" else field,
                    ref.answer_index,
                    quote=ref.excerpt,
                    target=target,
                    target_channel_id=target_id,
                    value=ref.value,
                )
                ids[f"{key}:r{n}"] = eid
                refs[ref.kind].append(eid)
            for kind, citations in refs.items():
                edges.append(
                    {
                        "channel_id": snapshot.channel_id,
                        "target": target,
                        "target_channel_id": target_id,
                        "kind": kind,
                        "evidence_ids": citations,
                        "verified": numeric,
                    }
                )
            if snapshot is not snapshots[0]:
                continue
            choice = choices.get(key)
            if choice and choice.target != target:
                raise ValueError(
                    "Saved candidate order differs from the collected evidence"
                )
            if link and link.outcome in ("conflict", "pending", "unavailable"):
                issues.append(
                    report_issue(
                        "collection",
                        link.step.error_code or "COLLECTION_PENDING",
                        link.step.resolved_channel_id,
                    )
                )
            discovery.append(
                {
                    "candidate_id": key,
                    "target": target,
                    "selected": choice is not None,
                    "inspected": bool(selection and key in selection.inspected_ids),
                    "rationale": choice.rationale if choice else None,
                    "evidence_ids": [ids[k] for k in choice.evidence] if choice else [],
                    "reference_ids": list(ids.values()),
                    "identity": link.identity if link else None,
                    "outcome": link.outcome if link else None,
                    "error_code": link.step.error_code if link else None,
                    "resolved_channel_id": link.step.resolved_channel_id
                    if link
                    else None,
                }
            )
    return discovery, edges


def _label_demo(data: Record, mode: DemoMode) -> None:
    offline = mode == "demo_offline"
    data["run"]["mode"] = mode
    data["run"]["demo"] = {
        "mode": "Offline demo" if offline else "Live model demo",
        "source": "Saved Telegram sample",
        "selection": "Fixed channel selection",
        "analysis": "Scripted analysis" if offline else "Live analysis",
    }
    for item in data["evidence"].values():
        item["url"] = None


def build_dataset(store: RunStore, run_id: UUID) -> Record:
    run = store.get_run(run_id)
    config = store.analysis.load_config(run_id)
    steps = store.list_steps(run_id)
    seed = store.get_step(run.seed_step_id)
    if not config or seed.status != StepStatus.COMPLETED:
        raise ValueError("A collected seed and analysis settings are required")
    resolved = {r.step.target: r for r in resolutions(steps)}
    snapshots = [
        store.load_channel_snapshot(run_id, step.resolved_channel_id)
        for step in steps
        if step.resolved_channel_id is not None
        and (step.id == seed.id or resolved[step.target].outcome == "included")
    ]
    issues: list[Record] = []
    selection = store.analysis.load_selection(run_id, include_progress=True)
    error = store.analysis.selection_error(run_id)
    if error or selection is None:
        issues.append(
            report_issue(
                "selection", error or "SELECTION_PENDING", seed.resolved_channel_id
            )
        )
    flagged = {cat.id for cat in config.taxonomy.categories if cat.flag_for_review}
    evidence = _Evidence(snapshots, resolved, rules_version=config.rules_version)
    channels = []
    terms: dict[str, RecurringTerm] = {}
    local_terms: dict[int, dict[str, RecurringTerm]] = {}
    for snapshot in snapshots:
        profile = store.analysis.load_profile(run_id, snapshot.channel_id)
        if profile:
            local = {normalized(term.term): term for term in profile.terms}
            if config.rules_version >= 9:
                local_terms[snapshot.channel_id] = local
            for key, term in local.items():
                # Matching the same spelling elsewhere does not establish
                # that channel's language or the meaning of the expression
                if key not in terms:
                    terms[key] = (
                        term.model_copy(update={"language": "und", "translation": None})
                        if config.rules_version >= 9
                        else term
                    )
        channels.append(
            _channel(store, run_id, snapshot, profile, flagged, evidence, issues)
        )

    discovery, edges = _network(
        snapshots,
        selection,
        resolved,
        evidence,
        issues,
        rules_version=config.rules_version,
    )
    for channel, snapshot in zip(channels, snapshots, strict=True):
        vocabulary = terms | local_terms.get(snapshot.channel_id, {})
        matches = _terms(
            snapshot, vocabulary, evidence, rules_version=config.rules_version
        )
        if channel["profile"]:
            for term in channel["profile"]["terms"]:
                term["evidence_ids"] = matches.get(normalized(term["term"]), [])

    # Append topic excerpts last to keep existing evidence IDs stable in saved demos.
    for channel, snapshot in zip(channels, snapshots, strict=True):
        profile_data = channel["profile"]
        if config.rules_version < 7:
            if not profile_data:
                continue
            # The saved synthesis hash includes the original profile and evidence
            profile_data.pop("topic_post_ids")
            if any(post["findings"] for post in channel["posts"]):
                continue
            topic_ids = profile_data["supporting_post_ids"]
            citations = channel["supporting_evidence_ids"]
        else:
            topic_ids = profile_data["topic_post_ids"] if profile_data else []
            citations = channel["topic_evidence_ids"] = []
        if not topic_ids:
            continue
        passages = topic_excerpts(snapshot.posts, rules_version=config.rules_version)
        for pid in topic_ids:
            excerpt = passages[pid]
            citations.append(
                evidence.cite(
                    snapshot, "topic", pid, excerpt.source_id, quote=excerpt.text
                )
            )

    data: Record = TypeAdapter(dict[str, Any]).dump_python(
        {
            "schema_version": "1.0",
            "run": dict(**asdict(run), mode="live", model=config.model),
            "taxonomy": config.taxonomy.model_dump(mode="json"),
            "channels": channels,
            "discovery": discovery,
            "relationships": edges,
            "forwarding": forwarding_counts(channels, evidence.items),
            "redistributions": compare_posts(
                snapshots, channels, evidence.items, rules_version=config.rules_version
            ),
            "evidence": evidence.items,
            "issues": issues,
        },
        mode="json",
    )
    if config.demo_mode is not None:
        _label_demo(data, config.demo_mode)
    return data
