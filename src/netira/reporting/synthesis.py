import json
import re
from collections import defaultdict
from importlib.resources import files
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID

from pydantic import BaseModel

from netira.ai.agent import Agent
from netira.ai.errors import ModelError
from netira.ai.executor import LLMRequestExecutor
from netira.ai.tools import ToolRegistry
from netira.analysis.evidence import Nonblank
from netira.analysis.terms import normalized
from netira.config import ConfigurationError, Settings
from netira.domain import RunStatus, StepStatus
from netira.storage import BudgetExhaustedError, RunStore
from netira.storage.models import SynthesisRow

from .comparison import channel_names
from .store import digest, reopen_for_synthesis, save_synthesis

if TYPE_CHECKING:
    from netira.analysis.pipeline import ClientFactory

type Kind = Literal[
    "shared_topic",
    "shared_endorsement",
    "contrasting_stances",
    "repeated_forwarding",
    "shared_expression",
]
type Evidence = dict[str, dict[str, Any]]


class Observation(BaseModel, extra="forbid"):
    kind: Kind
    evidence_ids: tuple[str, ...]
    interpretation: Nonblank


class Observations(BaseModel, extra="forbid"):
    observations: tuple[Observation, ...]


class Summary(Observations):
    status: Literal["completed", "skipped", "failed"]
    error_code: str | None = None


def _input_hash(data: dict[str, Any], *, legacy: bool = False) -> str:
    inputs: list[Any] = [
        data["taxonomy"],
        data["evidence"],
        [(c["channel_id"], c["title"], c["profile"]) for c in data["channels"]],
    ]
    if not legacy:
        inputs.extend((data.get("forwarding", []), data.get("redistributions", [])))
    return digest(inputs)


def load_summary(store: RunStore, run_id: UUID, data: dict[str, Any]) -> Summary | None:
    key = _input_hash(data)
    with store._transaction() as session:
        row = session.get(SynthesisRow, run_id)
        if row is None:
            return None
        # A completed run can still export its original summary after a prompt change.
        if row.input_hash != key and (
            row.status != StepStatus.COMPLETED
            or row.input_hash != _input_hash(data, legacy=True)
        ):
            return None
        if row.status != StepStatus.COMPLETED:
            return Summary(
                status="failed",
                error_code=row.error_code or "INTERRUPTED",
                observations=(),
            )
        return Summary.model_validate(
            {
                "status": "skipped" if row.error_code else "completed",
                "error_code": row.error_code,
                "observations": row.observations,
            }
        )


def _eligible(data: dict[str, Any]) -> Evidence:
    channels = {c["channel_id"] for c in data["channels"]}
    findings: dict[str, Evidence] = defaultdict(dict)
    forwards: dict[tuple[int, int], Evidence] = defaultdict(dict)
    terms: dict[str, Evidence] = defaultdict(dict)
    for key, item in data["evidence"].items():
        channel = item["channel_id"]
        if item["post_id"] is None or channel not in channels:
            continue
        if item["kind"] == "finding":
            findings[item["category_id"]][key] = item
        elif item["kind"] == "forward":
            target = item["target_channel_id"]
            if target in channels and channel != target:
                forwards[channel, target][key] = item
        elif item["kind"] == "term":
            terms[normalized(item["term"])][key] = item

    eligible: Evidence = {}
    for group in findings.values():
        if len({r["channel_id"] for r in group.values()}) >= 2:
            eligible.update(group)
    for group in forwards.values():
        if len({r["post_id"] for r in group.values()}) >= 2:
            eligible.update(group)
    for group in terms.values():
        counts: dict[int, set[int]] = defaultdict(set)
        for item in group.values():
            counts[item["channel_id"]].add(item["post_id"])
        recurring = {ch for ch, posts in counts.items() if len(posts) >= 2}
        if len(recurring) >= 2:
            eligible.update(
                (k, r) for k, r in group.items() if r["channel_id"] in recurring
            )
    return eligible


_FORWARDING_CLAIM = re.compile(
    r"\b(?:forward(?:s|ed|ing)|repost(?:s|ed|ing)?|relay(?:s|ed|ing)|reshar(?:es?|ed|ing)|republish(?:es|ed|ing)?)\b"
    r"|\bforward\s+(?:from|of|the|this|that|an?|messages?|posts?)\b"
    r"|\b(?:delay|lag|interval|gap)\s+(?:of\s+)?\d+"
    r"|\b(?:after|within|before)\s+\d+\s*(?:seconds?|minutes?|hours?|s|min|hrs?)\b"
    r"|\b\d+[- ](?:second|minute|hour|day)\s+(?:delay|lag|interval|gap)\b"
    r"|\b\d+\s*(?:seconds?|minutes?|hours?|days?|s|min|hrs?)\s+(?:later|earlier|after|before|apart)\b",
    re.IGNORECASE,
)


def has_forwarding_claim(text: str) -> bool:
    return bool(_FORWARDING_CLAIM.search(text))


_COLLECTIVE_STANCE = re.compile(
    r"\b(?:both|all|they|channels|publishers|posts|outlets)\s+"
    r"(?:(?:both|each|explicitly|openly|strongly)\s+)?"
    r"(?:endorse|reject|support|oppose|dismiss|denounce)(?:d|ed)?\b",
    re.IGNORECASE,
)


def claims_shared_stance(item: Observation) -> bool:
    return item.kind == "shared_topic" and bool(
        _COLLECTIVE_STANCE.search(item.interpretation)
    )


def _evidence_error(item: Observation, supplied: Evidence, mode: str) -> str | None:
    ids = set(item.evidence_ids)
    if len(ids) != len(item.evidence_ids) or not ids or not ids <= supplied.keys():
        return "Use distinct IDs from the supplied evidence."

    refs = [supplied[key] for key in ids]
    kinds = {r["kind"] for r in refs}
    posts: dict[int, set[int]] = defaultdict(set)
    for r in refs:
        posts[r["channel_id"]].add(r["post_id"])

    if item.kind == "repeated_forwarding":
        if (
            kinds != {"forward"}
            or len(posts) != 1
            or len(next(iter(posts.values()))) < 2
            or len({r["target_channel_id"] for r in refs}) != 1
        ):
            return "Use only forward IDs from two distinct posts by one channel to the same target."
        return None
    if len(posts) < 2:
        return "Cite at least two channels."
    if item.kind == "shared_expression":
        if (
            kinds != {"term"}
            or len({normalized(r["term"]) for r in refs}) != 1
            or any(len(p) < 2 for p in posts.values())
        ):
            return "Use only term IDs for one expression in two distinct posts per channel."
        return None
    if has_forwarding_claim(item.interpretation):
        return (
            "Describe only the subject or stance. The report supplies forwarding facts."
        )
    if kinds != {"finding"} or len({r["category_id"] for r in refs}) != 1:
        return "Choose one category_id. Cite only its finding IDs from both channels. Remove all forward and term IDs."
    if claims_shared_stance(item):
        return "Describe the shared topic without assigning a common stance."
    if item.kind == "shared_topic":
        return None
    if mode != "endorsement":
        return "This analysis does not assess stance."
    stances = {r["stance"] for r in refs}
    if item.kind == "shared_endorsement":
        if stances != {"endorsement"}:
            return "Cite only endorsements."
    elif stances != {"endorsement", "rejection"}:
        return "Cite both endorsement and rejection, without other stances."
    return None


def expression_text(
    data: dict[str, Any], ids: tuple[str, ...], label: str = "Channels"
) -> str:
    evidence = data["evidence"]
    term = evidence[ids[0]]["term"]
    cited = {evidence[key]["channel_id"] for key in ids}
    titles = channel_names(data["channels"])
    names = [name for cid, name in titles.items() if cid in cited]
    return f'"{term}" · {label} · {", ".join(names)}'


def _prompt(data: dict[str, Any], supplied: Evidence) -> str:
    profiles = []
    for channel in data["channels"]:
        profile = channel["profile"] or {}
        profiles.append(
            {
                "channel_id": channel["channel_id"],
                "title": channel["title"],
                "primary_category": profile.get("primary_category"),
                "summary": profile.get("summary"),
            }
        )
    # Keep one copy of each excerpt, even when it supports several comparisons.
    keys = (
        "kind",
        "channel_id",
        "post_id",
        "category_id",
        "stance",
        "method",
        "target_channel_id",
        "term",
        "quote",
        "translation",
    )
    evidence = {
        key: {k: item[k] for k in keys if item.get(k) is not None}
        for key, item in supplied.items()
    }
    return json.dumps(
        {
            "taxonomy": data["taxonomy"],
            "profiles": profiles,
            "evidence": evidence,
            "forwarding": [
                {k: v for k, v in pair.items() if k != "evidence_ids"}
                for pair in data.get("forwarding", [])
                if pair["posts"] >= 2
            ],
            "redistributions": [
                {
                    k: v
                    for k, v in match.items()
                    if k not in ("evidence_ids", "delay_seconds")
                }
                for match in data.get("redistributions", [])
                if any(
                    evidence.get(k, {}).get("kind") == "finding"
                    for k in match["evidence_ids"]
                )
            ],
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


async def ensure_summary(
    store: RunStore,
    run_id: UUID,
    settings: Settings,
    client_factory: "ClientFactory",
    data: dict[str, Any],
) -> Summary:
    """Reuse completed analysis when a summary is missing or its evidence changed."""
    cached = load_summary(store, run_id, data)
    if cached is not None:
        return cached
    config = store.analysis.load_config(run_id)
    if config is None:
        raise ConfigurationError("Collection-only run. Start a new run for analysis.")
    if _eligible(data):
        config.check_resume(settings, None)

    reopen_for_synthesis(store, run_id, _input_hash(data))
    try:
        result = await synthesize(store, run_id, settings, client_factory, data)
        store.finish_run(run_id)
        return result
    except BaseException:
        if store.get_run(run_id).status == RunStatus.RUNNING:
            store.finish_run(run_id, RunStatus.INTERRUPTED)
        raise


async def synthesize(
    store: RunStore,
    run_id: UUID,
    settings: Settings,
    client_factory: "ClientFactory",
    data: dict[str, Any],
    skip_error: str | None = None,
) -> Summary:
    cached = load_summary(store, run_id, data)
    if cached and (
        cached.status != "failed" or cached.error_code == "MODEL_CONTEXT_EXCEEDED"
    ):
        return cached
    key = _input_hash(data)
    supplied = _eligible(data)
    if not supplied:
        save_synthesis(
            store,
            run_id,
            key,
            StepStatus.COMPLETED,
            error_code="NO_ELIGIBLE_EVIDENCE",
            observations=[],
        )
        return Summary(
            status="skipped", error_code="NO_ELIGIBLE_EVIDENCE", observations=()
        )

    def validate(out: Observations) -> bool | str:
        errors = []
        for i, item in enumerate(out.observations, 1):
            if error := _evidence_error(
                item, supplied, data["taxonomy"]["analysis_mode"]
            ):
                errors.append(f"Observation {i} ({item.kind}): {error}")
        if errors:
            return "Return the full corrected list. " + " ".join(errors)
        return True

    save_synthesis(store, run_id, key, StepStatus.PENDING)
    executor = LLMRequestExecutor(store, timeout_seconds=settings.llm_timeout_seconds)
    agent = Agent(executor, tool_round_limit=settings.llm_tool_round_limit)
    instructions = files("netira.reporting") / "prompts" / "synthesis.md"
    try:
        if skip_error:
            raise ModelError(skip_error)
        executor.require_budget(run_id)
        async with client_factory(settings) as client:
            response = await agent.run(
                client,
                instructions=instructions.read_text(encoding="utf-8"),
                prompt=_prompt(data, supplied),
                tools=ToolRegistry(run_id),
                output_type=Observations,
                validate=validate,
            )
    except ConfigurationError:
        reason = "MODEL_CREDENTIALS"
    except BudgetExhaustedError:
        reason = "BUDGET_EXHAUSTED"
    except ModelError as error:
        reason = error.code
    else:
        for item in response.observations:
            if item.kind == "shared_expression":
                item.interpretation = expression_text(data, item.evidence_ids)
        bindings = {
            k: supplied[k] for item in response.observations for k in item.evidence_ids
        }
        save_synthesis(
            store,
            run_id,
            key,
            StepStatus.COMPLETED,
            observations=response.model_dump(mode="json")["observations"],
            bindings=bindings,
        )
        return Summary(status="completed", observations=response.observations)
    save_synthesis(store, run_id, key, StepStatus.FAILED, error_code=reason)
    return Summary(status="failed", error_code=reason, observations=())
