import re
from collections.abc import Iterable
from datetime import UTC, datetime
from html import escape

from .comparison import channel_names
from .dataset import Record

SECTIONS = (
    "Executive Summary",
    "Channel Network",
    "Cross-Channel Findings",
    "Channel Profiles",
    "Human Review",
    "Evidence and Limitations",
)
KINDS = {
    "shared_topic": "Shared topic",
    "shared_endorsement": "Shared endorsement",
    "contrasting_stances": "Contrasting stances",
    "repeated_forwarding": "Repeated forwarding",
    "shared_expression": "Shared expression",
}
TWO_POSTS = "Check both cited posts. Excluding either would put this category below the two-post minimum."
SINGLE = "Only one channel was collected, so no comparison is available."
EMPTY = "No cross-channel observations were selected."
SKIPPED = "The sample does not meet the evidence thresholds for comparison."
LIMITS = "Only sampled text was analyzed. A forward does not establish endorsement or coordination. A handle may have changed owners."
VOCABULARY = "Recurring terms describe the sample. Their presence alone does not establish a narrative."
OVERLAP = "A forwarded post can also contain a link or mention. Counts by type overlap."
SOURCES = "Relationship citations show examples. The dataset contains the full evidence index."
LABELS = (
    *SECTIONS,
    *KINDS.values(),
    TWO_POSTS,
    SINGLE,
    EMPTY,
    SKIPPED,
    LIMITS,
    VOCABULARY,
    OVERLAP,
    SOURCES,
    "Forwarded from",
    "One circulating text",
    "Matched text in",
    "Time between posts",
    "Forwarding alone does not establish endorsement.",
    "Among these forwards",
    "with links",
    "with mentions",
    "Observation period",
    "Published",
    "Collected",
    "No posts collected.",
    "Analyzed posts",
    "Posts for review",
    "Flagged findings",
    "Identical text with different categories",
    "No findings",
    "Seed",
    "Coverage",
    "Analyzed",
    "posts",
    "channel",
    "channels",
    "Post",
    "Message",
    "No selected channels.",
    "No flagged findings.",
    "Summary unavailable",
    "Profile unavailable",
    "Incomplete coverage",
    "Unverified handle",
    "Views available",
    "Forwarded posts",
    "Translation",
    "Seed description",
    "Posts per day",
    "Mean views",
    "Median views",
    "Assessment",
    "Channel",
    "Subscribers",
    "Recurring terms",
    "Matching posts",
    "Endorsing posts",
    "Normalized term",
    "Whole term",
    "Literal",
    "Insufficient evidence",
    "Unrelated",
    "Unknown",
    "Forwards per 1,000 views",
)


def _plain(value: str) -> str:
    text = escape(" ".join(value.splitlines()), quote=False)
    return re.sub(r"([\\`*_{}\[\]<>|~#!])", r"\\\1", text)


def _timestamp(value: str) -> str:
    return (
        datetime.fromisoformat(value).astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    )


def _date_range(dates: Iterable[str]) -> str:
    days = sorted(set(dates))
    return (days[0] if len(days) == 1 else f"{days[0]} / {days[-1]}") + " UTC"


def _number(value: float | None) -> str:
    if value is None:
        return "?"
    if 0 < value < 0.01:
        return "<0.01"
    return f"{value:.2f}".rstrip("0").rstrip(".")


class _Report:
    def __init__(self, data: Record, translations: dict[str, str]):
        self.data = data
        self.translations = translations
        self.cited: dict[str, None] = {}
        self.titles = {c["channel_id"]: _plain(c["title"]) for c in data["channels"]}
        self.names = {
            cid: _plain(name) for cid, name in channel_names(data["channels"]).items()
        }
        self.selection_refs = {
            key
            for lead in data["discovery"]
            if lead["selected"]
            for key in lead["evidence_ids"]
        }
        self.messages = {
            (c["channel_id"], m["message_id"]): m
            for c in data["channels"]
            for p in c["posts"]
            for m in p["messages"]
        }
        self.categories = {
            c["id"]: self.t(c["name"]) for c in data["taxonomy"]["categories"]
        }

    def t(self, text: str) -> str:
        return _plain(self.translations.get(text, text))

    def refs(self, ids: Iterable[str]) -> str:
        keys = dict.fromkeys(ids)
        self.cited.update(keys)
        return " ".join(f"[{key}](#{key.lower()})" for key in keys)

    def observation_refs(self, item: Record) -> str:
        ids = item["evidence_ids"]
        if item["kind"] not in ("shared_expression", "repeated_forwarding"):
            return self.refs(ids)
        examples: dict[int, dict[int, str]] = {}
        for key in ids:
            ref = self.data["evidence"][key]
            posts = examples.setdefault(ref["channel_id"], {})
            if len(posts) < 2:
                posts.setdefault(ref["post_id"], key)
        return self.refs(key for posts in examples.values() for key in posts.values())

    def published(self, channels: Iterable[Record]) -> str:
        dates = [
            message["published_at"][:10]
            for ch in channels
            for post in ch["posts"]
            for message in post["messages"]
        ]
        if not dates:
            return self.t("No posts collected.")
        return f"{self.t('Published')} · {_date_range(dates)}"

    def overview(self) -> Iterable[str]:
        run = self.data["run"]
        channels = self.data["channels"]
        collected = _date_range(c["metrics"]["observation_end"] for c in channels)
        total = sum(len(c["posts"]) for c in channels)
        analyzed = sum(
            p["classification_status"] == "analyzed"
            for c in channels
            for p in c["posts"]
        )
        yield f"# Netira · {_plain(run['seed'])}"
        demo = run.get("demo")
        mode = demo["mode"] if demo else run["mode"].title()
        yield f"{self.t(mode)} · {self.t(run['status'].title())} · {self.t('Collected')} · {collected} · [dataset.json](dataset.json)"
        if demo:
            yield " · ".join(
                self.t(demo[k]) for k in ("source", "selection", "analysis")
            )
        source = channels[0]
        identity = [self.t("Channel"), self.titles[source["channel_id"]]]
        username = (source["username"] or "").lstrip("@")
        if username and username.lower() != run["seed"].lstrip("@").lower():
            identity.append("@" + _plain(username))
        identity.append(f"ID {source['channel_id']}")
        yield " · ".join(identity)
        unit = self.t("channel" if len(channels) == 1 else "channels")
        ratio = f"{analyzed}/{total}" if total else "0"
        coverage = (
            f"{self.t('Analyzed posts')} {ratio}"
            if demo and self.translations
            else f"{ratio} {self.t('posts')} {self.t('Analyzed').lower()}"
        )
        yield f"**{self.t('Coverage')}** · {len(channels)} {unit} · {coverage}"
        yield self.published(channels)
        if self.data["issues"]:
            codes = dict.fromkeys(i["code"] for i in self.data["issues"])
            yield f"**{self.t('Incomplete coverage')}** · " + ", ".join(
                map(_plain, codes)
            )
        yield "## " + self.t(SECTIONS[0])
        forwarding = self.data.get("forwarding", [])
        observations = self.data["observations"]
        if len(channels) == 1:
            yield from self.assessment(channels[0])
        elif forwarding and (forwarding[0]["posts"] >= 2 or not observations):
            lead = forwarding[0]
            share = _number(100 * lead["posts"] / lead["total"])
            yield (
                f"**{self.names[lead['channel_id']]}** · {lead['posts']}/{lead['total']} "
                f"{self.t('posts')} ({share}%) · {self.t('Forwarded from')} "
                f"{self.names[lead['target_channel_id']]} {self.refs(lead['evidence_ids'][:2])}"
            )
            yield from self.redistribution(lead)
            yield self.t("Forwarding alone does not establish endorsement.")
        elif observations:
            first = observations[0]
            yield (self.t(first["interpretation"]) + " " + self.observation_refs(first))
        else:
            reason = {
                "failed": "Summary unavailable",
                "skipped": SKIPPED,
                "completed": EMPTY,
            }
            yield self.t(reason[self.data["synthesis_status"]])

    def redistribution(self, lead: Record) -> Iterable[str]:
        pair = max(
            (
                item
                for item in self.data.get("redistributions", [])
                if item["channel_id"] == lead["channel_id"]
                and item["target_channel_id"] == lead["target_channel_id"]
            ),
            key=lambda item: len(item["shared_categories"]),
            default=None,
        )
        if pair and pair["shared_categories"]:
            labels = [self.categories[k] for k in pair["shared_categories"]]
            yield (
                f"**{self.t('One circulating text')}** · "
                f"{self.names[pair['channel_id']]} #{pair['post_id']} · "
                f"{self.t('Matched text in')} {self.names[pair['target_channel_id']]} #{pair['target_post_id']} · "
                f"{self.t('Time between posts')} {pair['delay_seconds']} s · "
                f"{', '.join(labels)} "
                f"{self.refs(pair['evidence_ids'])}"
            )

    def network(self) -> Iterable[str]:
        yield "## " + self.t(SECTIONS[1])
        selected = [c for c in self.data["discovery"] if c["selected"]]
        if len(self.data["channels"]) == 1:
            yield self.t(SINGLE)
        elif not selected:
            yield self.t("No selected channels.")
        for choice in selected:
            target = _plain(choice["target"])
            channel = self.titles.get(choice["resolved_channel_id"])
            if channel:
                target = f"{channel} ({target})"
            status = self.t((choice["outcome"] or "pending").title())
            note = (
                self.t("Unverified handle")
                if choice["identity"] == "unverified"
                else ""
            )
            error = _plain(choice["error_code"] or "")
            details = [
                status,
                error,
                note,
                self.t(choice["rationale"]),
                self.refs(choice["evidence_ids"]),
            ]
            yield f"- {_plain(choice['candidate_id'])} · **{target}** · " + " · ".join(
                filter(None, details)
            )
        targets = {c["target"] for c in selected}
        pairs = {
            (p["channel_id"], p["target_channel_id"]): p
            for p in self.data.get("forwarding", [])
        }
        if any(pair["links"] or pair["mentions"] for pair in pairs.values()):
            yield self.t(OVERLAP)
        if selected:
            yield self.t(SOURCES) + " [dataset.json](dataset.json)"
        for edge in self.data["relationships"]:
            target_id = edge["target_channel_id"]
            if target_id not in self.names and edge["target"] not in targets:
                continue
            target = self.names.get(target_id, _plain(edge["target"]))
            by_post: dict[int | None, str] = {}
            for key in edge["evidence_ids"]:
                by_post.setdefault(self.data["evidence"][key]["post_id"], key)
            description = by_post.pop(None, None)
            examples = list(by_post.values())[:2]
            kind = self.t(edge["kind"].title())
            if by_post:
                kind += f" × {len(by_post)}"
            if description:
                kind += " · " + self.t("Description")
                examples.append(description)
            note = "" if edge["verified"] else " · " + self.t("Unverified handle")
            pair = pairs.get((edge["channel_id"], target_id))
            if (
                edge["kind"] == "forward"
                and pair
                and (pair["links"] or pair["mentions"])
            ):
                note += (
                    f" · {self.t('Among these forwards')} · {pair['links']} {self.t('with links')}"
                    f" · {pair['mentions']} {self.t('with mentions')}"
                )
                examples = pair["evidence_ids"]
            yield f"- {self.names[edge['channel_id']]} → {target} · {kind}{note} {self.refs(examples)}"

    def observations(self) -> Iterable[str]:
        yield "## " + self.t(SECTIONS[2])
        if not self.data["observations"]:
            yield self.t(
                "Summary unavailable"
                if self.data["synthesis_status"] == "failed"
                else EMPTY
            )
        for item in self.data["observations"]:
            yield f"- **{self.t(KINDS[item['kind']])}** · {self.t(item['interpretation'])} {self.observation_refs(item)}"

    def assessment(self, ch: Record) -> Iterable[str]:
        profile = ch["profile"]
        if not profile:
            yield self.t("Profile unavailable")
            return
        category = self.categories.get(
            profile["primary_category"],
            self.t(profile["classification_status"].replace("_", " ").capitalize()),
        )
        status = profile["classification_status"]
        if status == "unrelated":
            category = f"{_plain(self.data['taxonomy']['name'])} · {category}"
        ids = ch["supporting_evidence_ids"]
        topics = ch.get("topic_evidence_ids", [])
        if ids and self.data["evidence"][ids[0]]["kind"] == "topic":
            topics, ids = ids, []
        yield f"**{category}** {self.refs(ids)}" if ids else f"**{category}**"
        if status in ("classified", "unrelated") and profile["posts_analyzed"]:
            narratives = profile["narratives"]
            if status == "classified":
                total = len(
                    narratives[profile["primary_category"]]["qualifying_post_ids"]
                )
            else:
                total = len(
                    {
                        pid
                        for stats in narratives.values()
                        for pid in stats["qualifying_post_ids"]
                    }
                )
            endorsement = self.data["taxonomy"]["analysis_mode"] == "endorsement"
            label = self.t("Endorsing posts" if endorsement else "Matching posts")
            support = f"{label} · {total}/{profile['posts_analyzed']}"
            if status == "unrelated":
                support += f" · [dataset.json · {ch['channel_id']}](dataset.json)"
            elif total == 2:
                support += " · " + self.t(TWO_POSTS)
            yield support
        if summary := profile["summary"]:
            first = self.t(summary["first"])
            if topics:
                first += " " + self.refs(topics)
            yield first + " " + self.t(summary["second"])

    def profiles(self) -> Iterable[str]:
        yield "## " + self.t(SECTIONS[3])
        headings = (
            "Channel",
            "Subscribers",
            "Posts per day",
            "Views available",
            "Mean views",
            "Median views",
            "Forwarded posts",
            "Forwards per 1,000 views",
        )
        rows = [" | ".join(map(self.t, headings)), " | ".join(["---"] * len(headings))]
        for ch in self.data["channels"]:
            m = ch["metrics"]
            total = m["posts_collected"]
            rows.append(
                " | ".join(
                    [
                        self.names[ch["channel_id"]],
                        _number(ch["subscribers"]),
                        _number(m["average_posts_per_day"]),
                        f"{m['posts_with_known_views']}/{total}" if total else "?",
                        _number(m["mean_views"]),
                        _number(m["median_views"]),
                        f"{m['forwarded_posts']}/{total}" if total else "?",
                        _number(m["forwards_per_1000_views"]),
                    ]
                )
            )
        yield "\n".join(rows)
        if any(
            ch["profile"] and ch["profile"]["terms"] for ch in self.data["channels"]
        ):
            yield self.t(VOCABULARY)
        for ch in self.data["channels"]:
            yield "### " + self.names[ch["channel_id"]]
            metrics = ch["metrics"]
            if not ch["posts"]:
                yield (
                    f"{self.t('No posts collected.')} · {self.t('Collected')} · "
                    f"{metrics['observation_end']} UTC · [dataset.json · {ch['channel_id']}](dataset.json)"
                )
                continue
            end = metrics["observation_end"]
            if metrics["observation_days"]:
                period = _date_range([metrics["observation_start"], end])
            else:
                period = f"{self.t('Unknown')} · {self.t('Collected')} · {end} UTC"
            analyzed = sum(
                p["classification_status"] == "analyzed" for p in ch["posts"]
            )
            yield (
                f"{self.published([ch])} · "
                f"{self.t('Observation period')} · {period} · "
                f"{self.t('Analyzed posts')} {analyzed}/{len(ch['posts'])} · "
                f"[dataset.json · {ch['channel_id']}](dataset.json)"
            )
            if len(self.data["channels"]) > 1:
                yield from self.assessment(ch)
            profile = ch["profile"]
            if not profile:
                continue
            for term in profile["terms"]:
                original = _plain(term["term"])
                label = self.translation(term)
                method = self.t(term["method"].replace("_", " ").capitalize())
                yield f"- {original}{label} · {term['count']}/{profile['posts_analyzed']} ({method}) {self.refs(term['evidence_ids'][:2])}"
            if reason := profile["shortfall_reason"]:
                yield self.t(reason)

    def translation(self, item: Record) -> str:
        if item.get("language") != "en" and not item.get("translation"):
            return ""
        source = item.get("translation") or item.get("quote") or item.get("term")
        if not source or not (item.get("translation") or source in self.translations):
            return ""
        return f" ({self.t('Translation')} · {self.t(source)})"

    def review(self) -> Iterable[str]:
        yield "## " + self.t(SECTIONS[4])
        flagged = []
        posts = findings = 0
        for ch in self.data["channels"]:
            name = self.names[ch["channel_id"]]
            for post in ch["posts"]:
                peers = post.get("review_peers", [])
                pending = [f for f in post["findings"] if f["needs_review"]]
                if not pending and not peers:
                    continue
                posts += 1
                findings += len(pending)
                details = []
                if peers:
                    others = ", ".join(
                        f"{self.names[p['channel_id']]} #{p['post_id']}" for p in peers
                    )
                    details.append(
                        f"{self.t('Identical text with different categories')} · {others}"
                    )
                    if not post["findings"]:
                        details.append(self.t("No findings"))
                for finding in post["findings"] if peers else pending:
                    label = self.categories[finding["category_id"]]
                    stance = self.t((finding["stance"] or "").title())
                    details.append(
                        f"{label} {stance} {self.refs(finding['evidence_ids'])}"
                    )
                flagged.append(f"- {name} #{post['post_id']} · " + " · ".join(details))
        if posts:
            yield f"**{self.t('Posts for review')}** {posts} · **{self.t('Flagged findings')}** {findings}"
        for lead in self.data["discovery"]:
            if lead["identity"] == "suspicious":
                flagged.append(
                    f"- {_plain(lead['target'])} · {_plain(lead['error_code'] or 'conflict')} {self.refs(lead['evidence_ids'])}"
                )
        yield from flagged or [self.t("No flagged findings.")]

    def _forward_source(self, message: Record) -> str:
        channel = message["forward_channel_id"]
        parts = [f"ID {channel}"]
        if channel in self.titles:
            parts.insert(0, self.titles[channel])
        if original := message.get("forward_message_id"):
            parts.append(f"{self.t('Message')} {original}")
        if published := message.get("forward_published_at"):
            parts.append(_timestamp(published))
        return self.t("Forwarded from") + " " + " · ".join(parts)

    def evidence(self) -> Iterable[str]:
        yield "## " + self.t(SECTIONS[5])
        yield self.t(LIMITS)
        for key in self.cited:
            e = self.data["evidence"][key]
            address = self.names[e["channel_id"]]
            if e["post_id"] is None:
                seed = self.data["channels"][0]["channel_id"]
                label = "Seed description" if e["channel_id"] == seed else "Description"
                address += f" · {self.t(label)}"
            else:
                message = self.messages[e["channel_id"], e["message_id"]]
                date = _timestamp(message["published_at"])
                field = (
                    self._forward_source(message)
                    if e["kind"] == "forward"
                    else self.t(e["field"].replace("_", " ").capitalize())
                )
                address += f" · {date} · {self.t('Post')} {e['post_id']} · {self.t('Message')} {e['message_id']} · {field}"
                if e["answer_index"] is not None:
                    address += f" [{e['answer_index']}]"
            if e["url"]:
                address = f"[{address}]({e['url']})"
            if e["kind"] == "term":
                body = f"{self.t('Normalized term')} · {_plain(e['term'])}"
            elif e["quote"]:
                quote = e["quote"]
                if key in self.selection_refs and e["field"] in (
                    "message_text",
                    "forward_channel_id",
                ):
                    message = self.messages[e["channel_id"], e["message_id"]]
                    text = message["text"] or ""
                    if quote in text and len(text) <= 600:
                        quote = text
                body = f'"{_plain(quote)}"'
            else:
                body = _plain(e["target"])
            if e["kind"] == "link":
                body += f" → `t.me/{e['target']}`"
            elif e["kind"] == "mention":
                body += f" → `@{e['target']}`"
            yield f'<a id="{key.lower()}"></a>**{key}** · {address} · {body}{self.translation(e)}'

    def render(self) -> str:
        parts = (
            self.overview,
            self.network,
            self.observations,
            self.profiles,
            self.review,
            self.evidence,
        )
        return "\n\n".join(line.rstrip() for part in parts for line in part()) + "\n"


def render_markdown(data: Record, translations: dict[str, str]) -> str:
    return _Report(data, translations).render()
