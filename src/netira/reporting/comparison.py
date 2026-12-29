from collections import Counter, defaultdict
from collections.abc import Iterator
from datetime import datetime
from typing import Any

from netira.analysis import RULES_VERSION
from netira.analysis.evidence import sources
from netira.analysis.terms import normalized
from netira.domain import ChannelSnapshot, PostSnapshot

type Record = dict[str, Any]
type Location = tuple[int, int]
type Text = tuple[tuple[str, str], ...]


def channel_names(channels: list[Record]) -> dict[int, str]:
    titles = {c["channel_id"]: c["title"] for c in channels}
    counts = Counter(normalized(title) for title in titles.values())
    names = {
        cid: f"{title} ({cid})" if counts[normalized(title)] > 1 else title
        for cid, title in titles.items()
    }
    # A third channel may already be named "News (1)"
    if len({normalized(name) for name in names.values()}) < len(names):
        return {cid: f"{title} ({cid})" for cid, title in titles.items()}
    return names


def forwarding_counts(
    channels: list[Record], evidence: dict[str, Record]
) -> list[Record]:
    sizes = {c["channel_id"]: len(c["posts"]) for c in channels}
    pairs: dict[Location, dict[str, dict[int, str]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for key, entry in evidence.items():
        channel, target = entry["channel_id"], entry.get("target_channel_id")
        if (
            target is not None
            and target in sizes
            and channel != target
            and entry["post_id"] is not None
        ):
            pairs[channel, target][entry["kind"]].setdefault(entry["post_id"], key)

    counts = []
    for (channel, target), refs in pairs.items():
        forwarded = refs["forward"]
        if not forwarded:
            continue
        examples = list(forwarded.values())[:2]
        overlaps = {}
        for kind in ("link", "mention"):
            matches = [pid for pid in refs[kind] if pid in forwarded]
            overlaps[kind] = len(matches)
            if matches:
                pid = matches[0]
                examples.extend((forwarded[pid], refs[kind][pid]))
        counts.append(
            {
                "channel_id": channel,
                "target_channel_id": target,
                "posts": len(forwarded),
                "total": sizes[channel],
                "links": overlaps["link"],
                "mentions": overlaps["mention"],
                "evidence_ids": list(dict.fromkeys(examples)),
            }
        )
    return sorted(counts, key=lambda row: row["posts"], reverse=True)


def _categories(post: Record) -> frozenset[str]:
    return frozenset(f["category_id"] for f in post["findings"])


def _flag_disagreements(group: list[Location], posts: dict[Location, Record]) -> None:
    labels = {
        loc: _categories(posts[loc])
        for loc in group
        if posts[loc]["classification_status"] == "analyzed"
    }
    # One example per distinct verdict keeps common signatures from multiplying links.
    examples: dict[frozenset[str], Location] = {}
    for loc, categories in labels.items():
        examples.setdefault(categories, loc)
    if len(examples) > 1:
        for loc, categories in labels.items():
            posts[loc]["review_peers"] = [
                {"channel_id": c, "post_id": p}
                for other, (c, p) in examples.items()
                if other != categories
            ]


def _field_times(post: PostSnapshot) -> Iterator[datetime]:
    dates = {m.message_id: m.published_at for m in post.messages}
    for field in sources(post):
        yield dates[int(field.source_id.partition(":")[0])]


def _consistent_origin(relay: PostSnapshot, source: PostSnapshot) -> bool:
    # Each forwarded album member can refer to a different source message.
    dates = {m.message_id: m.published_at for m in source.messages}
    for message in relay.messages:
        original = message.forward_message_id
        published = message.forward_published_at
        if original is not None:
            if original not in dates:
                return False
            if published is not None and dates[original] != published:
                return False
            published = dates[original]
        elif published is not None and published not in dates.values():
            return False
        if published is not None and published > message.published_at:
            return False
    # Matching text fields have the same order, but an album's first photo
    # may predate the member carrying the matched caption
    return all(
        original_time <= relay_time
        for original_time, relay_time in zip(
            _field_times(source), _field_times(relay), strict=True
        )
    )


def compare_posts(
    snapshots: list[ChannelSnapshot],
    channels: list[Record],
    evidence: dict[str, Record],
    *,
    rules_version: int = RULES_VERSION,
) -> list[Record]:
    posts = {(c["channel_id"], p["post_id"]): p for c in channels for p in c["posts"]}
    originals: dict[Location, PostSnapshot] = {}
    groups: dict[Text, list[Location]] = defaultdict(list)
    for channel in snapshots:
        for post in channel.posts:
            text = tuple((s.kind, s.text) for s in sources(post))
            if text:
                loc = channel.channel_id, post.first_message_id
                originals[loc] = post
                groups[text].append(loc)

    forward_ids = {
        (e["channel_id"], e["message_id"]): key
        for key, e in evidence.items()
        if e["kind"] == "forward"
    }
    matches = []
    for group in groups.values():
        if len(group) < 2:
            continue
        _flag_disagreements(group, posts)
        by_channel: dict[int, list[Location]] = defaultdict(list)
        by_message = {}
        for loc in group:
            by_channel[loc[0]].append(loc)
            for message in originals[loc].messages:
                by_message[loc[0], message.message_id] = loc
        for loc in group:
            messages = originals[loc].messages
            target = messages[0].forward_channel_id
            if (
                target is None
                or target == loc[0]
                or any(m.forward_channel_id != target for m in messages)
            ):
                continue
            # Cite the member that identifies the source. Without a header, retain
            # the last reference used by earlier exports and their synthesis hashes
            member = max(
                (m for m in messages if m.forward_evidence_rank),
                key=lambda m: m.forward_evidence_rank,
                default=messages[-1],
            )
            forward = forward_ids.get((loc[0], member.message_id))
            if forward is None:
                continue
            original_id = member.forward_message_id
            if original_id is not None:
                # A known source outside this group rules out every same-text copy
                peer = by_message.get((target, original_id))
            else:
                candidates = by_channel[target]
                peer = candidates[0] if len(candidates) == 1 else None
            if peer is None:
                continue
            # Earlier synthesis hashes used only the start times of both albums
            if rules_version >= 9 and not _consistent_origin(
                originals[loc], originals[peer]
            ):
                continue
            posted = min(m.published_at for m in messages)
            earlier = min(m.published_at for m in originals[peer].messages)
            if posted < earlier:
                continue
            shared = _categories(posts[loc]) & _categories(posts[peer])
            citations = [
                eid
                for key in (loc, peer)
                for f in posts[key]["findings"]
                if f["category_id"] in shared
                for eid in f["evidence_ids"]
            ]
            matches.append(
                {
                    "channel_id": loc[0],
                    "post_id": loc[1],
                    "target_channel_id": target,
                    "target_post_id": peer[1],
                    "shared_categories": sorted(shared),
                    "delay_seconds": int((posted - earlier).total_seconds()),
                    "evidence_ids": [forward, *citations],
                }
            )
    return matches
