from collections import defaultdict
from typing import Any

from netira.analysis.evidence import sources
from netira.domain import ChannelSnapshot, PostSnapshot

type Record = dict[str, Any]
type Location = tuple[int, int]
type Text = tuple[tuple[str, str], ...]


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


def compare_posts(
    snapshots: list[ChannelSnapshot],
    channels: list[Record],
    evidence: dict[str, Record],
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
        (e["channel_id"], e["post_id"]): key
        for key, e in evidence.items()
        if e["kind"] == "forward"
    }
    matches = []
    for group in groups.values():
        if len(group) < 2:
            continue
        _flag_disagreements(group, posts)
        by_channel: dict[int, list[Location]] = defaultdict(list)
        for loc in group:
            by_channel[loc[0]].append(loc)
        for loc in group:
            messages = originals[loc].messages
            target = messages[0].forward_channel_id
            if (
                target is None
                or target == loc[0]
                or len(by_channel[target]) != 1
                or any(m.forward_channel_id != target for m in messages)
                or loc not in forward_ids
            ):
                continue
            # Telegram supplies a source channel here, not the original post ID
            peer = by_channel[target][0]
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
                    "evidence_ids": [forward_ids[loc], *citations],
                }
            )
    return matches
