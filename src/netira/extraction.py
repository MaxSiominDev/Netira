import re
from collections import defaultdict
from collections.abc import Iterator

from netira.domain import ChannelSnapshot, MessageEntity, MessageSnapshot
from netira.domain.candidate import Candidate, Reference, ReferenceOrigin, is_handle

# Consume entire URLs, including external ones, so a path or query cannot
# introduce a second candidate through a nested URL or an @mention
_TOKEN = re.compile(
    r"""(?<![\w./@+=-])(?:(?:https?://|tg://|t\.me/)[^\s<>"']+|@[a-z0-9_]+(?![\w@-]|\.\w))""",
    re.IGNORECASE,
)
_PUBLIC_LINK = re.compile(
    r"(?:https?://)?t\.me/(?:s/)?([^/?#]+)(?:/[0-9]+){0,2}/?(?:[?#].*)?",
    re.IGNORECASE | re.ASCII,
)
_SERVICE_ROUTES = {
    "addemoji",
    "addlist",
    "addstickers",
    "addtheme",
    "auth",
    "bg",
    "boost",
    "c",
    "call",
    "confirmphone",
    "contact",
    "giftcode",
    "invoice",
    "iv",
    "joinchat",
    "login",
    "m",
    "msg",
    "newbot",
    "nft",
    "oauth",
    "proxy",
    "s",
    "setlanguage",
    "share",
    "socks",
    "web",
}


def _entity_spans(
    text: str, entities: tuple[MessageEntity, ...]
) -> Iterator[tuple[int, int, MessageEntity]]:
    if not entities:
        return
    # Telegram offsets count UTF-16 code units. A boundary inside a surrogate
    # pair has no corresponding Python index.
    indexes = {0: 0}
    offset = 0
    for index, character in enumerate(text, start=1):
        offset += 2 if ord(character) > 0xFFFF else 1
        indexes[offset] = index

    covered = 0
    for entity in sorted(entities, key=lambda e: e.offset):
        if entity.kind not in {"url", "text_url", "mention", "mention_name", "email"}:
            continue
        start = indexes.get(entity.offset)
        end = indexes.get(entity.offset + entity.length)
        if start is None or end is None or start < covered or start >= end:
            continue
        yield start, end, entity
        covered = end


def _tokens(
    text: str, entities: tuple[MessageEntity, ...]
) -> Iterator[tuple[int, int, str]]:
    cursor = 0
    for start, end, entity in _entity_spans(text, entities):
        for match in _TOKEN.finditer(text, cursor, start):
            yield match.start(), match.end(), match.group().rstrip(".,!?:;)]}")
        if entity.kind == "text_url" and entity.url and not entity.url.startswith("@"):
            yield start, end, entity.url
        elif entity.kind in {"mention", "url"}:
            yield start, end, text[start:end]
        cursor = end
    for match in _TOKEN.finditer(text, cursor):
        yield match.start(), match.end(), match.group().rstrip(".,!?:;)]}")


def _text_references(
    snapshot: ChannelSnapshot,
    origin: ReferenceOrigin,
    text: str,
    entities: tuple[MessageEntity, ...] = (),
    *,
    message: MessageSnapshot | None = None,
    post_id: int | None = None,
    answer_index: int | None = None,
) -> Iterator[tuple[str, Reference]]:
    for start, end, value in _tokens(text, entities):
        if value.startswith("@"):
            handle = value[1:]
        else:
            match = _PUBLIC_LINK.fullmatch(value)
            if not match or match[1].lower() in _SERVICE_ROUTES:
                continue
            handle = match[1]
        if not is_handle(handle):
            continue
        yield (
            handle.lower(),
            Reference(
                kind="mention" if value.startswith("@") else "link",
                origin=origin,
                value=value,
                source_channel_id=snapshot.channel_id,
                timestamp=message.published_at if message else snapshot.observed_at,
                post_id=post_id,
                message_id=message.message_id if message else None,
                excerpt=text[max(0, start - 60) : end + 60],
                answer_index=answer_index,
            ),
        )


def _references(snapshot: ChannelSnapshot) -> Iterator[tuple[str, Reference]]:
    for post in snapshot.posts:
        post_id = post.first_message_id
        for message in post.messages:
            source = message.forward_channel_id
            if source is not None:
                yield (
                    f"id:{source}",
                    Reference(
                        kind="forward",
                        origin="message",
                        value=source,
                        source_channel_id=snapshot.channel_id,
                        timestamp=message.published_at,
                        post_id=post_id,
                        message_id=message.message_id,
                        excerpt=message.text[:120] if message.text else None,
                    ),
                )
            if message.text:
                yield from _text_references(
                    snapshot,
                    "message",
                    message.text,
                    message.entities,
                    message=message,
                    post_id=post_id,
                )
            if message.poll:
                question = message.poll.question
                yield from _text_references(
                    snapshot,
                    "poll_question",
                    question.text,
                    question.entities,
                    message=message,
                    post_id=post_id,
                )
                for index, answer in enumerate(message.poll.answers):
                    yield from _text_references(
                        snapshot,
                        "poll_answer",
                        answer.text,
                        answer.entities,
                        message=message,
                        post_id=post_id,
                        answer_index=index,
                    )

    if snapshot.description:
        yield from _text_references(snapshot, "description", snapshot.description)


def extract_candidates(snapshot: ChannelSnapshot) -> tuple[Candidate, ...]:
    own_id = f"id:{snapshot.channel_id}"
    own_handle = (snapshot.username or "").removeprefix("@").casefold()
    grouped: dict[str, list[Reference]] = defaultdict(list)
    for target, reference in _references(snapshot):
        if target != own_id and target != own_handle:
            grouped[target].append(reference)
    return tuple(Candidate(target, tuple(refs)) for target, refs in grouped.items())
