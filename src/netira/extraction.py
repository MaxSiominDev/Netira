import re
from collections import defaultdict
from collections.abc import Iterator
from functools import partial
from itertools import groupby

from netira.analysis import RULES_VERSION
from netira.domain import ChannelSnapshot, MessageEntity, MessageSnapshot
from netira.domain.candidate import Candidate, Reference, ReferenceOrigin, is_handle

_BOUNDARY = r"(?<![\w./@+=-])"
_URL_OR_MENTION = (
    r"""(?:(?:https?://|tg://|t\.me/)[^\s<>"']+|@[a-z0-9_]+(?![\w@-]|\.\w))"""
)
_PUBLIC_PATH = r"(?:https?://)?t\.me/(?:s/)?([a-z0-9_]+)(?:/[0-9]+){0,2}/?"
_PUBLIC_LINK = re.compile(_PUBLIC_PATH + r"(?:[?#].*)?", re.IGNORECASE | re.ASCII)


def _token_pattern(separators: str) -> re.Pattern[str]:
    # Only a complete Telegram path can end early at a list separator. Consume
    # external URLs and query strings whole, even if they contain nested links.
    return re.compile(
        _BOUNDARY + rf"(?:{_PUBLIC_PATH}(?=[{separators}])|{_URL_OR_MENTION})",
        re.IGNORECASE,
    )


_SEPARATORS = ",;،؛，、。！？…"
_QUOTES = "“”‘’"
_SYMBOLS = r"\u2600-\u27bf\U0001f300-\U0001faff"
_V7_SEPARATORS = _SEPARATORS + "|" + _QUOTES + _SYMBOLS
_CLOSING_BRACKETS = ")]}）】」"
_REGIONAL_INDICATORS = r"\U0001f1e6-\U0001f1ff"
_DIRECTION_MARKS = "\u200e\u200f\u061c"
_V8_SEPARATORS = (
    _V7_SEPARATORS
    + re.escape(_CLOSING_BRACKETS)
    + _REGIONAL_INDICATORS
    + _DIRECTION_MARKS
)
_PATH_SEPARATORS = _V8_SEPARATORS + "：；؟"
TELEGRAM_PATH_BEFORE_SEPARATOR = _BOUNDARY + rf"{_PUBLIC_PATH}(?=[{_PATH_SEPARATORS}])"
_TOKEN = _token_pattern(_PATH_SEPARATORS)
_V8_TOKEN = _token_pattern(_V8_SEPARATORS)
_V7_TOKEN = _token_pattern(_V7_SEPARATORS)
_V6_TOKEN = _token_pattern(_SEPARATORS)
_LEGACY_TOKEN = re.compile(_BOUNDARY + _URL_OR_MENTION, re.IGNORECASE)
_TRAILING = ".,!?:;)]}"
_V6_TRAILING = _TRAILING + "،؛，、。！？…؟：）】」"
_V7_TRAILING = _V6_TRAILING + _QUOTES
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


def entity_spans(
    text: str,
    entities: tuple[MessageEntity, ...],
    *,
    kinds: frozenset[str] = frozenset(
        {"url", "text_url", "mention", "mention_name", "email"}
    ),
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
        if entity.kind not in kinds:
            continue
        start = indexes.get(entity.offset)
        end = indexes.get(entity.offset + entity.length)
        if start is None or end is None or start < covered or start >= end:
            continue
        yield start, end, entity
        covered = end


def _tokens(
    text: str, entities: tuple[MessageEntity, ...], *, rules_version: int
) -> Iterator[tuple[int, int, str]]:
    if rules_version < 6:
        pattern, trailing = _LEGACY_TOKEN, _TRAILING
    elif rules_version == 6:
        pattern, trailing = _V6_TOKEN, _V6_TRAILING
    elif rules_version == 7:
        pattern, trailing = _V7_TOKEN, _V7_TRAILING
    elif rules_version == 8:
        pattern, trailing = _V8_TOKEN, _V7_TRAILING + _DIRECTION_MARKS
    else:
        pattern, trailing = _TOKEN, _V7_TRAILING + _DIRECTION_MARKS

    def plain(left: int, right: int) -> Iterator[tuple[int, int, str]]:
        for match in pattern.finditer(text, left, right):
            yield match.start(), match.end(), match.group().rstrip(trailing)

    cursor = 0
    for start, end, entity in entity_spans(text, entities):
        yield from plain(cursor, start)
        if entity.kind == "text_url" and entity.url and not entity.url.startswith("@"):
            yield start, end, entity.url
        elif entity.kind in {"mention", "url"}:
            yield start, end, text[start:end]
        cursor = end
    yield from plain(cursor, len(text))


def _text_references(
    snapshot: ChannelSnapshot,
    origin: ReferenceOrigin,
    text: str,
    entities: tuple[MessageEntity, ...] = (),
    *,
    rules_version: int,
    message: MessageSnapshot | None = None,
    post_id: int | None = None,
    answer_index: int | None = None,
) -> Iterator[tuple[str, Reference]]:
    for start, end, value in _tokens(text, entities, rules_version=rules_version):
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


def _references(
    snapshot: ChannelSnapshot, *, rules_version: int
) -> Iterator[tuple[str, Reference]]:
    text_references = partial(_text_references, snapshot, rules_version=rules_version)
    for post in snapshot.posts:
        post_id = post.first_message_id
        for message in post.messages:
            source = message.forward_channel_id
            if source is not None:
                context = message.text
                origin: ReferenceOrigin = "message"
                if (
                    rules_version >= 9
                    and message.poll
                    and not (context and context.strip())
                ):
                    context = message.poll.question.text
                    origin = "poll_question"
                yield (
                    f"id:{source}",
                    Reference(
                        kind="forward",
                        origin=origin,
                        value=source,
                        source_channel_id=snapshot.channel_id,
                        timestamp=message.published_at,
                        post_id=post_id,
                        message_id=message.message_id,
                        excerpt=context[:120] if context else None,
                    ),
                )
            if message.text:
                yield from text_references(
                    "message",
                    message.text,
                    message.entities,
                    message=message,
                    post_id=post_id,
                )
            if message.poll:
                question = message.poll.question
                yield from text_references(
                    "poll_question",
                    question.text,
                    question.entities,
                    message=message,
                    post_id=post_id,
                )
                for index, answer in enumerate(message.poll.answers):
                    yield from text_references(
                        "poll_answer",
                        answer.text,
                        answer.entities,
                        message=message,
                        post_id=post_id,
                        answer_index=index,
                    )

    if snapshot.description:
        yield from text_references("description", snapshot.description)


def extract_candidates(
    snapshot: ChannelSnapshot, *, rules_version: int = RULES_VERSION
) -> tuple[Candidate, ...]:
    own_id = f"id:{snapshot.channel_id}"
    own_handle = (snapshot.username or "").removeprefix("@").casefold()
    grouped: dict[str, list[Reference]] = defaultdict(list)
    for target, reference in _references(snapshot, rules_version=rules_version):
        if target != own_id and target != own_handle:
            grouped[target].append(reference)

    # The first forward per post is the example in the network report. Keep
    # candidate order, text references and older runs in their original order
    if rules_version >= 9:
        ranks = {
            m.message_id: m.forward_evidence_rank
            for post in snapshot.posts
            if len(post.messages) > 1
            for m in post.messages
            if m.forward_evidence_rank
        }
        for target, refs in grouped.items():
            if ranks and refs[0].kind == "forward":
                grouped[target] = [
                    ref
                    for _, album in groupby(refs, key=lambda r: r.post_id)
                    for ref in sorted(
                        album,
                        key=lambda r: ranks.get(r.message_id or 0, ()),
                        reverse=True,
                    )
                ]
    return tuple(Candidate(target, tuple(refs)) for target, refs in grouped.items())
