import re
from collections.abc import Iterator
from typing import Annotated, Literal
from unicodedata import category

from pydantic import AfterValidator, BaseModel, Field, computed_field

from netira.analysis import RULES_VERSION
from netira.domain import MessageEntity, PostSnapshot
from netira.extraction import TELEGRAM_PATH_BEFORE_SEPARATOR, entity_spans

_LINK_OR_HANDLE = (
    r"|(?a:@\w+)|(?:https?://|tg://|www\.)[^\s<>。！？、，]+"
    # Without a path, port or entity, dotted prose can resemble a domain
    r"|(?<![\w.-])(?:[\w-]+\.)+"
    r"(?:xn--[a-z0-9-]+|(?a-i:[a-z]{2,63}|[A-Z]{2,63})|[^\W\d_]{2,63}(?=:\d|[/?#]))\b"
    r"(?::\d+)?(?:[/?#][^\s<>。！？、，]*)?"
)
_LEGACY_IDENTIFIER = re.compile(
    r"(?<![\w.%+-])\w[\w.%+-]*@(?:[\w-]+\.)+[\w-]+" + _LINK_OR_HANDLE,
    re.IGNORECASE,
)
_IDENTIFIER = re.compile(
    TELEGRAM_PATH_BEFORE_SEPARATOR
    + r"|(?<![\w.%+-])\w[\w.'%+-]*@(?:[\w-]+\.)+[\w-]+"
    + _LINK_OR_HANDLE,
    re.IGNORECASE,
)


def _nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("Expected nonblank text")
    return value


def _language_tag(value: str) -> str:
    if not re.fullmatch(r"[a-zA-Z]{2,3}(?:-[a-zA-Z0-9]{1,8})*", value):
        raise ValueError("Expected a language tag, mul or und")
    return value


Nonblank = Annotated[str, AfterValidator(_nonblank)]
Language = Annotated[str, AfterValidator(_language_tag)]


class Citation(BaseModel, extra="forbid"):
    source_id: str
    quote: Nonblank
    language: Language
    translation: Nonblank | None


class Source(BaseModel):
    source_id: str
    kind: Literal["message_text", "poll_question", "poll_answer"]
    text: str
    forwarded: bool
    entities: tuple[MessageEntity, ...] = Field(default=(), exclude=True)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def blockquote_ranges(self) -> tuple[tuple[int, int], ...]:
        # A quote can contain links. Resolve its offsets separately from theirs.
        spans = entity_spans(self.text, self.entities, kinds=frozenset({"blockquote"}))
        return tuple((start, end) for start, end, _ in spans)


def sources(post: PostSnapshot) -> Iterator[Source]:
    for message in post.messages:
        prefix = message.message_id
        if message.text and message.text.strip():
            yield Source(
                source_id=f"{prefix}:message_text",
                kind="message_text",
                text=message.text,
                entities=message.entities,
                forwarded=message.is_forwarded,
            )
        if poll := message.poll:
            if poll.question.text.strip():
                yield Source(
                    source_id=f"{prefix}:poll_question",
                    kind="poll_question",
                    text=poll.question.text,
                    entities=poll.question.entities,
                    forwarded=message.is_forwarded,
                )
            for index, answer in enumerate(poll.answers):
                if answer.text.strip():
                    yield Source(
                        source_id=f"{prefix}:poll_answer:{index}",
                        kind="poll_answer",
                        text=answer.text,
                        entities=answer.entities,
                        forwarded=message.is_forwarded,
                    )


def caption_spans(
    field: Source, *, rules_version: int = RULES_VERSION
) -> Iterator[tuple[int, int]]:
    pattern = _IDENTIFIER if rules_version >= 9 else _LEGACY_IDENTIFIER

    def scan(start: int, end: int) -> Iterator[tuple[int, int]]:
        for match in pattern.finditer(field.text, start, end):
            yield start, match.start()
            start = match.end()
        yield start, end

    cursor = 0
    for left, right, entity in entity_spans(field.text, field.entities):
        if entity.kind in {"url", "mention", "email"}:
            yield from scan(cursor, left)
            cursor = right
    yield from scan(cursor, len(field.text))


def _has_caption_text(
    field: Source, quote: str, *, outside_quotes: bool = False
) -> bool:
    # Match the first occurrence, as the report does when highlighting quotes
    start = field.text.index(quote)
    end = start + len(quote)
    text = _outside_quotes(field) if outside_quotes else field.text
    for left, right in caption_spans(field):
        # Keep standalone reactions, but a symbol decorating a link does
        # not provide evidence about the linked page.
        if left == 0 and right == len(field.text):
            return any(c.isalnum() or category(c) == "So" for c in text[start:end])
        if any(c.isalnum() for c in text[max(start, left) : min(end, right)]):
            return True
    return False


_QUOTE_PAIRS = {
    '"': '"',
    "“": "”",
    "„": "“",
    "\u00ab": "\u00bb",
    "「": "」",
    "『": "』",
    "‘": "’",
}
_IN_WORD_MARK = re.compile(r'(?<=[א-ת])"(?=[א-ת])|(?<=\w)’(?=\w)')
_QUOTED = re.compile(
    "|".join(
        f"{opening}[^{closing}]+{closing}" for opening, closing in _QUOTE_PAIRS.items()
    )
)


def _outside_quotes(field: Source) -> str:
    # Preserve character positions so citation and Telegram spans still align
    text = _IN_WORD_MARK.sub(" ", field.text)
    if blocks := field.blockquote_ranges:
        chars = list(text)
        for left, right in blocks:
            chars[left:right] = " " * (right - left)
        text = "".join(chars)
    return _QUOTED.sub(lambda match: " " * len(match[0]), text)


def evidence_error(
    evidence: tuple[Citation, ...], index: dict[str, Source], *, stance: str | None
) -> str | None:
    if not evidence:
        return "missing evidence"
    has_text = False
    needs_context = stance not in (None, "unclear")
    independent = False
    quoted = False
    for citation in evidence:
        field = index.get(citation.source_id)
        if field is None:
            return "source_id must belong to this post"
        if citation.quote not in field.text:
            return "quote must match its source verbatim"
        if not _has_caption_text(field, citation.quote):
            continue
        has_text = True
        if needs_context and not field.forwarded and field.kind != "poll_answer":
            if _has_caption_text(field, citation.quote, outside_quotes=True):
                independent = True
            else:
                quoted = True
    if not has_text:
        return "cite text outside URLs and handles, adding context if repeated, or return empty findings"
    if needs_context and not independent:
        if quoted:
            return f"A standalone quote cannot establish {stance}. Cite author commentary or use unclear."
        return (
            f"Cite non-forwarded text outside poll answers for {stance} or use unclear."
        )
    return None
