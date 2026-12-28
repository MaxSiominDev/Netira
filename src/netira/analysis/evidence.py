import re
from collections.abc import Iterator
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, Field

from netira.domain import MessageEntity, PostSnapshot
from netira.extraction import entity_spans

_IDENTIFIER = re.compile(
    r"(?<![\w.%+-])\w[\w.%+-]*@(?:[\w-]+\.)+[\w-]+"
    r"|(?a:@\w+)|(?:https?://|tg://|www\.)[^\s<>。！？、，]+"
    # Without a path, port or entity, dotted prose can resemble a domain
    r"|(?<![\w.-])(?:[\w-]+\.)+"
    r"(?:xn--[a-z0-9-]+|(?a-i:[a-z]{2,63}|[A-Z]{2,63})|[^\W\d_]{2,63}(?=:\d|[/?#]))\b"
    r"(?::\d+)?(?:[/?#][^\s<>。！？、，]*)?",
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


def caption_spans(field: Source) -> Iterator[tuple[int, int]]:
    def scan(start: int, end: int) -> Iterator[tuple[int, int]]:
        for match in _IDENTIFIER.finditer(field.text, start, end):
            yield start, match.start()
            start = match.end()
        yield start, end

    cursor = 0
    for left, right, entity in entity_spans(field.text, field.entities):
        if entity.kind in {"url", "mention", "email"}:
            yield from scan(cursor, left)
            cursor = right
    yield from scan(cursor, len(field.text))


def _has_caption_text(field: Source, quote: str) -> bool:
    # Match the first occurrence, as the report does when highlighting quotes
    start = field.text.index(quote)
    end = start + len(quote)
    for left, right in caption_spans(field):
        if left == 0 and right == len(field.text):
            return True
        if any(c.isalnum() for c in field.text[max(start, left) : min(end, right)]):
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
_SEPARATORS = " .,:;!?…|·-\u2013\u2014。！？、，؛،؟"


def _standalone_quote(field: Source) -> bool:
    caption = " ".join(field.text[a:b] for a, b in caption_spans(field))
    caption = " ".join(caption.split()).strip(_SEPARATORS)
    closing = _QUOTE_PAIRS.get(caption[:1])
    if not closing or len(caption) < 3:
        return False
    return caption.find(closing, 1) == len(caption) - 1


def evidence_error(
    evidence: tuple[Citation, ...], index: dict[str, Source], *, endorsement: bool
) -> str | None:
    if not evidence:
        return "missing evidence"
    has_text = False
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
        if endorsement and not field.forwarded and field.kind != "poll_answer":
            if _standalone_quote(field):
                quoted = True
            else:
                independent = True
    if not has_text:
        return "cite text outside URLs and handles, adding context if repeated, or return empty findings"
    if endorsement and not independent:
        if quoted:
            return "A standalone quote cannot establish endorsement. Cite author commentary or use unclear."
        return "endorsement needs non-forwarded text outside poll answers"
    return None
