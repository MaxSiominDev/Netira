import re
from collections.abc import Iterator
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel

from netira.domain import PostSnapshot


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


def sources(post: PostSnapshot) -> Iterator[Source]:
    for message in post.messages:
        prefix = message.message_id
        if message.text and message.text.strip():
            yield Source(
                source_id=f"{prefix}:message_text",
                kind="message_text",
                text=message.text,
                forwarded=message.is_forwarded,
            )
        if poll := message.poll:
            if poll.question.text.strip():
                yield Source(
                    source_id=f"{prefix}:poll_question",
                    kind="poll_question",
                    text=poll.question.text,
                    forwarded=message.is_forwarded,
                )
            for index, answer in enumerate(poll.answers):
                if answer.text.strip():
                    yield Source(
                        source_id=f"{prefix}:poll_answer:{index}",
                        kind="poll_answer",
                        text=answer.text,
                        forwarded=message.is_forwarded,
                    )


def verified(
    evidence: tuple[Citation, ...], index: dict[str, Source], *, endorsement: bool
) -> bool:
    independent = False
    for citation in evidence:
        field = index.get(citation.source_id)
        if field is None or citation.quote not in field.text:
            return False
        if not field.forwarded and field.kind != "poll_answer":
            independent = True
    return bool(evidence) and (not endorsement or independent)
