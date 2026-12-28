from typing import Literal
from unicodedata import category, name, normalize

from pydantic import BaseModel

from netira.domain import PostSnapshot

from .evidence import Nonblank, Source, caption_spans, sources


class CheckTerms(BaseModel, extra="forbid"):
    terms: tuple[Nonblank, ...]


class TermMatch(BaseModel):
    term: str
    method: Literal["literal", "whole_term"]
    post_ids: tuple[int, ...]
    count: int
    share: float


class TermMatches(BaseModel):
    matches: tuple[TermMatch, ...]


def normalized(text: str) -> str:
    return " ".join(normalize("NFC", text.casefold()).split())


def _continuous(char: str) -> bool:
    return name(char, "").startswith(
        (
            "CJK ",
            "HIRAGANA ",
            "KATAKANA ",
            "THAI ",
            "LAO ",
            "KHMER ",
            "MYANMAR ",
        )
    )


def _word(char: str) -> bool:
    return char.isalnum() or char == "_" or category(char).startswith("M")


def _contains(text: str, term: str, left: bool, right: bool) -> bool:
    start = text.find(term)
    while start != -1:
        end = start + len(term)
        if (not left or not start or not _word(text[start - 1])) and (
            not right or end == len(text) or not _word(text[end])
        ):
            return True
        start = text.find(term, start + 1)
    return False


class TermIndex:
    def __init__(
        self, posts: tuple[PostSnapshot, ...], *, include_identifiers: bool = False
    ):
        self._fields = {
            post.first_message_id: tuple(
                (s, normalized(s.text[start:end]))
                for s in sources(post)
                for start, end in (
                    ((0, len(s.text)),) if include_identifiers else caption_spans(s)
                )
            )
            for post in posts
        }
        if (
            not self._fields
            or len(posts) != len(self._fields)
            or not all(self._fields.values())
        ):
            raise ValueError("Expected distinct text-bearing posts")

    def matching_sources(self, term: str) -> dict[int, Source]:
        key = normalized(term)
        if not key:
            raise ValueError("Empty term")
        left = not _continuous(key[0])
        right = not _continuous(key[-1])
        matches = {}
        for post_id, fields in self._fields.items():
            for source, text in fields:
                if _contains(text, key, left, right):
                    matches[post_id] = source
                    break
        return matches

    def match(self, term: str) -> TermMatch:
        key = normalized(term)
        ids = tuple(self.matching_sources(term))
        return TermMatch(
            term=term,
            method="literal"
            if _continuous(key[0]) or _continuous(key[-1])
            else "whole_term",
            post_ids=ids,
            count=len(ids),
            share=len(ids) / len(self._fields),
        )

    def check(self, request: CheckTerms) -> TermMatches:
        return TermMatches(matches=tuple(self.match(term) for term in request.terms))
