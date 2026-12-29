import re
from collections import Counter, deque
from collections.abc import Iterator
from typing import Literal
from unicodedata import category, name, normalize

from pydantic import BaseModel

from netira.analysis import RULES_VERSION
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


_STOP_WORDS = {
    tag: frozenset(words.split())
    for tag, words in {
        "en": "a an the and or but of to for with from in on at by as is are was were be been this that these those it its i he she we they you my your his her our their",
        "ru": "и или но а в во на из к ко по за с со от у о об для при что как я мы он она они их это этот эта эти этом этой этого все всех",
        "he": "של את על עם אל מן או גם כי זה זו הזה הזאת הוא היא הם הן אני אנחנו",
        "ar": "و أو في من إلى على عن مع أن إن هذا هذه ذلك تلك هو هي هم أنا نحن",
    }.items()
}
_MIXED_STOP_WORDS = frozenset().union(*_STOP_WORDS.values())
_LANGUAGE_ALIASES = {"eng": "en", "rus": "ru", "heb": "he", "ara": "ar"}


def informative_term(term: str, language: str) -> bool:
    tag = language.partition("-")[0].lower()
    tag = _LANGUAGE_ALIASES.get(tag, tag)
    stop_words = (
        _MIXED_STOP_WORDS if tag in {"mul", "und"} else _STOP_WORDS.get(tag, ())
    )
    # Keep phrases like "Strait of Hormuz" even when some words are common
    # Vowel marks can split a Hebrew or Arabic word in a regex word match
    text = "".join(c for c in normalized(term) if not category(c).startswith("M"))
    words = re.findall(r"[^\W_]+", text)
    return not words or any(word not in stop_words for word in words)


def continuous_script(char: str) -> bool:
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


_MAX_SUGGESTIONS = 15
_MAX_EXPRESSION_LENGTH = 64


def _expressions(text: str) -> Iterator[str]:
    # Keep up to three words together, including internal words in names like
    # "Strait of Hormuz". Never join words across sentences or lines.
    starts: deque[int | None] = deque(maxlen=3)
    pos = 0
    while pos < len(text):
        if not _word(text[pos]):
            if text[pos] not in " \t":
                starts.clear()
            pos += 1
            continue
        start = pos
        pos += 1
        while pos < len(text) and (
            _word(text[pos])
            or (text[pos] in "-'’" and pos + 1 < len(text) and _word(text[pos + 1]))
        ):
            pos += 1
        word = text[start:pos]
        if len(word) > _MAX_EXPRESSION_LENGTH or not any(c.isalpha() for c in word):
            starts.clear()
            continue
        if len(word) < 2 or not informative_term(word, "und"):
            starts.append(None)
            continue
        starts.append(start)
        for left in starts:
            if left is not None and pos - left <= _MAX_EXPRESSION_LENGTH:
                yield text[left:pos]


def _fields(
    post: PostSnapshot, rules_version: int
) -> Iterator[tuple[Source, str, str]]:
    for source in sources(post):
        spans = (
            ((0, len(source.text)),)
            if rules_version < 3
            else caption_spans(source, rules_version=rules_version)
        )
        for start, end in spans:
            text = source.text[start:end]
            yield source, text, normalized(text)


class TermIndex:
    def __init__(
        self, posts: tuple[PostSnapshot, ...], *, rules_version: int = RULES_VERSION
    ):
        self._fields = {
            post.first_message_id: tuple(_fields(post, rules_version)) for post in posts
        }
        if (
            not self._fields
            or len(posts) != len(self._fields)
            or not all(self._fields.values())
        ):
            raise ValueError("Expected distinct text-bearing posts")

    def suggestions(self) -> list[str]:
        """Find recurring vocabulary beyond the excerpts shown to the model."""
        if len(self._fields) < 2:
            return []
        counts: Counter[str] = Counter()
        spellings: dict[str, str] = {}
        for fields in self._fields.values():
            seen = set()
            for _, text, _ in fields:
                for phrase in _expressions(text):
                    key = normalized(phrase)
                    if key not in seen:
                        seen.add(key)
                        counts[key] += 1
                        spellings.setdefault(key, phrase)

        # Favor phrases that cover more words across the sample. Send the
        # model one representative per family of overlapping expressions.
        recurring = (key for key, count in counts.items() if count >= 2)
        ranked = sorted(
            recurring, key=lambda k: counts[k] * len(k.split()), reverse=True
        )
        selected: list[str] = []
        used: set[str] = set()
        for key in ranked:
            words = set(key.split()) - _MIXED_STOP_WORDS
            if words & used:
                continue
            selected.append(spellings[key])
            used.update(words)
            if len(selected) == _MAX_SUGGESTIONS:
                break
        return selected

    def matching_sources(self, term: str) -> dict[int, Source]:
        key = normalized(term)
        if not key:
            raise ValueError("Empty term")
        left = not continuous_script(key[0])
        right = not continuous_script(key[-1])
        matches = {}
        for post_id, fields in self._fields.items():
            for source, _, text in fields:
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
            if continuous_script(key[0]) or continuous_script(key[-1])
            else "whole_term",
            post_ids=ids,
            count=len(ids),
            share=len(ids) / len(self._fields),
        )

    def check(self, request: CheckTerms) -> TermMatches:
        return TermMatches(matches=tuple(self.match(term) for term in request.terms))
