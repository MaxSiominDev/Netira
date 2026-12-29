import re
from collections import Counter
from collections.abc import Iterator
from itertools import pairwise
from typing import NamedTuple

from pydantic import BaseModel

from netira.analysis import RULES_VERSION
from netira.domain import PostSnapshot

from .evidence import Nonblank, caption_spans, sources
from .terms import continuous_script, normalized


class Summary(BaseModel, extra="forbid"):
    first: Nonblank
    second: Nonblank


MAX_EXCERPTS = 50
EXCERPT_LENGTH = 200

# English summaries are validated before translation
_END = re.compile(r"""[.!?。！？]+["'”’)}\]]*(?=\s|$)""")
_TITLE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|St|Sgt|Gov|Gen|Sen|Rep|vs)$")
_NUMBER_ABBR = re.compile(r"\bNos?$", re.IGNORECASE)
_INITIALS = re.compile(r"\b(?:[A-Z]|(?:[A-Za-z]\.)+[A-Za-z])$")
_SENTENCE_START = re.compile(
    r"(?:A|An|Another|The|It|They|This|That|These|Those|He|She|We|No|Both|One|However"
    r"|Most\s+(?:items|posts|reports|messages)|Coverage\s+focuses)\b"
)
_PLURAL_CLAUSE = re.compile(
    r"[A-Z]\w+\s+(?:are|were|have|receive|feature|appear|include|discuss|continue)\b"
)


def single_sentence(text: str) -> bool:
    text = text.strip()
    for match in _END.finditer(text):
        if match.end() == len(text):
            return any(c.isalpha() for c in text)
        following = text[match.end() :].lstrip()
        if match.group() == ".":
            if _TITLE.search(text, 0, match.start()):
                continue
            if _NUMBER_ABBR.search(text, 0, match.start()) and re.match(
                r"[#№]?\s*\d", following
            ):
                continue
            if initials := _INITIALS.search(text, 0, match.start()):
                prefix = text[: initials.start()].strip()
                if _SENTENCE_START.match(following):
                    return False
                if (
                    prefix not in {"", "The", "A", "An"}
                    and not prefix.endswith((" that", " whether"))
                    and _PLURAL_CLAUSE.match(following)
                ):
                    return False
                continue
        if match.group()[-1] in '"”’' and following[0].islower():
            continue
        return False
    return False


_POST_NUMBER = r"(?:(?:ids?|nos?|numbers?)\b[.:]?\s*)?(?:[#№]\s*)?\d+\b"
_RANGE = r"(?:[-\u2010-\u2015\u2212]|\b(?:to|thru|through)\b)"
_DIRECTION_CONTROLS = re.compile(r"[\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]")
_POST_REFERENCES = re.compile(
    r"\bposts?\b\s*(?::\s*)?"
    # Exclude posting rates such as "posts 2-3 times per week".
    rf"(?!\d+(?:\.\d+)?(?:\s*{_RANGE}\s*\d+(?:\.\d+)?)?\s+times?\b"
    r"(?:[.,!?]|\s+(?:per|a|an|daily|weekly|monthly|hourly)\b))"
    rf"{_POST_NUMBER}(?:\s*(?:,(?:\s*(?:and|or)\b)?|(?:and|or)\b|[&/]|{_RANGE})\s*{_POST_NUMBER})*",
    re.IGNORECASE,
)


def _supported(reference: str, cited: dict[str, int]) -> bool:
    numbers = list(re.finditer(r"\d+", reference))
    if any(n.group() not in cited for n in numbers):
        return False
    for a, b in pairwise(numbers):
        if re.search(_RANGE, reference[a.end() : b.start()], re.IGNORECASE):
            lo, hi = sorted((cited[a.group()], cited[b.group()]))
            # Check the entire interval without expanding a model-supplied range.
            if sum(lo <= pid <= hi for pid in cited.values()) != hi - lo + 1:
                return False
    return True


def summary_error(sentences: tuple[str, ...], supporting_ids: set[int]) -> str | None:
    cited = {str(pid): pid for pid in supporting_ids}
    for sentence in sentences:
        if not single_sentence(sentence):
            return "Write exactly one complete sentence in each summary field. End each with a period."
        for reference in _POST_REFERENCES.finditer(
            _DIRECTION_CONTROLS.sub("", sentence)
        ):
            if not _supported(reference.group(), cited):
                return "Only mention post numbers cited for this sentence."
    return None


def sample_excerpts[T](items: list[T]) -> list[T]:
    if len(items) <= MAX_EXCERPTS:
        return items
    last = len(items) - 1
    return [items[i * last // (MAX_EXCERPTS - 1)] for i in range(MAX_EXCERPTS)]


class TopicExcerpt(BaseModel):
    post_id: int
    source_id: str
    text: str


def _caption_key(text: str) -> str:
    # Numbered prefixes such as "Clip 3" are still repeated boilerplate
    return re.sub(r"\d+", "#", normalized(text))


def _headline(text: str) -> bool:
    # Single words such as "Watch" often label a link. Some scripts do not
    # separate words with whitespace
    if re.fullmatch(r"#\w+", text):
        return False
    return sum(any(c.isalpha() for c in part) for part in text.split()) > 1 or any(
        continuous_script(c) for c in text
    )


class _Passage(NamedTuple):
    source_id: str
    text: str
    opening: str = ""
    body: str = ""


def _passages(post: PostSnapshot, rules_version: int) -> Iterator[_Passage]:
    for field in sources(post):
        if field.kind == "poll_answer":
            continue
        for start, end in caption_spans(field, rules_version=rules_version):
            passage = field.text[start:end].strip()
            text = passage[:EXCERPT_LENGTH].rstrip()
            if not any(c.isalpha() for c in text):
                continue
            # A shared introduction can fill the whole excerpt. Only use
            # the body if it supplies a full excerpt in the same span
            opening, _, rest = passage.partition("\n")
            if len(opening) < EXCERPT_LENGTH:
                yield _Passage(field.source_id, text)
                continue
            body = rest.strip()[:EXCERPT_LENGTH]
            yield _Passage(
                field.source_id,
                text,
                opening,
                body.rstrip() if len(body) == EXCERPT_LENGTH else "",
            )


def topic_excerpts(
    posts: tuple[PostSnapshot, ...], *, rules_version: int = RULES_VERSION
) -> dict[int, TopicExcerpt]:
    """Choose one verbatim passage per post, excluding identifiers and poll options"""
    candidates_by_post = {}
    frequency: Counter[str] = Counter()
    openings: Counter[str] = Counter()
    for post in posts:
        candidates = list(_passages(post, rules_version))
        if candidates:
            candidates_by_post[post.first_message_id] = candidates
            openings.update({p.opening for p in candidates if p.opening})
            frequency.update(
                {
                    _caption_key(part)
                    for p in candidates
                    for part in (p.text, p.body)
                    if part
                }
            )

    excerpts = []
    for post_id, candidates in candidates_by_post.items():
        best = max(candidates, key=lambda p: len(p.text))
        text = best.text
        # A long recurring sponsor message after a link can obscure a headline.
        # Keep the original ranking when re-exporting older investigations
        if rules_version >= 9 and frequency[_caption_key(text)] > 1:
            for candidate in candidates:
                if candidate is best:
                    if (
                        openings[best.opening] > 1
                        and frequency[_caption_key(best.body)] == 1
                        and _headline(best.body)
                    ):
                        text = best.body
                    break
                if (
                    candidate.source_id == best.source_id
                    and frequency[_caption_key(candidate.text)] == 1
                    and _headline(candidate.text)
                ):
                    text = candidate.text
                    break
        excerpts.append(
            TopicExcerpt(post_id=post_id, source_id=best.source_id, text=text)
        )
    return {entry.post_id: entry for entry in sample_excerpts(excerpts)}
