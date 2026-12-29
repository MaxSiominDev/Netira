import re

from pydantic import BaseModel

from netira.domain import PostSnapshot

from .evidence import Nonblank, caption_spans, sources


class Summary(BaseModel, extra="forbid"):
    first: Nonblank
    second: Nonblank


MAX_EXCERPTS = 50
EXCERPT_LENGTH = 200

# English summaries are validated before translation
_END = re.compile(r"""[.!?。！？]+["'”’)}\]]*(?=\s|$)""")
_TITLE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|St|Sgt|Gov|Gen|Sen|Rep|vs)$")
_INITIALS = re.compile(r"\b(?:[A-Z]|(?:[A-Za-z]\.)+[A-Za-z])$")
_SENTENCE_START = re.compile(
    r"(?:A|An|Another|The|It|They|This|That|These|Those|He|She|We|No|Both|One|However)\b"
)
_PLURAL_CLAUSE = re.compile(r"[A-Z]\w+\s+(?:are|were|have)\b")


def single_sentence(text: str) -> bool:
    text = text.strip()
    for match in _END.finditer(text):
        if match.end() == len(text):
            return any(c.isalpha() for c in text)
        following = text[match.end() :].lstrip()
        if match.group() == ".":
            if _TITLE.search(text, 0, match.start()):
                continue
            if text[: match.start()].endswith("No") and following[0].isdigit():
                continue
            if initials := _INITIALS.search(text, 0, match.start()):
                prefix = text[: initials.start()].strip()
                if _SENTENCE_START.match(following):
                    return False
                if prefix not in {"", "The", "A", "An"} and _PLURAL_CLAUSE.match(
                    following
                ):
                    return False
                continue
        if match.group()[-1] in '"”’' and following[0].islower():
            continue
        return False
    return False


_POST_REFERENCES = re.compile(
    r"\bposts?\s+(?!\d+(?:\.\d+)?\s+times?\b(?:[.,!?]|\s+(?:per|a|an|daily|weekly|monthly|hourly)\b))"
    r"#?\d+\b(?:\s*(?:,\s*(?:and\s+)?|and\s+|&\s*)#?\d+\b)*",
    re.IGNORECASE,
)


def summary_error(sentences: tuple[str, ...], supporting_ids: set[int]) -> str | None:
    cited = {str(pid) for pid in supporting_ids}
    for sentence in sentences:
        if not single_sentence(sentence):
            return "Write exactly one complete sentence in each summary field. End each with a period."
        for reference in _POST_REFERENCES.finditer(sentence):
            if not cited.issuperset(re.findall(r"\d+", reference.group())):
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


def topic_excerpts(posts: tuple[PostSnapshot, ...]) -> dict[int, TopicExcerpt]:
    """Choose one verbatim passage per post, excluding identifiers and poll options"""
    excerpts = []
    for post in posts:
        passages = (
            (field.source_id, field.text[start:end].strip()[:EXCERPT_LENGTH].rstrip())
            for field in sources(post)
            if field.kind != "poll_answer"
            for start, end in caption_spans(field)
        )
        candidates = (
            (key, text) for key, text in passages if any(c.isalpha() for c in text)
        )
        source_id, text = max(
            candidates, key=lambda pair: len(pair[1]), default=("", "")
        )
        if text:
            excerpts.append(
                TopicExcerpt(
                    post_id=post.first_message_id, source_id=source_id, text=text
                )
            )
    return {entry.post_id: entry for entry in sample_excerpts(excerpts)}
