from datetime import UTC, datetime

import pytest

from netira.analysis.terms import TermIndex
from netira.domain import (
    MessageEntity,
    MessageSnapshot,
    PollSnapshot,
    PollText,
    PostSnapshot,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def index(*texts: str) -> TermIndex:
    return TermIndex(
        tuple(
            PostSnapshot((MessageSnapshot(i, NOW, text),))
            for i, text in enumerate(texts, 1)
        )
    )


def test_search_beyond_excerpts_preserves_phrases_and_spelling() -> None:
    data = index("x" * 250 + " Strait of Hormuz. AI", "STRAIT of Hormuz. AI")
    assert data.suggestions() == ["Strait of Hormuz", "AI"]
    assert data.match("Hormuz").post_ids == (1, 2)


def test_overlapping_phrases_do_not_fill_the_list() -> None:
    data = index("City Council election results", "city council election results")
    terms = data.suggestions()
    assert "City Council election" in terms
    assert all("council" not in phrase.lower() for phrase in terms[1:])


def test_count_posts_once_across_album_members_and_poll_fields() -> None:
    poll = PollSnapshot(PollText("Library hours"), (PollText("Saturday"),))
    album = PostSnapshot(
        (
            MessageSnapshot(1, NOW, "Saturday. Library", poll=poll),
            MessageSnapshot(2, NOW, "Saturday"),
        ),
        grouped_id=7,
    )
    assert TermIndex((album,)).suggestions() == []
    other = PostSnapshot((MessageSnapshot(3, NOW, "Saturday. Library"),))
    data = TermIndex((album, other))
    assert set(data.suggestions()) == {"Saturday", "Library"}


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("Café", "cafe\u0301"),
        ("الْقَاهِرَة", "الْقَاهِرَة"),
        ("שֶׁל ירושלים", "ירושלים"),
        ("Красная площадь", "красная площадь"),
        ("東京駅", "東京駅"),
        ("Anti-White", "anti-white"),
    ],
)
def test_original_script_candidates_match_in_both_posts(
    first: str, second: str
) -> None:
    data = index(first, second)
    (candidate,) = data.suggestions()
    assert candidate in first
    assert data.match(candidate).post_ids == (1, 2)


def test_identifiers_and_separate_spans_never_become_phrases() -> None:
    text = "News https://example.com/hidden weather @station foo@hidden.com"
    assert index(text, text).suggestions() == ["News", "weather"]
    hidden = MessageEntity("url", 0, 7)
    posts = tuple(
        PostSnapshot((MessageSnapshot(i, NOW, "private local", entities=(hidden,)),))
        for i in [1, 2]
    )
    assert TermIndex(posts).suggestions() == ["local"]


def test_empty_when_only_filler_and_numbers_recur() -> None:
    text = "I for the. Я и всех. שֶׁל. فِي. 2026."
    assert index(text, text).suggestions() == []


def test_prompt_size_is_bounded_and_order_is_deterministic() -> None:
    text = ". ".join(f"Item{i}" for i in range(100)) + ". " + "z" * 500
    data = index(text, text, "Item99")
    candidates = data.suggestions()
    assert len(candidates) == 15
    assert candidates[0] == "Item99"
    assert candidates == data.suggestions()
    assert all(
        len(value) <= 64 and data.match(value).count >= 2 for value in candidates
    )
