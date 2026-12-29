from datetime import UTC, datetime

import pytest

from netira.analysis.summary import single_sentence, summary_error, topic_excerpts
from netira.domain import MessageSnapshot, PollSnapshot, PollText, PostSnapshot

NOW = datetime(2026, 1, 1, tzinfo=UTC)


@pytest.mark.parametrize(
    "text",
    [
        "Dr. Jones reported a 2.5% increase.",
        "The U.S. team won.",
        "The U.S. Supreme Court heard the case.",
        "The U.S. Congress is in recess.",
        "The U.S. Marines have withdrawn.",
        "U.S. Marines are deployed overseas.",
        "The U.S. Marines receive new equipment.",
        "The channel reports that U.S. Marines receive aid.",
        "It cites a U.S. Navy report on equipment.",
        "Officials met J. Adams at the U.S. Embassy.",
        "Sgt. J. Smith commented on the news.",
        'The headline read "A new season."',
        'The term "news" appears in the poll.',
        "A post asks whether the rule applies.",
    ],
)
def test_complete_sentence(text: str) -> None:
    assert single_sentence(text)


@pytest.mark.parametrize(
    "text",
    [
        "One. Two.",
        "First? Second!",
        "First.\nNext.",
        "The channel covers the U.S. Sports are also mentioned.",
        "The channel covers the U.S. Sports receive separate coverage.",
        "The posts focus on the U.K. Elections feature prominently.",
        "Reports focus on the U.K. Elections were held last week.",
        'They said "Stop." Another claim.',
        "Incomplete",
        "...",
    ],
)
def test_invalid_sentence(text: str) -> None:
    assert not single_sentence(text)


def test_excerpt_points_to_the_album_member_and_excludes_poll_options() -> None:
    poll = PollSnapshot(PollText("Which city?"), (PollText("A very long answer"),))
    album = PostSnapshot(
        (
            MessageSnapshot(3, NOW, "https://example.com"),
            MessageSnapshot(4, NOW, "@city", poll=poll),
        ),
        grouped_id=7,
    )
    excerpt = topic_excerpts((album,))[3]
    assert excerpt.source_id == "4:poll_question"
    assert excerpt.text == "Which city?"


def test_excerpt_uses_the_caption_even_if_a_longer_span_only_contains_numbers() -> None:
    message = MessageSnapshot(1, NOW, "Book fair @place 2026-12-29 12:00:00")
    assert topic_excerpts((PostSnapshot((message,)),))[1].text == "Book fair"


def test_abbreviations_can_end_sentences() -> None:
    assert not single_sentence("The channel covers the U.S. It also reports on sports.")
    assert not single_sentence("The answer is No. Another story follows.")
    assert single_sentence("The update concerns Station No. 7.")
    assert single_sentence('The headline asks "Who won?" before giving results.')


@pytest.mark.parametrize(
    ("text", "valid"),
    [
        ("Post 17 discusses a plan from 1998.", True),
        ("Posts #17 and #22 report a closure.", True),
        ("Post 999 reports a claim.", False),
        ("The story in posts 17, 22, and 999 is unclear.", False),
        ("Posts 17 and 23 mention a march.", False),
        ("Post 22 cites post 17.", True),
        ("Post No. 17 covers buses.", True),
        ("Post No. 999 covers buses.", False),
        ("Post IDs 17 and 22 cover buses.", True),
        ("Post IDs 17 and 999 cover buses.", False),
        ("Posts nos. 17, 22, and 999 mention delays.", False),
        ("Posts Nos. 17 and 22 mention delays.", True),
        ("Post ID: #999 reports a delay.", False),
        ("Posts 17 and No. 999 mention a closure.", False),
        ("Post numbers 17 or 999 refer to the station.", False),
        ("Post#999 reports a delay.", False),
        ("Road No. 999 is mentioned in post 17.", True),
        ("This channel posts 4 times per day.", True),
        ("They post 1 time a week.", True),
        ("Post 22 says the channel posts 2.5 times a day.", True),
        ("The channel posts 4 times daily according to post 999.", False),
        ("Post #999 times the race.", False),
        ("Post 999 times the race.", False),
        ("The channel posts 4 times daily.", True),
    ],
)
def test_explicit_references_must_be_supported(text: str, valid: bool) -> None:
    assert (summary_error((text,), {17, 22}) is None) is valid
