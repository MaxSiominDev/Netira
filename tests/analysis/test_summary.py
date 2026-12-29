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
        "The U.S. Markets continue to rally.",
        "The report asks whether U.S. Markets continue to fall.",
        "The presenter met J. Adams in the U.S.",
        "They note that U.S. Marines continue training.",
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
        "The posts discuss the U.S. Coverage focuses on elections.",
        "Posts cover the U.S. Most items report policy changes.",
        "The channel covers the U.S. Sports are also mentioned.",
        "The channel covers the U.S. Sports receive separate coverage.",
        "The posts focus on the U.K. Elections feature prominently.",
        "The channel covers the U.S. Markets continue to fall.",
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
        ("In post №999, the channel mentions floods.", False),
        ("Post № 17 shows road damage.", True),
        ("Post ID №22 mentions flooding.", True),
        ("Posts №17 and №999 mention flooding.", False),
        ("Posts 17-999 cover flooding.", False),
        ("Posts 17-22 cover flooding.", False),
        ("Posts #17 through #22 cover flooding.", False),
        ("Posts 17 to 22 cover flooding.", False),
        ("Posts 17, 22-999 cover flooding.", False),
        ("Posts 17/999 cover flooding.", False),
        ("The channel posts 2-3 times a day.", True),
        ("Post No. 17 mentions 2025-2026.", True),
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


@pytest.mark.parametrize(
    "reference", ["17-19", "19 to 17", "17 through 19", "#17\u2013#19", "№17 - №19"]
)
def test_ranges_must_be_supported_in_full(reference: str) -> None:
    text = f"Posts {reference} cover flooding."
    assert summary_error((text,), {17, 18, 19}) is None
    assert summary_error((text,), {17, 19}) is not None


def test_large_ranges_are_checked_without_expansion() -> None:
    assert summary_error(("Posts 1-999999999 cover flooding.",), {1, 999999999})
    assert summary_error((f"Posts 1-{'9' * 5000} cover flooding.",), {1})


def test_topic_excerpts_choose_distinct_headlines_over_a_recurring_footer() -> None:
    titles = ["Flooding in the north", "חזרה ללימודים", "洪水预警"]
    footer = "Register today to receive all of our news and updates"
    posts = tuple(
        PostSnapshot(
            (MessageSnapshot(i, NOW, f"{title} https://example.com/{i} {footer}"),)
        )
        for i, title in enumerate(titles, 1)
    )
    assert [e.text for e in topic_excerpts(posts).values()] == titles
    assert [e.text for e in topic_excerpts(posts, rules_version=8).values()] == [
        footer
    ] * len(posts)


def test_repeated_topic_is_not_replaced_by_a_short_tag_or_by_a_trailing_note() -> None:
    topic = "Train services suspended after flooding"
    posts = tuple(
        PostSnapshot((MessageSnapshot(i, NOW, text),))
        for i, text in enumerate(
            (
                f"#Local https://example.com {topic}",
                f"{topic} https://example.com Local update",
                f"{topic} https://example.com Regional update",
            ),
            1,
        )
    )
    assert [e.text for e in topic_excerpts(posts).values()] == [topic] * 3


def test_numbered_prefix_does_not_replace_the_repeated_news_item() -> None:
    news = "Several schools are closed after severe flooding."
    posts = tuple(
        PostSnapshot(
            (MessageSnapshot(i, NOW, f"Clip {i} https://example.com/{i} {news}"),)
        )
        for i in range(1, 4)
    )
    assert [e.text for e in topic_excerpts(posts).values()] == [news] * 3


def test_single_word_link_labels_do_not_displace_a_recurring_topic() -> None:
    topic = "Schools are closed due to severe flooding until Friday."
    posts = tuple(
        PostSnapshot(
            (MessageSnapshot(i, NOW, f"{label} https://example.com/{i} {topic}"),)
        )
        for i, label in enumerate(["Watch", "See", "Read"], 1)
    )
    assert [e.text for e in topic_excerpts(posts).values()] == [topic] * 3


@pytest.mark.parametrize(
    "text",
    [
        "Posts 1 thru 999 cover flooding.",
        "Post \u200f999 covers flooding.",
        "Post №\u200e999 mentions flooding.",
    ],
)
def test_reference_checks_ignore_direction_controls(text: str) -> None:
    assert summary_error((text,), {1}) is not None


@pytest.mark.parametrize("prefix", ["Follow @daily", "Read https://example.com/a"])
def test_unique_headline_between_two_links_beats_repeated_ad(prefix: str) -> None:
    titles = ["Flooding in the north", "חזרה ללימודים", "洪水预警"]
    footer = "Register today to receive all of our news and updates"
    posts = tuple(
        PostSnapshot(
            (
                MessageSnapshot(
                    i, NOW, f"{prefix} {title} https://example.com/{i} {footer}"
                ),
            )
        )
        for i, title in enumerate(titles, 1)
    )
    assert [e.text for e in topic_excerpts(posts).values()] == titles
    assert [e.text for e in topic_excerpts(posts, rules_version=8).values()] == [
        footer
    ] * 3


def test_long_repeated_introduction_does_not_hide_distinct_reports() -> None:
    intro = ("Each week we collect reports from across the region. " * 5).strip()
    bodies = [
        "River levels rose sharply after the storm. " * 6,
        "Schools in the north will reopen on Monday. " * 6,
        "See you next time.",
    ]
    posts = tuple(
        PostSnapshot((MessageSnapshot(i, NOW, f"{intro}\n\n{body}"),))
        for i, body in enumerate(bodies, 1)
    )
    excerpts = topic_excerpts(posts)
    assert excerpts[1].text == bodies[0][:200].rstrip()
    assert excerpts[2].text == bodies[1][:200].rstrip()
    assert excerpts[3].text == intro[:200].rstrip()
    mixed = topic_excerpts((posts[0], posts[2]))
    assert mixed == {1: excerpts[1], 3: excerpts[3]}
    old = topic_excerpts(posts, rules_version=8)
    assert all(e.text == intro[:200].rstrip() for e in old.values())


def test_distinct_opening_lines_that_share_a_prefix_are_kept() -> None:
    prefix = "Transport and weather conditions across the region. " * 5
    posts = tuple(
        PostSnapshot((MessageSnapshot(i, NOW, f"{prefix}{place}\n{place * 50}"),))
        for i, place in enumerate(("North station ", "South station "), 1)
    )
    assert all(e.text == prefix[:200].rstrip() for e in topic_excerpts(posts).values())
