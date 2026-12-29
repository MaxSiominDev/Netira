import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy.exc import IntegrityError

from netira.domain import ChannelSnapshot, MessageEntity, MessageSnapshot, PostSnapshot
from netira.storage import NotFoundError, open_store

OBSERVED = datetime(2026, 12, 1, 21, 0, tzinfo=timezone(timedelta(hours=3)))


def message(number: int) -> MessageSnapshot:
    return MessageSnapshot(number, OBSERVED)


def test_album_round_trip(tmp_path: Path) -> None:
    caption = MessageSnapshot(
        22,
        OBSERVED,
        text="Read here",
        media_type="video",
        views=0,
        forwards=5,
        is_forwarded=True,
        forward_channel_id=13,
        forward_message_id=7,
        forward_published_at=OBSERVED - timedelta(minutes=15),
        forward_name="Sources",
        entities=(MessageEntity("text_url", 5, 4, "https://t.me/example"),),
    )
    photo = MessageSnapshot(
        23,
        OBSERVED,
        media_type="photo",
        is_forwarded=True,
        forward_channel_id=13,
        forward_message_id=8,
        forward_published_at=OBSERVED - timedelta(minutes=14),
    )
    album = PostSnapshot((photo, caption), grouped_id=1002)
    unknown_source = MessageSnapshot(19, OBSERVED, is_forwarded=True)
    snapshot = ChannelSnapshot(
        92,
        OBSERVED,
        "Events",
        username="events",
        description="Local news",
        subscribers=0,
        posts=(album, PostSnapshot((unknown_source,))),
    )
    with open_store(tmp_path) as store:
        run = store.create_run("@events", post_limit=2)
        attempt = store.start_step(run.seed_step_id)
        store.bind_channel(attempt, 92)
        store.complete_collection(attempt, snapshot)

    with open_store(tmp_path) as store:
        result = store.load_channel_snapshot(run.id, 92)
    assert result == snapshot
    assert result.observed_at.tzinfo == UTC
    first, second = result.posts
    assert first.first_message_id == 22
    assert first.messages[0].published_at.tzinfo == UTC
    assert first.messages[0].forward_published_at is not None
    assert first.messages[0].forward_published_at.tzinfo == UTC
    assert [m.forward_message_id for m in first.messages] == [8, 7]
    assert first.messages[0].views is None
    assert second.messages[0].is_forwarded


def test_reassigned_handle_does_not_change_old_snapshot(tmp_path: Path) -> None:
    post = PostSnapshot((message(10),))
    original = ChannelSnapshot(1, OBSERVED, "Old", username="news", posts=(post,))
    renamed = ChannelSnapshot(1, OBSERVED, "New", username="new", posts=(post,))
    reassigned = ChannelSnapshot(2, OBSERVED, "Second", username="news", posts=(post,))
    with open_store(tmp_path) as store:
        first = store.create_run("@news")
        attempt = store.start_step(first.seed_step_id)
        store.bind_channel(attempt, 1)
        store.complete_collection(attempt, original)

        second = store.create_run("@news")
        attempt = store.start_step(second.seed_step_id)
        store.bind_channel(attempt, 2)
        store.complete_collection(attempt, reassigned)
        selected = store.add_selected_step(second.id, "@new")
        attempt = store.start_step(selected.id)
        store.bind_channel(attempt, 1)
        store.complete_collection(attempt, renamed)

        assert store.load_channel_snapshot(first.id, 1) == original
        assert store.load_channel_snapshot(second.id, 1) == renamed
        assert store.load_channel_snapshot(second.id, 2) == reassigned


def test_channel_write_and_completion_roll_back_together(tmp_path: Path) -> None:
    snapshot = ChannelSnapshot(
        1, OBSERVED, "News", posts=(PostSnapshot((message(4),)),)
    )
    with open_store(tmp_path) as store:
        run = store.create_run("@news")
        attempt = store.start_step(run.seed_step_id)
        before = store.bind_channel(attempt, 1)
        with closing(sqlite3.connect(tmp_path / "netira.sqlite3")) as db:
            db.execute("""
                CREATE TRIGGER reject_message BEFORE INSERT ON message_snapshots
                BEGIN SELECT RAISE(ABORT, 'message rejected'); END
            """)
            db.commit()
            with pytest.raises(IntegrityError, match="message rejected"):
                store.complete_collection(attempt, snapshot)
            db.execute("DROP TRIGGER reject_message")
            db.commit()

        assert store.list_steps(run.id) == (before,)
        with pytest.raises(NotFoundError):
            store.load_channel_snapshot(run.id, 1)
        store.complete_collection(attempt, snapshot)
        assert store.load_channel_snapshot(run.id, 1) == snapshot


def test_limit_counts_posts(tmp_path: Path) -> None:
    album = PostSnapshot((message(4), message(5)), grouped_id=7)
    with open_store(tmp_path) as store:
        run = store.create_run("@news", post_limit=1)
        attempt = store.start_step(run.seed_step_id)
        store.bind_channel(attempt, 1)
        posts = (album, PostSnapshot((message(2),)))
        with pytest.raises(ValueError):
            store.complete_collection(
                attempt, ChannelSnapshot(1, OBSERVED, "News", posts=posts)
            )
        store.complete_collection(
            attempt, ChannelSnapshot(1, OBSERVED, "News", posts=(album,))
        )


@pytest.mark.parametrize("channel_id", [0, True, False])
def test_invalid_channel_ids_are_rejected(channel_id: int) -> None:
    with pytest.raises(ValueError):
        ChannelSnapshot(channel_id, OBSERVED, "News")
    with pytest.raises(ValueError):
        MessageSnapshot(1, OBSERVED, is_forwarded=True, forward_channel_id=channel_id)


def test_invalid_observations() -> None:
    with pytest.raises(ValueError):
        PostSnapshot(())
    with pytest.raises(ValueError):
        PostSnapshot((message(1), message(2)))
    with pytest.raises(ValueError):
        message(0)
    with pytest.raises(ValueError):
        message(True)
    with pytest.raises(ValueError):
        MessageSnapshot(1, OBSERVED, views=-1)
    with pytest.raises(ValueError):
        MessageSnapshot(1, OBSERVED.replace(tzinfo=None))
    with pytest.raises(ValueError):
        ChannelSnapshot(1, OBSERVED, "News", subscribers=-1)


def test_repeated_source_ids_are_rejected() -> None:
    post = PostSnapshot((message(4), message(5)), grouped_id=7)
    with pytest.raises(ValueError):
        ChannelSnapshot(1, OBSERVED, "News", posts=(post, PostSnapshot((message(5),))))
    with pytest.raises(ValueError):
        duplicate_album = PostSnapshot((message(8),), grouped_id=7)
        ChannelSnapshot(1, OBSERVED, "News", posts=(post, duplicate_album))


def test_inconsistent_forward_metadata() -> None:
    with pytest.raises(ValueError):
        MessageSnapshot(1, OBSERVED, forwards=-1)
    with pytest.raises(ValueError):
        MessageSnapshot(1, OBSERVED, is_forwarded=False, forward_channel_id=13)
    with pytest.raises(ValueError):
        MessageSnapshot(1, OBSERVED, forward_published_at=OBSERVED)
    with pytest.raises(ValueError):
        MessageSnapshot(1, OBSERVED, is_forwarded=True, forward_message_id=7)
    with pytest.raises(ValueError):
        MessageSnapshot(
            1,
            OBSERVED,
            is_forwarded=True,
            forward_published_at=OBSERVED.replace(tzinfo=None),
        )


@pytest.mark.parametrize("message_id", [0, -1, True])
def test_invalid_forward_message_id(message_id: int) -> None:
    with pytest.raises(ValueError):
        MessageSnapshot(
            1,
            OBSERVED,
            is_forwarded=True,
            forward_channel_id=13,
            forward_message_id=message_id,
        )


def test_observation_time_requires_timezone() -> None:
    with pytest.raises(ValueError):
        ChannelSnapshot(1, OBSERVED.replace(tzinfo=None), "News")
