"""Tests for v5 notebooks, feedback, Bangla small-talk, and followups."""

from pathlib import Path
from src.chats import (
    append_message,
    clear_notebook_messages,
    create_notebook,
    delete_notebook,
    feedback_summary,
    get_notebook_messages,
    list_notebooks,
    set_message_feedback,
)
from src.safety import match_small_talk


def test_notebook_lifecycle_and_feedback(tmp_path: Path):
    db = tmp_path / "chats.db"
    nb_id = create_notebook("New Chat", db_path=db)
    append_message(nb_id, "user", "How to take a personal loan from Sonali Bank?", db_path=db)
    msg_id = append_message(nb_id, "assistant", "You need NID and salary proof.", db_path=db)

    nbs = list_notebooks(db_path=db)
    assert len(nbs) == 1
    assert nbs[0]["title"].startswith("How to take a personal loan")

    msgs = get_notebook_messages(nb_id, db_path=db)
    assert len(msgs) == 2

    set_message_feedback(msg_id, 1, db_path=db)
    assert feedback_summary(db_path=db)["up"] == 1

    clear_notebook_messages(nb_id, db_path=db)
    assert get_notebook_messages(nb_id, db_path=db) == []

    delete_notebook(nb_id, db_path=db)
    assert list_notebooks(db_path=db) == []


def test_bangla_small_talk():
    assert "Sonali Smart Finance Assistant" in match_small_talk("হ্যালো")
    assert "ধন্যবাদ" in match_small_talk("ধন্যবাদ")
    assert "বিদায়" in match_small_talk("বিদায়")
    assert match_small_talk("সোনালী ব্যাংকে লোন নিতে কি লাগে?") is None
