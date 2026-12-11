"""Tests for greeting, praise/thanks, and goodbye handling."""

from src.chatbot import answer_question
from src.safety import match_small_talk


def test_greetings_reply():
    res = answer_question("Hi")
    assert res["intent"] == "small_talk"
    assert res["status"] == "ok"
    assert "Sonali Smart Finance Assistant" in res["answer"]

    assert match_small_talk("Hello!") is not None
    assert match_small_talk("Good morning") is not None


def test_praise_and_thanks_reply():
    res = answer_question("Thank you, great job!")
    assert res["intent"] == "small_talk"
    assert "welcome" in res["answer"].lower()

    assert match_small_talk("Awesome!") is not None


def test_goodbye_reply():
    res = answer_question("Bye, take care")
    assert res["intent"] == "small_talk"
    assert "goodbye" in res["answer"].lower()


def test_greeting_with_banking_question_not_intercepted():
    assert match_small_talk("Hi, how do I take a personal loan?") is None
    assert match_small_talk("Thanks, where is the Dhaka branch?") is None
