"""The voice loop asks again when the model answers with a canned English line."""
from __future__ import annotations

from agent.brains import Reply
from agent.loop import run_turn, unusable

CANNED = "No response received within 3 seconds."
REAL = "معاك ٢٣ جنيه يا صاحبي."


class CannedBrain:
    """Answers with the placeholder Jais sometimes emits, then a real dialect answer."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = 0

    def reply(self, messages, max_tokens=320):
        self.calls += 1
        text = self.answers[min(self.calls - 1, len(self.answers) - 1)]
        return Reply(text=text, tokens=7, seconds=0.1)


def test_unusable_flags_the_canned_line():
    assert unusable(CANNED)
    assert unusable("")
    assert not unusable(REAL)


def test_voice_turn_asks_again_after_a_canned_line():
    brain = CannedBrain([CANNED, REAL])
    turn = run_turn(brain, "معايا ٣٥ جنيه وصرفت ١٢، فاضل كام؟", retry_canned=True)
    assert turn["answer"] == REAL
    assert brain.calls == 2


def test_eval_turn_keeps_the_first_answer():
    brain = CannedBrain([CANNED, REAL])
    turn = run_turn(brain, "سؤال", retry_canned=False)
    assert turn["answer"] == CANNED
    assert brain.calls == 1
