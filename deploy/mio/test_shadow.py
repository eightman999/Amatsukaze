"""Local-only tests for advisory ranking and bounded retry selection."""
import io
import queue
import unittest
from contextlib import redirect_stdout
from unittest.mock import MagicMock

import retry
from shadow import Shadow


class Observer(unittest.TestCase):
    def test_compare_without_sending_a_preferred_owner_to_engramer(self):
        observer = Shadow.__new__(Shadow)
        observer.index, observer.tokenizer = MagicMock(), MagicMock()
        match = observer.index.fit.return_value.match_many
        for choice, selected, expected in ((0, "blue", "same"), (1, "blue", "different"),
                                          (0, None, "shadow-only"), (None, "blue", "shadow-abstain"),
                                          (None, None, "both-abstain")):
            match.return_value = [choice]
            self.assertEqual(observer.compare("q", ("blue", "green"), selected), expected)
            match.assert_called_with(["q"])
        self.assertEqual(observer.compare("q", (), None), "no-candidates")
        self.assertEqual(observer.index.fit.call_count, 5)

    def test_overflow_does_not_block_or_reveal_input(self):
        observer = Shadow.__new__(Shadow)
        observer.jobs = queue.Queue(maxsize=1)
        with redirect_stdout(io.StringIO()) as log:
            observer.submit("q", ("fixture",), None)
            observer.submit("private question", ("private answer",), "private answer")
        self.assertEqual(observer.jobs.qsize(), 1)
        self.assertEqual(log.getvalue().strip(), "engramer shadow=busy")

    def test_recheck_requires_one_plain_exchange(self):
        question = dict(role="user", content="What is 9+6?")
        draft = dict(role="assistant", content="14")
        review = dict(role="user", content="さっきの回答を再検討してください。")
        self.assertEqual(retry.previous([question, draft, review]), ("What is 9+6?", "14"))
        for rows in ([question, draft], [question, draft, question],
                     [question, dict(draft, tool_calls=[{}]), review],
                     [dict(question, content="ファイルを読んで"), draft, review],
                     [question, dict(draft, content="<|start|>assistant"), review],
                     [question, dict(draft, content="a"*769), review],
                     [dict(question, content="オフレコでお願い"), draft, review],
                     [question, draft, question, draft, review]):
            self.assertIsNone(retry.previous(rows))
