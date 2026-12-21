"""Synthetic decision and history checks, without model or binary dependencies."""
import subprocess
import unittest
from unittest.mock import MagicMock, patch

import context
import decision


class Decision(unittest.TestCase):
    def test_preflight_keeps_six_choice_positions_and_sequence_limit(self):
        ids, pos = decision.prompt("x" * 2000, lambda text: [ord(c) for c in text])
        self.assertEqual((ids[0], len(ids), ids[-1]), (6, 512, 4))
        self.assertEqual(ids.count(102400), 2)
        self.assertEqual(ids.count(102401), 8)
        self.assertEqual([ids[i] for i in pos], [102401] * 6)
        self.assertEqual("".join(chr(ids[i+1]) for i in pos), "0123ft")

    def test_require_both_multi_step_and_tool_support(self):
        self.assertTrue(decision.multi_step([1, 0, 2, 2, -1, 1]))
        for scores in ([0, 0, 2, 2, 1, 1], [0, 0, 2, 2, 2, 1], [2, 2, 1, 1, 0, 1],
                       [0, 0, 0, 0, 0, 1], [0, 0, float("nan"), 2, 1, 2], [], [0, 1]):
            self.assertFalse(decision.multi_step(scores))


class History(unittest.TestCase):
    def setUp(self):
        self.earlier = [[dict(role="user", content=f"source-{i}"),
                         dict(role="assistant", content="not a query" * 90)] for i in range(48)]
        self.rank = MagicMock(side_effect=lambda q, ts: list(range(len(ts))))

    @patch("context.subprocess.run")
    def test_prefilter_only_uses_old_questions_and_keeps_recent_and_system(self, run):
        run.return_value.stdout = b" ".join(str(i).encode() for i in range(48))
        self.earlier[-1].append(dict(role="system", content="preserve"))
        recent = [dict(role="user", content="recent"), dict(role="assistant", content="ok"),
                  dict(role="user", content="current")]
        rows = sum(self.earlier, []) + recent
        picked = context.select(rows, self.rank, "/selector")
        self.assertEqual(picked[-4:], [self.earlier[-1][-1], *recent])
        self.assertEqual(self.rank.call_args.args[1], [r[0]["content"] for r in self.earlier[:16]+self.earlier[-8:]])
        data = run.call_args.kwargs["input"].splitlines()
        self.assertEqual(["".join(chr(int(i)) for i in line.split()) for line in data],
                         ["current"] + [r[0]["content"] for r in self.earlier])
        self.assertEqual(run.call_args.args[0], ["/selector"])
        self.assertEqual(run.call_args.kwargs["env"], {})

    @patch("context.subprocess.run")
    def test_malformed_or_unavailable_ranker_uses_full_swarm(self, run):
        for result in (b"1 2 1", b"-1", b"bad", b""):
            run.return_value.stdout = result
            self.assertEqual(context.history_order("q", self.earlier, self.rank, "/selector"), list(range(48)))
        run.side_effect = subprocess.TimeoutExpired("selector", 1)
        self.assertEqual(context.history_order("q", self.earlier, self.rank, "/selector"), list(range(48)))

    @patch("context.subprocess.run")
    def test_skip_short_or_disabled_history(self, run):
        context.select(sum(self.earlier, []), self.rank)
        context.select(sum(self.earlier[:24], []), self.rank, "/selector")
        context.select([x[0] for x in self.earlier], self.rank, "/selector")
        run.assert_not_called()
