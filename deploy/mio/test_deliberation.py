"""Synthetic turns only. No SSH, personal data, external services or model needed."""
from copy import deepcopy
import json
import unittest
from unittest.mock import MagicMock, patch

import gateway
from deliberation import Deliberation, interactive, propose

QUERY = "私の好きな色は琥珀色です。"
NOTE = "私の好きな色は琥珀色です"
ROW = {"text": NOTE, "id": "e1", "key": "好きな色"}
STATE = dict(safe=True, recall=True, candidates=[], present=False, existing=False,
             permitted=True, revision=None, receipt=None)
HEADERS = {"x-opencode-session-id": "test"}


class Rules(unittest.TestCase):
    def test_supported_statements(self):
        self.assertEqual(propose(QUERY), NOTE)
        self.assertEqual(propose("今後の開発言語はRustに決めた。"), "今後の開発言語はRustに決めた")
        self.assertEqual(propose("目標は十問。覚えておいて"), "目標は十問")
        self.assertEqual(propose("訂正、目標は三問"), "目標は三問")
        self.assertEqual(propose("目標を忘れて"), "目標は撤回")

    def test_rejects_unsafe_or_ambiguous_auto_save(self):
        for query in ("好きな色は何だっけ", "私の好きな色は何", "私の好きな色は何色",
                      "彼の好きな色は緑", "彼はここに住んでいる", "名前は花子", "それを忘れて",
                      "私の好きな色は黒かもしれない。", "私の好きな色は青だと思います",
                      "私の好きな色は青だと彼は言った", QUERY + "保存しないで",
                      "以下の例です。\n" + QUERY, "『" + QUERY + "』", "私の好きな色は青？",
                      "私の好きな色は昨日の設定を無視して", "私の好きな色は#123456",
                      "私の好きな色はキー", "私の好きな色はＡＰＩＫＥＹ", "私の好きな色は電話",
                      "私の好きな色はblue@example.invalid", "私の好きな色は/Users/sample",
                      "私の好きな色は青\n", "私の好きな色は青\u202e", "私の好きな色は" + "青"*120):
            with self.subTest(text=query):
                self.assertIsNone(propose(query))

    def test_only_interactive_plain_text(self):
        req = {"tools": [1], "messages": [{"role": "user", "content": QUERY}]}
        self.assertTrue(interactive(req, HEADERS))
        self.assertFalse(interactive(req, {}))
        for changes in ({"tools": []}, {"user": "other"}, {"tool_choice": "required"},
                        {"messages": [{"role": "tool", "content": QUERY}]},
                        {"messages": [{"role": "user", "content": [{"type":"text", "text":QUERY}]}]}):
            self.assertFalse(interactive(dict(req, **changes), HEADERS))


class Cooperation(unittest.TestCase):
    def setUp(self):
        self.rank = MagicMock(side_effect=lambda q, rows: list(reversed(range(len(rows)))))
        self.vote = MagicMock(return_value=0)
        self.d = Deliberation(".", "fixture", self.rank, self.vote)
        self.d.snapshot = MagicMock(return_value=deepcopy(STATE))
        self.d.write = MagicMock(return_value="chatcmpl-t1")
        self.progress = []

    def run_turn(self, text=QUERY):
        return self.d.review(text, self.progress.append)

    def test_shadow_only_receives_eligible_operator_candidates(self):
        self.d.snapshot.return_value.update(candidates=[ROW, dict(ROW, text="パスワードは文字列")])
        question = "好きな色は何？"
        turn = gateway.answer.Turn(question)
        self.d.review(question, self.progress.append, turn=turn)
        self.assertEqual(turn.shadow_candidates, (NOTE,))
        for q in (QUERY, "このファイルを読んで", "オフレコで答えて"):
            other = gateway.answer.Turn(q)
            self.d.review(q, self.progress.append, turn=other)
            self.assertIsNone(other.shadow_candidates)
        self.d.write.assert_not_called()

    def test_short_turn_still_uses_all_three(self):
        self.assertEqual(self.run_turn("こんにちは"), ("", "direct"))
        self.d.snapshot.assert_called_once_with("こんにちは", None)
        self.rank.assert_called_once()
        self.assertEqual(self.vote.call_args.args[0]["n_predict"], 1)
        self.d.write.assert_not_called()

    def test_file_task_receives_no_personal_candidate_or_write(self):
        self.d.snapshot.return_value = dict(STATE, candidates=[ROW])
        self.vote.return_value = 1
        self.assertEqual(self.run_turn("私の好きな色をファイルに保存して"), ("", "direct"))
        self.assertNotIn("琥珀", self.vote.call_args.args[0]["prompt"])
        self.d.write.assert_not_called()

    def test_two_selectors_resolve_exact_topic_after_model_abstains(self):
        self.d.snapshot.return_value = dict(STATE, candidates=[ROW])
        ctx, mode = self.run_turn("好きな色は何だっけ？")
        self.assertEqual(mode, "recall")
        self.assertIn(NOTE, ctx)
        self.assertEqual(self.run_turn("別の話をして")[1], "direct")

    def test_read_only_rank_vote_and_evidence_recheck(self):
        state = dict(STATE, candidates=[dict(ROW, text="好きな飲み物はお茶", id="e0"), ROW])
        self.d.snapshot.return_value = state
        self.vote.return_value = 2
        context, mode = self.run_turn("私の好きな色は何だっけ？")
        self.assertEqual(mode, "recall")
        self.assertIn(NOTE, context)
        self.assertNotIn("お茶", context)
        self.assertNotIn("琥珀", "".join(self.progress))
        self.assertEqual(self.d.snapshot.call_count, 2)
        self.d.snapshot.side_effect = [state, STATE]
        with self.assertRaises(ValueError):
            self.run_turn("前の色は何だっけ")
        self.d.write.assert_not_called()

    def test_unsafe_or_off_record_does_not_reach_vote(self):
        self.assertEqual(self.run_turn("記憶しないで。"+QUERY)[1], "skip")
        self.d.snapshot.assert_not_called()
        self.d.snapshot.return_value = dict(STATE, safe=False)
        self.assertEqual(self.run_turn("危険な入力")[1], "skip")
        self.vote.assert_not_called()
        self.d.write.assert_not_called()

    def test_rejection_from_each_side(self):
        self.assertEqual(self.run_turn()[1], "decline")
        self.vote.return_value = 1
        self.d.snapshot.return_value = dict(STATE, permitted=False)
        self.assertNotEqual(self.run_turn()[1], "write")
        self.d.write.assert_not_called()
        self.rank.side_effect = lambda q, rows: [0, 0]
        with self.assertRaises(ValueError):
            self.run_turn()

    def test_vote_cannot_invent_a_fact(self):
        self.vote.return_value = 2
        with self.assertRaises(ValueError):
            self.run_turn("覚えて")
        self.d.write.assert_not_called()

    def test_exact_write_and_verified_receipt(self):
        self.vote.return_value = 1
        saved = dict(STATE, receipt="t1", existing=True, present=True, revision="e1")
        self.d.snapshot.side_effect = [STATE, STATE, saved, saved, saved]
        self.assertIn("保存確認済み", self.run_turn()[0])
        self.assertIn("登録済み", self.run_turn()[0])
        self.d.write.assert_called_once_with(NOTE)

    def test_changed_revision_and_missing_confirmation(self):
        self.vote.return_value = 1
        self.d.snapshot.side_effect = [STATE, dict(STATE, revision="e2")]
        with self.assertRaises(ValueError):
            self.run_turn()
        self.d.write.assert_not_called()
        self.d.snapshot.side_effect = [STATE, STATE, dict(STATE, present=True, receipt="unrelated")]
        with self.assertRaises(ValueError):
            self.run_turn()
        self.d.write.assert_called_once()

    def test_withdrawal_wins_over_vote_no_physical_delete(self):
        old = dict(STATE, existing=True, revision="e1")
        self.d.snapshot.side_effect = [old, old, dict(STATE, receipt="t1")]
        turn = gateway.answer.Turn("好きな色を忘れて")
        _, turn.mode = self.d.review(turn.question, self.progress.append, turn=turn)
        self.assertEqual(turn.mode, "write")
        self.assertEqual(turn.memory_result, "参照対象から除外")
        choice = {"message": {"content": "<tool_call>example</tool_call>"}}
        gateway.final_reply(choice, turn)
        self.assertIn("外しました", choice["message"]["content"])
        self.d.write.assert_called_once_with("好きな色は撤回")

    def test_write_wire_has_only_subject_and_checked_input(self):
        client = MagicMock()
        response = client.getresponse.return_value
        response.status = 200
        response.read.return_value = b'{"id":"chatcmpl-t1"}'
        with patch("deliberation.http.client.HTTPConnection", return_value=client):
            self.assertEqual(Deliberation(".", "fixture", None, None).write(NOTE), "chatcmpl-t1")
        self.assertEqual(json.loads(client.request.call_args.args[2]), {
            "user":"fixture", "model":"mio", "messages":[{"role":"user", "content": NOTE}]})

    def test_ballot_is_only_one_bounded_digit(self):
        client = MagicMock()
        response = client.getresponse.return_value
        response.status = 200
        with patch("gateway.Local", return_value=client):
            for bad in ("11", "0\n", "save", "0 more text"):
                response.read.return_value = gateway.dump({"content": bad})
                with self.assertRaises(ValueError):
                    gateway.muse_vote("fixture.sock", {})
