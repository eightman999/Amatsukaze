"""Deterministic end-to-end checks for the answer gate. No live accounts or model."""
import json
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

import gateway
import answer
from answer import Turn
from test_gateway import REQUEST, USER, ASSISTANT, RESULT, CALL, draft

OK = {"reason": "NONE", "overlap": 25}
BLOCK = {"reason": "GROUNDING", "overlap": 90}
ROW = {"key": "好きな色", "id": "e1", "text": "私の好きな色は若草色です"}


def response(value):
    return gateway.complete(REQUEST, {"choices": [{"message": {"content": value},
                                                   "finish_reason": "stop"}],
                                      "usage": {"completion_tokens": 7}})


class Decisions(unittest.TestCase):
    def setUp(self):
        self.team = MagicMock()
        self.team.rank.return_value = [0, 1]
        self.team.vote.return_value = 0
        self.team.snapshot.return_value = {"candidates": [ROW]}
        self.turn = Turn("雑談しよう")
        self.repeat = MagicMock()
        self.progress = []
        self.patch = patch("answer.assess", return_value=OK)
        self.assess = self.patch.start()
        self.addCleanup(self.patch.stop)

    def apply(self, result):
        return gateway.reviewed_answer(self.team, self.turn, REQUEST, result,
                                       self.repeat, self.progress.append)

    def test_every_reviewer_sees_draft_without_leaking_it_to_progress(self):
        draft_text = "a"*1200 + "unique-middle" + "b"*1200
        self.assertEqual(self.apply(response(draft_text)), "keep")
        self.assess.assert_called_once_with(self.team.root, self.turn, draft_text)
        self.assertEqual(len(self.team.rank.call_args_list), 3)
        self.assertEqual(self.team.rank.call_args.args[1][0], draft_text)
        params = self.team.vote.call_args.args[0]
        self.assertEqual(params["n_predict"], 1)
        self.assertIn("unique-middle", params["prompt"])
        self.assertNotIn("unique-middle", str(self.progress))
        self.team.write.assert_not_called()

    def test_unsupported_claim_repaired_once_without_tools_or_memory(self):
        self.assess.side_effect = [BLOCK, OK]
        self.turn.tool = "Error: unavailable"
        result = response("成功しました")
        self.repeat.return_value = response("実行結果を確認できません")
        self.assertEqual(self.apply(result), "revised-keep")
        self.assertEqual(result["choices"][0]["message"]["content"], "実行結果を確認できません")
        self.assertEqual(result["usage"]["completion_tokens"], 14)
        params = self.repeat.call_args.args[0]
        self.assertNotIn("tools", params)
        self.assertNotIn("成功しました", str(params))
        self.team.write.assert_not_called()
        self.assertEqual(self.team.vote.call_count, 2)
        self.assertEqual(self.team.rank.call_count, 2)

    def test_disagreement_is_meaningful_but_similarity_alone_is_not_a_veto(self):
        self.team.rank.return_value = [1, 0]
        self.assertEqual(self.apply(response("first")), "keep")
        self.team.vote.return_value = 1
        self.repeat.return_value = response("second")
        result = response("first")
        self.assertEqual(self.apply(result), "abstain")
        self.repeat.assert_called_once()
        self.assertNotIn("first", str(result))
        self.assertNotIn("second", str(result))

    def test_memory_conflict_uses_only_a_current_reference(self):
        self.turn = Turn("好きな色は何だっけ？", "recall", ROW)
        self.assess.return_value = BLOCK
        result = response("青")
        self.assertEqual(self.apply(result), "reference")
        self.assertEqual(result["choices"][0]["message"]["content"], "若草色")
        for rows in ([], [dict(ROW, id="other")]):
            self.team.snapshot.return_value = {"candidates":rows}
            result = response("若草色")
            self.assertEqual(self.apply(result), "abstain")
            self.assertNotIn("若草色", str(result))
        self.repeat.assert_not_called()

    def test_tool_call_is_not_a_final_answer(self):
        result = gateway.complete(REQUEST, draft([CALL]))
        result["choices"][0]["message"]["content"] = "unverified"
        self.assertEqual(self.apply(result), "tool")
        message = result["choices"][0]["message"]
        self.assertEqual(message["content"], "")
        self.assertEqual(message["tool_calls"], [CALL])
        self.team.vote.assert_not_called()
        self.repeat.assert_not_called()

    def test_invalid_review_replies_never_approve(self):
        self.team.rank.return_value = [0, 0]
        with self.assertRaises(ValueError):
            self.apply(response("sample"))
        self.team.rank.return_value = [0, 1]
        self.team.vote.return_value = 3
        with self.assertRaises(ValueError):
            self.apply(response("sample"))

    def test_memory_vote_is_deferred_when_there_are_no_candidates(self):
        team = gateway.Deliberation(Path("."), "qa", self.team.rank, self.team.vote)
        team.snapshot = MagicMock(return_value={"safe":True, "recall":False, "candidates":[]})
        self.assertEqual(team.review("こんにちは", self.progress.append, turn=self.turn), ("", "direct"))
        self.team.vote.assert_not_called()
        team.snapshot.assert_called_once()

    def test_noninteractive_requests_cannot_enable_review(self):
        headers = {"x-opencode-session-id":"test"}
        self.assertTrue(answer.is_turn(REQUEST, headers))
        self.assertFalse(answer.is_turn(REQUEST, {}))
        for change in ({"tools":[]}, {"user":"unknown"}, {"tool_choice":"required"}):
            self.assertFalse(answer.is_turn(dict(REQUEST, **change), headers))

    def test_fast_path_scopes_and_preserves_tool_continuations(self):
        self.assertTrue(answer.direct_text("おはよう", "direct", [USER]))
        for q in ("天気を調べて", "readで読んで", "コードを見て一言で答えて", "このファイルを編集"):
            self.assertFalse(answer.direct_text(q, "direct", [USER]))
        query = "一度readを使い、値のみ答えて"
        self.assertTrue(answer.direct_text(query, "off", [USER, ASSISTANT, RESULT]))
        self.assertFalse(answer.direct_text(query+"次にテストを実行", "off", [USER, ASSISTANT, RESULT]))
        self.assertFalse(answer.direct_text(query, "off", [
            USER, ASSISTANT, dict(RESULT, content="Error: missing")]))

    def test_cold_input_is_distinct_from_missing_cache_metrics(self):
        raw = dict(stop=True, stop_type="eos", content="回答", tokens_evaluated=8, tokens_predicted=2)
        gateway.native_result(raw, self.progress.append)
        self.assertEqual(self.progress, [])
        gateway.native_result(dict(raw, timings={"cache_n": 0}), self.progress.append)
        self.assertEqual(self.progress, ["共通入力 0 トークン再利用"])

    def test_native_protocol_and_private_fields(self):
        raw = dict(stop=True, stop_type="eos", content="回答", tokens_evaluated=8,
                   tokens_predicted=2, timings={"cache_n":4}, prompt="private")
        value = gateway.native_result(raw, self.progress.append)
        self.assertEqual(value["usage"]["total_tokens"], 10)
        self.assertNotIn("private", str(value))
        for change in ({"stop":False}, {"stop_type":"abort"}, {"content":"<|start|>assistant"},
                       {"content":"<think>private"}, {"content":"<atem:tool>"}):
            with self.assertRaises(ValueError):
                gateway.native_result(dict(raw, **change), self.progress.append)
        client = MagicMock()
        reply = client.getresponse.return_value
        reply.status = 200
        reply.read.return_value = json.dumps({"prompt":"bad template"}).encode()
        with patch("gateway.Local", return_value=client), self.assertRaises(ValueError):
            gateway.render_text("fixture", REQUEST)
        client.close.assert_called_once()
