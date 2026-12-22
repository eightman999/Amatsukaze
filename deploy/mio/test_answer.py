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

    def test_revise_japanese_or_sentence_count_without_leaking_the_draft(self):
        for q, bad, corrected in [
                ("澪、こんにちは", "空が広hasがっています。", "こんにちは。"),
                ("一文で答えて。", "青です。赤です。", "青と赤です。"),
                ("二文で説明して。", "赤です。", "青もあります。赤もあります。"),
                ("夕焼けの理由を二文で説明して。", "青い光が散乱します。赤い光だけが残ります。",
                 "短い波長の光が強く散乱します。赤や橙の光が相対的に多く届きます。")]:
            with self.subTest(q=q):
                self.turn = Turn(q)
                result = response(bad)
                self.repeat.return_value = response(corrected)
                self.assertEqual(self.apply(result), "revised-keep")
                self.assertNotIn(bad, str(self.repeat.call_args))
                self.assertEqual(result["choices"][0]["message"]["content"], corrected)

    def test_review_factual_contradiction_despite_high_overlap(self):
        self.turn = Turn("虹ができる仕組みを説明して。")
        self.team.vote.side_effect = [1, 0]
        result = response("太陽光は白い光ではなく、その白い光が分かれます。")
        self.repeat.return_value = response("太陽光は水滴で屈折と反射をし、波長ごとに異なる角度で出ます。")
        self.assertEqual(self.apply(result), "revised-keep")
        self.assertIn("矛盾", self.repeat.call_args.args[0]["messages"][-1]["content"])

    def test_prose_review_preserves_technical_names_and_non_chat_lanes(self):
        for q, good in [
                ("短い説明を一文で。", "APIの速度は1.5倍です。"),
                ("英文のhasを説明して", "英語のhasは動詞です。"),
                ("二文以内で説明して", "短い例です。"),
                ("一文字で", "あ"),
                ("仕組みを説明して", "赤い光だけが残るわけではありません。"),
                ("コードについて", "例は " + chr(96) + "広hasが" + chr(96) + " です。")]:
            self.assertIsNone(answer.prose_issue(Turn(q), good))
        self.assertIsNone(answer.prose_issue(Turn("一文で", "recall"), "原文。続き。"))
        self.assertIsNone(answer.prose_issue(Turn("一文で", tool="log"), "ログ。続き。"))

    def test_second_bad_draft_is_withheld(self):
        self.turn = Turn("一文で答えて。")
        self.repeat.return_value = response("お答えします。わかりません。")
        self.assertEqual(self.apply(response("こんにちは。どうも。")), "abstain")
        self.repeat.assert_called_once()

    def test_japanese_wording_is_checked_before_display_on_both_attempts(self):
        self.turn = Turn("所要時間を説明して。")
        original = "移動の所需時間は30分です。"
        expected = "移動の所要時間は30分です。"
        result = response(original)
        self.assertEqual(self.apply(result), "keep")
        self.assertEqual(result["choices"][0]["message"]["content"], expected)
        self.assertEqual(self.assess.call_args.args[-1], expected)
        self.assertEqual(self.team.rank.call_args.args[-1][0], expected)
        self.assertEqual(answer.japanese_wording(self.turn, "総所需時間と費用は？"), "総所要時間と費用は？")
        self.assertEqual(answer.japanese_wording(self.turn, "「所需時間は？」と聞くと、所需時間は30分です。"),
                         "「所需時間は？」と聞くと、所要時間は30分です。")
        self.assertIn(expected, self.team.vote.call_args.args[0]["prompt"])
        self.repeat.assert_not_called()
        result = response("時間は同じです、そして変わります。")
        self.repeat.return_value = response(original)
        self.assertEqual(self.apply(result), "revised-keep")
        self.assertEqual(self.assess.call_args.args[-1], expected)
        self.assertEqual(result["choices"][0]["message"]["content"], expected)
        self.assertNotIn("そして変わります", str(self.repeat.call_args))
        self.assertNotIn("tools", self.repeat.call_args.args[0])

    def test_japanese_prose_review_separates_grammar_from_factual_answers(self):
        q = Turn("理由を一文で言い直して。")
        for draft in ("必要です、そして次に進みます。", "先に着く、着く所需時間は短い。",
                      "先に着きます、所要時間は短いです。",
                      "粒子は光の波長にはるかに小さい。", "値は大きい、そのように変化します。"):
            with self.subTest(draft=draft):
                self.assertEqual(answer.prose_issue(q, draft), "FLUENCY")
        for draft in ("美しく、そして速く動くからです。", "「青です、そして」は不自然です。",
                      "最短距離は1.5 kmなので、歩くと約20分です。", "短い、という指摘は正しいです。"):
            self.assertIsNone(answer.prose_issue(q, draft))

    def test_preserve_quoted_terms_and_non_chat_data(self):
        for turn in (Turn("旅の時間は？", "recall", ROW), Turn("時間は？", tool="result"),
                     Turn("原文のまま返して"), Turn("所需時間の読みは？"), Turn("中国語に訳して"),
                     Turn("誤用の例を一文で作って。"), Turn("例文を挙げて。"),
                     Turn("時間は？", expected_ids=("a", "b")), Turn("Explain the time")):
            self.assertEqual(answer.japanese_wording(turn, "所需時間は5分です。"), "所需時間は5分です。")
        for value in ("「所需時間は5分です」", "例は\x60所需時間\x60です。", "所需時間.csv",
                      "‘所需時間は5分’と書いてある。", "「所需時間は5分です。", "@所需時間は5分です。",
                      "name_所需時間はそのままです。", "https://example.org/所需時間です"):
            self.assertEqual(answer.japanese_wording(Turn("時間は？"), value), value)

    def test_explanation_retries_malformed_verbs_without_modifying_quoted_text(self):
        self.turn = Turn("理由を短く説明して。")
        for draft in ("強さが変わるンのは温度が違うからです。", "光が散られやすいからです。",
                      "2000メートルの1500メートルの方が長いです。",
                      "同じ距離を進るときは、所需の時間が変わります。", "所需の時間は同じです。"):
            with self.subTest(draft=draft):
                self.assertEqual(answer.prose_issue(self.turn, draft), "FLUENCY")
                self.assertIsNone(answer.prose_issue(self.turn, f"「{draft}」という表現です。"))
                self.assertIsNone(answer.prose_issue(self.turn, chr(96) + draft + chr(96)))
                self.assertIsNone(answer.prose_issue(Turn("原文の表現を説明して。"), draft))
        usage = Turn("進らないと進まないの違いを説明して。")
        self.assertIsNone(answer.prose_issue(usage, "進らないは誤用です。"))
        self.assertEqual(answer.prose_issue(usage, "進らないは誤用で、進るが正しいです。"), "FLUENCY")
        for good in ("光が強く散乱されるからです。", "同じ距離を進むのにかかる時間です。", "ミシンの使い方です。",
                     "1500メートルより2000メートルの方が長いです。", "全長10mのロープの方が長いです。"):
            self.assertIsNone(answer.prose_issue(self.turn, good))
        self.repeat.return_value = response("空気中の分子が光を散乱させるからです。")
        self.assertEqual(self.apply(response("散られやすいからです。")), "revised-keep")
        self.assertIn("活用", self.repeat.call_args.args[0]["messages"][-1]["content"])
        self.repeat.assert_called_once()

    def test_unrequested_multiplier_does_not_replace_a_qualitative_comparison(self):
        q = "前の回答でどちらが長い？誤りがあれば直して。"
        text = "前者が数百倍長いです。"
        self.turn = Turn(q, previous_reply="前者が長いです。")
        self.repeat.return_value = response("前者のほうが長いです。")
        self.assertEqual(self.apply(response(text)), "revised-keep")
        self.assertIn("倍率", self.repeat.call_args.args[0]["messages"][-1]["content"])
        for turn in (Turn(q, previous_reply=text), Turn("何倍？" + q, previous_reply="前者です。"),
                     Turn(q, tool="written", previous_reply="前者です。")):
            self.assertIsNone(answer.prose_issue(turn, text))
        self.assertIsNone(answer.prose_issue(self.turn, "「数百倍」は未確認です。"))

    def test_local_word_choice_protects_literal_and_language_requests(self):
        jp = Turn("友人を誘う一言を考えて。")
        self.assertEqual(answer.prose_issue(jp, "空が clear なら行こう。"), "LANGUAGE")
        self.assertIsNone(answer.prose_issue(Turn("英語で一言を考えて。"), "空が clear なら行こう。"))
        self.assertIsNone(answer.prose_issue(jp, "「空が clear なら行こう」と言われた。"))
        self.assertEqual(answer.prose_issue(Turn("蒸発の理由は？"), "水蒸になる。"), "FLUENCY")
        self.assertIsNone(answer.prose_issue(Turn("蒸発の理由は？"), "水蒸気になる。"))

    def test_qualitative_comparison_check_scope(self):
        q = "前の説明ではどちらが大きい？誤りがあれば直して。"
        turn = Turn(q, previous_reply="風船が膨らみます。")
        self.assertTrue(answer.comparison_check(turn))
        self.assertTrue(answer.comparison_check(Turn("前の説明で千の方が一より長い？誤りがあれば直して。",
                                                    previous_reply="単位が異なります。")))
        self.assertIsNone(answer.prose_issue(turn, "直径は約0.3メートルです。"))
        self.assertIsNone(answer.prose_issue(turn, "前者のほうが大きいです。"))
        self.assertIsNone(answer.prose_issue(Turn(q, previous_reply="直径は0.3m。"), "直径は0.3mです。"))
        self.assertFalse(answer.comparison_check(Turn(q)))
        for other in (Turn(q, "recall", ROW), Turn(q, tool="result"), Turn("数値で" + q),
                      Turn("前の説明だとやり方が大きい問題ですね。誤りがあれば直して。"),
                      Turn("何センチかも教えて。" + q), Turn("どれぐらいかも知りたい。" + q),
                      Turn("理由も説明して。" + q), Turn("原文のまま" + q)):
            other.previous_reply = "前の回答。"
            self.assertFalse(answer.comparison_check(other))

    def test_short_corrections_only_ask_for_units_when_comparing_quantities(self):
        for question, units in (("前の説明の誤字を一文で訂正して。", False),
                                ("さっきの説明に誤りがあれば直して。", False),
                                ("前の説明ではどちらが長い？誤りがあれば直して。", True)):
            rows = [USER, dict(role="assistant", content="直前の回答。"), dict(USER, content=question)]
            last = answer.prepare_explanation(Turn(question), dict(REQUEST, messages=rows))["messages"][-1]
            self.assertIn("正しければ根拠", last["content"])
            self.assertIn("文数", last["content"])
            self.assertEqual("単位" in last["content"], units)
            self.assertEqual("概算値" in last["content"], units)

    def test_comparison_rechecks_prior_claim_without_using_it_as_evidence(self):
        self.turn = Turn("どちらが大きい？誤りがあれば一文で訂正して。")
        prior = "Aの方が大きい。" + "あ" * 700
        rows = [dict(USER, content="大きさは？"), dict(role="assistant", content=prior),
                dict(USER, content=self.turn.question)]
        prepared = answer.prepare_explanation(self.turn, dict(REQUEST, messages=rows))
        self.assertIn("大小", prepared["messages"][-1]["content"])
        self.assertEqual(rows[-1]["content"], self.turn.question)
        self.assertLess(len(self.turn.previous_reply), len(prior))
        self.team.vote.side_effect = [1, 0]
        result = response("Bの方が大きく、前の回答は正しい。")
        self.repeat.return_value = response("先ほどは逆で、Bの方が大きいです。")
        self.assertEqual(self.apply(result), "revised-keep")
        prompt = self.team.vote.call_args_list[0].args[0]["prompt"]
        self.assertIn("Aの方が大きい", prompt)
        self.assertIn('"資料":""', prompt)
        self.assertNotIn("Aの方が大きい", str(self.progress))

    def test_local_guidance_excludes_tool_history_memory_and_unrelated_turns(self):
        q = "前の説明は正しい？"
        for turn in (Turn(q, "recall", ROW), Turn(q, tool="result"),
                     Turn("コードの誤りを直して。"), Turn("挨拶しよう")):
            self.assertIs(answer.prepare_explanation(turn, REQUEST), REQUEST)
        turn = Turn(q)
        rows = [USER, ASSISTANT, RESULT, dict(role="assistant", content="previous tool summary"),
                dict(USER, content=q)]
        answer.prepare_explanation(turn, dict(REQUEST, messages=rows))
        self.assertIsNone(turn.previous_reply)

    def test_text_only_repair_requires_a_plain_followup(self):
        for q, check, direct in (("正しいデータ形式は？", False, False),
                                 ("言い換えの意味は？", False, False),
                                 ("さっきの説明を一文で言い直して。", True, True),
                                 ("さっきの説明を検索してから訂正して。", True, False)):
            with self.subTest(question=q):
                turn = Turn(q)
                rows = [USER, dict(role="assistant", content="earlier"), dict(USER, content=q)]
                answer.prepare_explanation(turn, dict(REQUEST, messages=rows))
                self.assertEqual(bool(turn.previous_reply), check)
                self.assertEqual(answer.correction_only(turn), direct)

    def test_one_sentence_causal_correction_keeps_both_requirements(self):
        self.turn = Turn("今の説明は正しい？その理由を一文で言い直して。")
        rows = [USER, dict(role="assistant", content="前の主張。"), dict(USER, content=self.turn.question)]
        body = answer.prepare_explanation(self.turn, dict(REQUEST, messages=rows))
        self.assertIn(answer.REWRITE_GUIDANCE, body["messages"][-1]["content"])
        self.assertEqual(body["messages"][-1]["content"].count(answer.REWRITE_GUIDANCE), 1)
        self.assertNotIn("倍率", body["messages"][-1]["content"])
        self.assertNotIn("回答の構成", rows[-1]["content"])
        self.assertEqual(answer.prose_issue(self.turn, "途中で切れた回答"), "SENTENCES")
        self.assertEqual(answer.prose_issue(self.turn, "先の説明は逆でした。"), "PRECISION")
        self.team.vote.side_effect = [1, 0]
        result = response("温度が下がったためです。")
        self.repeat.return_value = response("先の説明は逆で、温度が下がったためです。")
        self.assertEqual(self.apply(result), "revised-keep")
        self.assertIn("理由を落とし", self.team.vote.call_args.args[0]["prompt"])
        self.assertIn(answer.REWRITE_GUIDANCE, self.repeat.call_args.args[0]["messages"][-1]["content"])

    def test_constrained_generation_has_a_narrow_scope_and_respects_client_limit(self):
        question = "前の回答は正しい？理由を一文で言い直して。"
        for turn in (Turn(question), Turn(question, "recall", ROW), Turn(question, tool="log"),
                     Turn(question.replace("一文", "二文"), previous_reply="a"),
                     Turn(question.replace("理由を", "要点を"), previous_reply="a"),
                     Turn(question.replace("理由を", "理由を先に"), previous_reply="a"),
                     Turn(question.replace("言い直して", "説明して"), previous_reply="a"),
                     Turn("英語で" + question, previous_reply="a"),
                     Turn("句読点なしで" + question, previous_reply="a")):
            params = {"n_predict": 500}
            answer.constrain_rewrite(turn, params)
            self.assertEqual(params, {"n_predict": 500})
        for limit in (64, 4096):
            params = {"n_predict": limit}
            answer.constrain_rewrite(Turn(question, previous_reply="a"), params)
            self.assertIn("ため", params["grammar"])
            self.assertNotIn('"、"', params["grammar"])
            self.assertNotIn('"ほど"', params["grammar"])
            self.assertIn('"ので"', params["grammar"])
            self.assertEqual(params["n_predict"], min(limit, 384))
        for params in ({}, {"n_predict": -1}):
            answer.constrain_rewrite(Turn(question, previous_reply="a"), params)
            self.assertEqual(params["n_predict"], 384)

    def test_unsupported_repair_abstains_once_without_showing_failed_draft(self):
        self.turn = Turn("一文で言い直して。")
        result = response("不採用。二文。")
        self.repeat.side_effect = gateway.UnsupportedTemplate("unsupported assistant template")
        self.assertEqual(self.apply(result), "abstain")
        self.repeat.assert_called_once()
        self.assertNotIn("不採用", str(result))
        self.assertEqual(result["choices"][0]["finish_reason"], "stop")
        self.assertNotIn("tools", self.repeat.call_args.args[0])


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
