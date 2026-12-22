"""Protocol and routing tests. No model, credentials, SSH or production DB needed."""
import copy
import hashlib
import json
import io
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

import gateway
from answer import Turn, ballot
from context import select
from minidora_mcp import handle
from tunnel import render

USER = {"role": "user", "content": "sample"}
TOOL = {"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}
CALL = {"type": "function", "id": "t1", "function": {"name": "read", "arguments": '{"path":"sample.txt"}'}}
ASSISTANT = {"role": "assistant", "content": None, "tool_calls": [CALL]}
RESULT = {"role": "tool", "tool_call_id": "t1", "content": "mio: tool output"}
REQUEST = {"model": "mio", "messages": [USER], "tools": [TOOL]}
CATALOG = """<available_skills>
  <skill>
    <id>example</id>
    <name>example</name>
    <description>A test skill.</description>
  </skill>
</available_skills>"""
INSTRUCTIONS = ("Skills provide specialized instructions and workflows for specific tasks.\n"
                "Use the skill tool to load a skill when a task matches its description.\n"
                + CATALOG + "\n\nInstructions from: AGENTS.md\nKeep local edits.")
ENV = """

Today's date: Monday

Here is some useful information about the environment you are running in:
<env>
  Working directory: /work/one
  Workspace root folder: /work/one
  Is directory a git repo: no
  Platform: darwin
</env>
More instructions."""
SYSTEM = {"role": "system", "content": INSTRUCTIONS + ENV}
HELLO = dict(USER, content="こんにちは。一言だけ返して。")


def draft(calls):
    return {"choices": [{"finish_reason": "stop", "message": {
        "role": "assistant", "reasoning_content": "private", "content": "", "tool_calls": calls}}],
        "usage": {"completion_tokens": 20}}


class Protocol(unittest.TestCase):
    @patch("gateway.Local")
    def test_qwen4_prefilled_thinking_tag_is_closed_once(self, local):
        response = local.return_value.getresponse.return_value
        response.status = 200
        assistant = "history<|im_start|>assistant"
        for suffix in ("", "\n", "\n<think>", "\n<think>\n"):
            response.read.return_value = gateway.dump({"prompt": assistant + suffix})
            params = gateway.render_text("test", {"max_tokens": 42}, dual_slot=True)
            self.assertEqual(params["prompt"], assistant + "\n<think>\n\n</think>\n")
            self.assertEqual(params["id_slot"], 0)
            self.assertEqual(params["n_predict"], 42)
        for invalid in ("<think>", assistant + "\n<think>private", "<|im_start|>user\n<think>"):
            response.read.return_value = gateway.dump({"prompt": invalid})
            with self.assertRaises(gateway.UnsupportedTemplate):
                gateway.render_text("test", {"max_tokens": 42})

    def test_tool_round_trip(self):
        body, memory = gateway.prepare(dict(REQUEST, messages=[
            {"role": "system", "content": "client instructions"}, USER, ASSISTANT, RESULT]), None)
        self.assertFalse(memory)
        self.assertIn("client instructions", body["messages"][0]["content"])
        self.assertEqual(body["messages"][-1], RESULT)
        self.assertEqual(body["messages"][-2]["tool_calls"], [CALL])
        self.assertEqual(body["tools"], [TOOL])
        self.assertNotIn("reasoning_content", body["messages"][-2])

    def test_multiple_calls_and_sse(self):
        response = gateway.complete(REQUEST, draft([CALL, dict(CALL, id="second")]))
        self.assertNotIn("private", json.dumps(response))
        chunks = list(gateway.chunks(response, True))
        self.assertEqual(chunks[-1], b"[DONE]")
        events = [json.loads(chunk) for chunk in chunks[:-1]]
        calls = [e["choices"][0]["delta"]["tool_calls"][0] for e in events[1:3]]
        self.assertEqual([c["index"] for c in calls], [0, 1])
        self.assertEqual([c["id"] for c in calls], ["t1", "second"])
        self.assertEqual(events[-2]["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(events[-1]["usage"]["completion_tokens"], 20)

    def test_fail_closed(self):
        for bad in ([CALL, CALL], [dict(CALL, function=dict(CALL["function"], name="shell"))],
                    [dict(CALL, function=dict(CALL["function"], arguments="{"))],
                    [dict(CALL, function=dict(CALL["function"], arguments="[]"))]):
            with self.assertRaises(ValueError):
                gateway.complete(REQUEST, draft(bad))
        partial = draft([CALL])
        partial["choices"][0]["finish_reason"] = "length"
        with self.assertRaises(ValueError):
            gateway.complete(REQUEST, partial)
        for messages in ([RESULT], [USER, ASSISTANT], [USER, ASSISTANT, dict(RESULT, tool_call_id="orphan")],
                         [USER, ASSISTANT, USER], [USER, ASSISTANT, RESULT, RESULT]):
            with self.assertRaises(ValueError):
                gateway.conversation(messages)

    def test_explicit_memory_projection(self):
        req = dict(REQUEST, messages=[USER, ASSISTANT, RESULT, dict(USER, content="mio: 確認")])
        body, memory = gateway.prepare(req, None)
        self.assertTrue(memory)
        self.assertEqual(body, {"model": "mio", "messages": [{"role": "user", "content": "確認"}]})
        with self.assertRaises(ValueError):
            gateway.prepare(dict(REQUEST, messages=[dict(USER, content="mio: ")]), None)

    def test_turn_budget_preserves_complete_tool_chains(self):
        old = dict(USER, content="a" * 10000)
        relevant = dict(USER, content="b" * 10000)
        rows = [old, relevant, ASSISTANT, RESULT, USER, USER]
        picked = select(rows, lambda q, docs: [1, 0])
        self.assertEqual(picked, rows[1:])
        self.assertEqual(gateway.conversation(picked)[1]["tool_calls"], [CALL])

    def test_instructions_survive_omitted_turn(self):
        messages = gateway.conversation([dict(USER, content="x" * 18000),
                                         {"role": "developer", "content": "keep me"}, USER, USER])
        kept = select(messages, lambda q, docs: [0])
        self.assertEqual(kept, [{"role": "system", "content": "keep me"}, USER, USER])
        self.assertEqual(select([USER, USER, USER], None), [USER, USER, USER])

    def test_tool_choice(self):
        with self.assertRaises(ValueError):
            gateway.prepare(dict(REQUEST, tools=[], tool_choice="required"), None)
        choice = {"type": "function", "function": {"name": "write"}}
        body, _ = gateway.prepare(dict(REQUEST, tools=[TOOL, choice], tool_choice=choice), None)
        with self.assertRaises(ValueError):
            gateway.complete(body, draft([CALL]))
        result = draft([])
        result["choices"][0]["message"]["content"] = "no call"
        with self.assertRaises(ValueError):
            gateway.complete(dict(REQUEST, tool_choice="required"), result)

    def test_visible_answer_only(self):
        raw = draft([])
        raw["choices"][0]["message"]["content"] = "answer"
        resp = gateway.complete(REQUEST, raw)
        self.assertNotIn("private", json.dumps(resp))
        self.assertEqual(resp["choices"][0]["message"]["content"], "answer")
        for invalid in ("", "<think>text", "<|start|>assistant"):
            raw["choices"][0]["message"]["content"] = invalid
            with self.assertRaises(ValueError):
                gateway.complete(REQUEST, raw)

    def test_disallow_unscoped_inputs(self):
        for invalid in ({"model": "other"}, {"n": 2}, {"stream": "yes"}, {"max_tokens": -4},
                        {"tool_choice": {"type": "function", "function": {"name": "other"}}}):
            with self.assertRaises(ValueError):
                gateway.prepare(dict(REQUEST, **invalid), None)
        with self.assertRaises(ValueError):
            gateway.loads('{"model":"a","model":"b"}')

    def test_mcp(self):
        self.assertIsNone(handle({"method": "notifications/initialized"}))
        req = dict(id=2, method="tools/call", params=dict(name="minidora_rank", arguments={}))
        with patch("minidora_mcp.rank", return_value=[1, 0]):
            result = handle(req)["result"]["content"][0]
            self.assertEqual(json.loads(result["text"]), {"indices": [1, 0]})
        self.assertIn("error", handle(dict(req, method="not_a_method")))

    def test_tunnel_scope(self):
        args = render("my-server", "1501")["ProgramArguments"]
        self.assertIn("StrictHostKeyChecking=yes", args)
        self.assertIn("127.0.0.1:18768:/run/user/1501/mio-swarm/api.sock", args)
        for host in ("-F", "host name", "other;cmd"):
            with self.assertRaises(ValueError):
                render(host, "1501")


class Prefix(unittest.TestCase):
    def prepare(self, *rows):
        return gateway.prepare(dict(REQUEST, messages=list(rows), parallel_tool_calls=False), None)[0]

    def test_changed_workspaces_keep_all_instructions_and_current_environment(self):
        for platform in ("darwin", "linux", "win32"):
            env = ENV.replace("darwin", platform).replace("/work/one", "/work/" + platform)
            body = self.prepare(dict(SYSTEM, content=INSTRUCTIONS + env), USER, ASSISTANT, RESULT)
            original = copy.deepcopy(body)
            split = gateway.stable_prefix(body, Turn("sample", mode="off"))
            self.assertEqual(body, original)
            self.assertEqual(split["messages"][:2], [
                dict(role="system", content=gateway.POLICY + "\n\n" + INSTRUCTIONS),
                dict(role="system", content=env)])
            self.assertEqual(dict(split, messages=body["messages"][:1] + split["messages"][2:]), body)
            self.assertIs(gateway.stable_prefix(split, Turn("sample", mode="off")), split)

    def test_local_prose_compacts_only_text_only_corrections(self):
        q = "前の大小関係は正しい？理由を一文で言い直して。"
        turn = Turn(q)
        initial = self.prepare(SYSTEM, USER, dict(role="assistant", content="前の回答。"), dict(USER, content=q))
        split = gateway.stable_prefix(initial, turn)
        body = gateway.answer.prepare_explanation(turn, split)
        original = copy.deepcopy(body)
        prose = gateway.local_prose(body, turn)
        self.assertEqual(original, body)
        self.assertEqual(prose["messages"][0]["content"], initial["messages"][0]["content"].replace(CATALOG, ""))
        self.assertEqual(prose["messages"][1:], body["messages"][2:])
        self.assertIn("どちらが大きいか", prose["messages"][-1]["content"])
        self.assertEqual(prose["reasoning_effort"], "high")
        self.assertTrue(set(prose).isdisjoint({"tools", "tool_choice", "parallel_tool_calls"}))
        for alt in (dict(body, max_tokens=128), dict(body, tool_choice="required"),
                    dict(body, messages=[*body["messages"][:2], USER, ASSISTANT, RESULT, *body["messages"][2:]]),
                    dict(body, messages=[SYSTEM, *body["messages"][2:]]),
                    dict(body, messages=[body["messages"][0], dict(role="system", content="other"), *body["messages"][2:]])):
            self.assertIs(gateway.local_prose(alt, turn), alt)
        for prefix in ("ログの", "テストの", "この設定の", "ファイルの"):
            self.assertIs(gateway.local_prose(body, Turn(prefix + q, previous_reply="先の説明。")), body)

    def test_local_explanation_excludes_operational_and_ambiguous_requests(self):
        for q, high in (("ローカルのみで、氷が浮く理由を子どもにもわかるように二文で説明して。", True),
                        ("ローカルだけで、友だちを誘う一言を考えて。", True),
                        ("ローカルのみで、氷が浮く理由を説明して。", False),
                        ("ローカルだけで、資料を小学生にもわかるように解説して。", False),
                        ("ローカルだけで、天気予報を伝える一言を考えて。", False),
                        ("ローカルのみで、明日の予定を子どもにもわかるように説明して。", False),
                        ("ローカルのみで、会議の延期理由を子どもにもわかるように説明して。", False),
                        ("ローカルだけで、昨夜の出来事を子どもにもわかるように説明して。", False),
                        ("ローカルだけで、今日の天気が崩れた理由を説明して。", False),
                        ("ローカルのみで、使えるツールの一覧を説明して。", False),
                        ("ローカルのみで、エラーの理由を説明して。", False),
                        ("ローカルのみで、原文を引用して説明して。", False),
                        ("氷が浮く理由を説明して。", False)):
            with self.subTest(q=q):
                turn = Turn(q)
                body = gateway.stable_prefix(self.prepare(SYSTEM, dict(USER, content=q)), turn)
                new = gateway.local_prose(body, turn)
                self.assertEqual(new["reasoning_effort"], "high" if high else "low")
                if high:
                    self.assertNotIn("tools", new)
                    self.assertIn(q, new["messages"][-1]["content"])
                else:
                    self.assertIs(new, body)
                self.assertEqual(body["messages"][-1]["content"], q)

    def test_only_standalone_greeting_can_skip_discovery(self):
        original = self.prepare(SYSTEM, HELLO)
        greeting = gateway.stable_prefix(original, Turn(HELLO["content"]))
        self.assertTrue(set(greeting).isdisjoint({"tools", "tool_choice", "parallel_tool_calls"}))
        self.assertEqual(greeting["messages"][0]["content"],
                         original["messages"][0]["content"].replace(CATALOG, "").removesuffix(ENV))
        self.assertEqual(greeting["messages"][1:], [dict(role="system", content=ENV), HELLO])
        self.assertIn("tools", original)
        with self.assertRaises(ValueError):
            gateway.complete(greeting, draft([CALL]))
        for mode, rows in [("direct", [USER, dict(role="assistant", content="ok"), HELLO]),
                           ("direct", [dict(USER, content="こんにちは。read a.py")]),
                           ("direct", [dict(USER, content="こんにちは" + "！" * 90)]),
                           ("direct", [dict(USER, content="英語に訳して")]),
                           ("unavailable", [HELLO]), ("recall", [HELLO])]:
            body = gateway.stable_prefix(self.prepare(SYSTEM, *rows), Turn(rows[-1]["content"], mode))
            self.assertIn(CATALOG, body["messages"][0]["content"])
            self.assertEqual(body["tools"], [TOOL])

    def test_review_only_confirms_exact_current_basename_without_parent_path(self):
        question = "作業ディレクトリの名前だけで答えて。"
        for platform, cwd in (("darwin", "/private/one"), ("linux", "/private/one/"),
                              ("win32", "C:\\private\\one")):
            turn = Turn(question)
            system = dict(SYSTEM, content=INSTRUCTIONS + ENV.replace("/work/one", cwd).replace("darwin", platform))
            gateway.stable_prefix(self.prepare(system, dict(USER, content=question)), turn)
            self.assertEqual(turn.workspace_name, "one")
            review = ballot(turn, "one", "", {}, 0)["prompt"]
            self.assertIn("OpenCode の作業ディレクトリ名", review)
            self.assertNotIn("private", review)
            self.assertNotIn("作業ディレクトリ名", ballot(turn, "two", "", {}, 0)["prompt"])
            turn.question = "What number?"
            self.assertNotIn("作業ディレクトリ名", ballot(turn, "one", "", {}, 0)["prompt"])

    def test_ambiguous_or_non_system_metadata_is_preserved(self):
        for suffix in ("", ENV + ENV, ENV.replace("Working directory", "Other"),
                       ENV.replace("darwin", "unknown"), ENV.replace("</env>", "")):
            body = self.prepare(dict(SYSTEM, content=INSTRUCTIONS + suffix), HELLO)
            self.assertIs(gateway.stable_prefix(body, Turn("こんにちは")), body)
        for body in (self.prepare(dict(USER, content=SYSTEM["content"])),
                     dict(self.prepare(SYSTEM, HELLO), tool_choice="required"),
                     self.prepare(SYSTEM, SYSTEM, HELLO), dict(self.prepare(SYSTEM, HELLO), tools=[])):
            self.assertIs(gateway.stable_prefix(body, Turn("こんにちは")), body)
        for changed in (CATALOG + "\n" + CATALOG, CATALOG.replace("</skill>", "Keep me\n  </skill>")):
            body = self.prepare(dict(SYSTEM, content=INSTRUCTIONS.replace(CATALOG, changed) + ENV), HELLO)
            split = gateway.stable_prefix(body, Turn("こんにちは"))
            self.assertIn(changed, split["messages"][0]["content"])
            self.assertEqual(split["tools"], [TOOL])


class RankAndText(unittest.TestCase):
    question = "mio-swarmのminidora_rankでqueryは「記憶の検索」、candidatesは「予定」「記憶の検索」「箱の色」。indicesの先頭番号だけ答えてください。"
    query = "記憶の検索"
    candidates = ["予定", "記憶の検索", "箱の色"]
    code = ('const res = await tools["mio-swarm"].minidora_rank({\n'
            '  query: "記憶の検索", candidates: ["予定", "記憶の検索", "箱の色"],\n});\nreturn res;')

    def messages(self, code=None, order=(1, 0, 2)):
        fn = dict(name="execute", arguments=json.dumps({"code": code or self.code}))
        return [dict(role="user", content=self.question),
                dict(role="assistant", content="", tool_calls=[dict(CALL, function=fn)]),
                dict(role="tool", tool_call_id=CALL["id"], content=json.dumps({"indices": order}))]

    def match(self, messages, receipts=None):
        if receipts is None:
            receipts = gateway.RankReceipts()
            receipts.record(self.query, self.candidates, [1, 0, 2])
        turn = Turn(self.question, tool=messages[-1]["content"], tool_kind="tool_result", expected_top_index="1")
        return receipts.matches(turn, messages)

    def test_receipt_is_required_scoped_and_single_use(self):
        q = self.question.replace("だけ答えて", "だけを半角数字1文字で答えて")
        self.assertTrue(gateway.answer.minidora_index_request(q))
        self.assertEqual(gateway.answer.extract_verified_top_index(
            q, self.messages()[-1]["content"], "tool_result"), ("1", "verified"))
        receipts = gateway.RankReceipts()
        self.assertFalse(self.match(self.messages(), receipts))
        receipts.record("別件", self.candidates, [1, 0, 2])
        self.assertFalse(self.match(self.messages(), receipts))
        receipts.record(self.query, self.candidates, [1, 0, 2])
        self.assertTrue(self.match(self.messages(), receipts))
        self.assertFalse(self.match(self.messages(), receipts))
        with patch("gateway.time.monotonic", return_value=10):
            receipts.record(self.query, self.candidates, [1, 0, 2])
        with patch("gateway.time.monotonic", return_value=131):
            self.assertFalse(self.match(self.messages(), receipts))

    def test_wrong_call_partial_output_and_unrelated_results_are_rejected(self):
        self.question = "「検証」 " + self.question + "例は「0」です。"
        self.assertTrue(self.match(self.messages()))
        malformed = self.messages()
        malformed[-2]["tool_calls"][0]["function"]["arguments"] = "{"
        self.assertFalse(self.match(malformed))
        for code in (self.code.replace("mio-swarm", "other"), self.code.replace("箱の色", "別件"),
                     self.code.replace("return res", "return other"), "// " + self.code,
                     self.code + " extra();"):
            self.assertFalse(self.match(self.messages(code)))
        for order in ([1, 2, 0], [1, 1, 0], [1, False, 2], [1, 0], [1, 2, 3]):
            self.assertFalse(self.match(self.messages(order=order)))
        messages = self.messages()
        messages[-1]["tool_call_id"] = "other"
        self.assertFalse(self.match(messages))
        messages = self.messages()
        messages[-1]["content"] = '{"indices":[1,0,2],"tied":true}'
        self.assertFalse(self.match(messages))
        messages = self.messages()
        messages[-2]["tool_calls"].append(CALL)
        self.assertFalse(self.match(messages))
        direct = self.messages()
        direct[-2]["tool_calls"][0]["function"] = dict(
            name="mio-swarm_minidora_rank", arguments=json.dumps(dict(query=self.query, candidates=self.candidates)))
        self.assertTrue(self.match(direct))

    def test_quoted_rank_inputs_are_not_field_boundaries(self):
        for left, right in (("「", "」"), ('"', '"')):
            self.query = "queryとcandidatesの書き方"
            self.candidates = ["予定。詳細", "indicesと先頭番号", "query"]
            self.question = ('「補足」minidora_rank の query は「queryとcandidatesの書き方」、'
                             'candidates は「予定。詳細」「indicesと先頭番号」「query」。'
                             'indices の先頭番号だけ答えてください。例は「1」です。')
            self.question = self.question.replace("「", left).replace("」", right)
            code = ('return await tools["mio-swarm"].minidora_rank('
                    '{query:"queryとcandidatesの書き方",candidates:["予定。詳細","indicesと先頭番号","query"]});')
            self.assertTrue(self.match(self.messages(code)))
            self.assertFalse(self.match(self.messages(code.replace("予定。詳細", "予定"))))
        self.assertIsNone(gateway._rank_fields("query「」candidates「A」"))

    def test_only_confirmed_rank_survives_a_soft_vote(self):
        team = MagicMock()
        team.rank.return_value = [1, 0]
        team.vote.return_value = 1
        turn = Turn(self.question, tool_kind="tool_result", expected_top_index="1", rank_confirmed=True)
        with patch("answer.assess", return_value=dict(reason="NONE", overlap=0)) as check:
            self.assertEqual(gateway.answer.decide(team, turn, "1"), ("task", "1"))
            check.assert_called_once()
            team.vote.assert_called_once()
            self.assertNotEqual(gateway.answer.decide(team, turn, "2")[0], "task")
            check.return_value["reason"] = "GROUNDING"
            self.assertEqual(gateway.answer.decide(team, turn, "1")[0], "abstain")
        turn.rank_confirmed = False
        choice = {"message": {"content": "1"}}
        gateway.final_reply(choice, turn)
        self.assertNotIn("1", choice["message"]["content"])

    def test_markup_cannot_become_text_or_a_tool(self):
        for bad in ("<tool_call>\n<function=execute>...</function>\n</tool_call>",
                    "prefix <TOOL_CALL>", "<function=search>", "<parameter=query>"):
            for turn, expected in [(None, "保留"), (Turn("Q", mode="missing"), "記録がありません"),
                                   (Turn("Q", mode="write", memory_result="参照対象から除外"), "外しました")]:
                choice = {"message": {"content": bad}, "finish_reason": "length"}
                gateway.final_reply(choice, turn)
                self.assertIn(expected, choice["message"]["content"])
                self.assertNotIn("<", choice["message"]["content"])
                self.assertNotIn("tool_calls", choice["message"])
                self.assertEqual(choice["finish_reason"], "stop")
        choice = {"message": {"tool_calls": [CALL], "content": "<tool_call>"}, "finish_reason": "tool_calls"}
        gateway.final_reply(choice, None)
        self.assertEqual(choice["message"], {"tool_calls": [CALL], "content": ""})
        choice = {"message": {"content": "Use dict[str, int] and <p>."}}
        gateway.final_reply(choice, None)
        self.assertEqual(choice["message"]["content"], "Use dict[str, int] and <p>.")



class HTTP(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = str(Path(temp.name) / "test.sock")
        server = gateway.Server(self.path, gateway.Handler)
        self.addCleanup(server.server_close)
        server.digest = hashlib.sha256(b"test-token").digest()
        server.rank = lambda q, t: list(range(len(t)))
        self.server = server
        server.subject = None
        server.upstream = self.path + '.upstream'
        self.thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        self.thread.start()
        self.addCleanup(server.shutdown)

    def call(self, path, data=None, token="test-token"):
        conn = gateway.Local("localhost", timeout=2)
        conn.path = self.path
        self.addCleanup(conn.close)
        conn.request("GET" if data is None else "POST", path,
                     None if data is None else json.dumps(data), {"Authorization": "Bearer " + token})
        res = conn.getresponse()
        return res.status, json.loads(res.read())

    @patch("gateway.answer.decide", side_effect=[("retry", "PRECISION"), ("keep", "")])
    def test_local_correction_qwen4_template_rechecks_text_once(self, decide):
        self.server.answers = self.server.stable_prefix = self.server.dual_slot = True
        self.server.review = MagicMock()
        self.server.review.review.return_value = ("", "direct")
        prior = dict(role="assistant", content="Bのほうが長い。")
        question = dict(USER, content="今の説明の大小関係を一文で言い直して。")
        req = dict(REQUEST, messages=[SYSTEM, USER, prior, question])
        client = MagicMock()
        response = client.getresponse.return_value
        response.status = 200
        template = gateway.dump({"prompt": "input<|im_start|>assistant\n<think>"})
        def completion(value):
            return gateway.dump(dict(content=value, stop=True, stop_type="eos",
                                     tokens_evaluated=64, tokens_predicted=8, truncated=False))
        response.read.side_effect = [template, completion("未採用。"), template, completion("Aのほうが長い。")]
        conn = gateway.Local("localhost", timeout=3)
        self.addCleanup(conn.close)
        conn.path = self.path
        with patch("gateway.Local", return_value=client):
            conn.request("POST", gateway.CHAT, gateway.dump(req),
                         {"Authorization": "Bearer test-token", "X-OpenCode-Session-ID": "fixture"})
            res = conn.getresponse()
            self.assertEqual(res.status, 200)
            choice = json.loads(res.read())["choices"][0]
        self.assertEqual(choice["message"], dict(role="assistant", content="Aのほうが長い。"))
        self.assertEqual(decide.call_count, 2)
        self.assertEqual(decide.call_args.args[1].previous_reply, prior["content"])
        calls = client.request.call_args_list
        self.assertEqual([c.args[1] for c in calls], ["/apply-template", "/completion"] * 2)
        for call in calls[1::2]:
            payload = json.loads(call.args[2])
            self.assertNotIn("tools", payload)
            self.assertEqual(payload["id_slot"], 0)
            self.assertEqual(payload["prompt"].count("<think>"), 1)
        self.assertNotIn("未採用", json.dumps(json.loads(calls[2].args[2]), ensure_ascii=False))

    def test_only_retry_rejected_effort(self):
        for status, data, retry in ((400, b"unsupported reasoning_effort", True),
                                    (400, b"invalid context length", False),
                                    (400, b"unsupported template", False),
                                    (500, b"unsupported reasoning_effort", False)):
            reply = MagicMock(status=status)
            reply.read.return_value = data
            self.assertEqual(gateway.unsupported_effort(reply), retry)

    @patch("gateway.answer.decide", side_effect=[("retry", "PRECISION"), ("keep", "")])
    def test_local_causal_chat_keeps_retry_text_only_on_unsupported_effort(self, decide):
        self.server.answers = self.server.stable_prefix = self.server.dual_slot = True
        self.server.review = MagicMock()
        self.server.review.review.return_value = ("", "direct")
        q = dict(USER, content="前の説明は正しい？理由を一文で言い直して。")
        prior = dict(role="assistant", content="前の回答。")
        req = dict(REQUEST, messages=[SYSTEM, USER, prior, q])
        client = MagicMock()
        first, draft_reply, template, final = [MagicMock(status=s) for s in (400, 200, 200, 200)]
        first.read.return_value = b'{"error":{"message":"reasoning_strength high is not supported"}}'
        draft_reply.read.return_value = gateway.dump({"choices": [{
            "message": {"content": "未採用。", "reasoning_content": "internal"}, "finish_reason": "stop"}]})
        template.read.return_value = gateway.dump({"prompt": "input<|im_start|>assistant\n<think>"})
        final.read.return_value = gateway.dump(dict(content="温度が下がったためです。", stop=True, stop_type="eos",
                                                  tokens_evaluated=64, tokens_predicted=8, truncated=False))
        client.getresponse.side_effect = [first, draft_reply, template, final]
        conn = gateway.Local("localhost", timeout=3)
        self.addCleanup(conn.close)
        conn.path = self.path
        with patch("gateway.Local", return_value=client):
            conn.request("POST", gateway.CHAT, gateway.dump(req),
                         {"Authorization": "Bearer test-token", "X-OpenCode-Session-ID": "fixture"})
            res = conn.getresponse()
            self.assertEqual(res.status, 200)
            self.assertEqual(json.loads(res.read())["choices"][0]["message"],
                             {"role": "assistant", "content": "温度が下がったためです。"})
        calls = client.request.call_args_list
        self.assertEqual([c.args[1] for c in calls], [gateway.CHAT, gateway.CHAT, "/apply-template", "/completion"])
        payloads = [json.loads(c.args[2]) for c in calls]
        self.assertEqual([p["reasoning_effort"] for p in payloads[:3]], ["high", "low", "low"])
        self.assertTrue(all("tools" not in p for p in payloads))
        self.assertEqual(payloads[1]["id_slot"], 0)
        self.assertNotIn("未採用", str(payloads))
        self.assertNotIn("internal", str(payloads))
        self.assertIn("grammar", payloads[-1])
        self.assertEqual(decide.call_count, 2)

    @patch("gateway.answer.decide", return_value=("keep", ""))
    def test_auto_route_single_user_after_local_review(self, decide):
        question = "TCPとUDPの違いを具体例を交えて比較して。"
        self.server.answers = self.server.auto_route = self.server.progress = True
        self.server.review = MagicMock()
        self.server.review.review.return_value = ("", "direct")
        # The local ballot used 41s, then the router used another 10s.
        # Only time after dispatch counts against the router timeout.
        clock = MagicMock()
        clock.time.return_value = 100
        clock.monotonic.return_value = 0

        def slow_ballot(_):
            clock.monotonic.return_value = 41
            return 1

        def wait_once(*_):
            ready = clock.monotonic.return_value == 51
            clock.monotonic.return_value = 51
            return ([1] if ready else [], [], [])

        self.server.review.vote.side_effect = slow_ballot
        router = MagicMock(timeout=40)
        res = router.getresponse.return_value
        res.status = 200
        res.read.return_value = gateway.dump({
            "model": "kamimusuhi", "kamimusuhi_route": {
                "tier": "example", "model": "general", "billing": "subscription"},
            "choices": [{"message": {"role": "assistant", "content": "verified text"},
                         "finish_reason": "stop"}]})
        rows = [SYSTEM, dict(USER, content="previous plain turn"),
                ASSISTANT, RESULT, {"role": "assistant", "content": "old answer"},
                dict(USER, content=question)]
        req = dict(REQUEST, messages=rows, stream=True, max_tokens=99)
        conn = gateway.Local("localhost", timeout=3)
        conn.path = self.path
        self.addCleanup(conn.close)
        with patch("gateway.http.client.HTTPConnection", return_value=router) as client, patch(
                "gateway.poll.select", side_effect=wait_once), patch("gateway.time", clock):
            conn.request("POST", gateway.CHAT, gateway.dump(req),
                         {"Authorization": "Bearer test-token", "X-OpenCode-Session-ID": "fixture"})
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            sse = response.read().decode()
        client.assert_called_once_with("127.0.0.1", 18763, timeout=40)
        router.request.assert_called_once()
        method, path, data, _ = router.request.call_args.args
        self.assertEqual((method, path), ("POST", gateway.CHAT))
        self.assertEqual(json.loads(data), {"model": "kamimusuhi", "max_tokens": 99,
                         "messages": [dict(USER, content=question)], "stream": False})
        self.assertIn("応答待ち", sse)
        self.assertIn("example / general", sse)
        self.assertIn("verified text", sse)
        self.assertTrue(sse.endswith("data: [DONE]\n\n"))
        self.assertEqual(decide.call_args.args[2], "verified text")

    @patch("gateway.answer.decide", return_value=("keep", ""))
    def test_auto_route_failure_and_all_vetoes_stay_local(self, decide):
        q = "TCPとUDPの違いを具体例を交えて比較して。"
        req = dict(REQUEST, messages=[SYSTEM, dict(USER, content=q)])
        self.server.answers = True
        self.server.review = MagicMock()
        router = MagicMock()
        router.getresponse.return_value.status = 503
        for enabled, mode, vote, session, attempts in (
                (False, "direct", 1, "off", 0), (True, "direct", 0, "no", 0),
                (True, "direct", True, "invalid", 0), (True, "direct", 1, "", 0),
                (True, "skip", 1, "skip", 0), (True, "unavailable", 1, "down", 0),
                (True, "direct", 1, "same", 1), (True, "direct", 1, "same", 1)):
            self.server.auto_route = enabled
            self.server.review.review.return_value = ("", mode)
            self.server.review.vote.return_value = vote
            local = MagicMock()
            reply = local.getresponse.return_value
            reply.status = 200
            reply.read.return_value = gateway.dump({
                "choices": [{"finish_reason": "stop", "message": {"content": "local"}}]})
            conn = gateway.Local("localhost", timeout=3)
            conn.path = self.path
            self.addCleanup(conn.close)
            with patch("gateway.Local", return_value=local), patch(
                    "gateway.http.client.HTTPConnection", return_value=router):
                conn.request("POST", gateway.CHAT, gateway.dump(req),
                             {"Authorization": "Bearer test-token", "X-OpenCode-Session-ID": session})
                res = conn.getresponse()
                self.assertEqual(res.status, 200, (session, mode))
                self.assertEqual(json.loads(res.read())["choices"][0]["message"]["content"], "local")
            local.request.assert_called_once()
            self.assertEqual(router.request.call_count, attempts, (session, mode))


    @patch("gateway.answer.decide", return_value=("keep", ""))
    @patch("gateway.render_text", return_value={"prompt": "test"})
    def test_prefix_requires_reviewed_opencode_session(self, render, decide):
        client = MagicMock()
        reply = client.getresponse.return_value
        reply.status = 200
        self.server.answers = True
        self.server.review = MagicMock()
        self.server.review.review.return_value = ("", "direct")
        req = dict(REQUEST, messages=[SYSTEM, HELLO])
        for enabled, session in ((True, False), (False, True), (True, True)):
            self.server.stable_prefix = enabled
            headers = {"Authorization": "Bearer test-token"}
            if session:
                headers["X-OpenCode-Session-ID"] = "fixture"
                reply.read.return_value = gateway.dump(dict(content="こんにちは", stop=True, stop_type="eos",
                                                            tokens_evaluated=32, tokens_predicted=2))
            else:
                reply.read.return_value = gateway.dump({
                    "choices": [{"finish_reason": "stop", "message": {"content": "こんにちは"}}]})
            conn = gateway.Local("localhost", timeout=3)
            conn.path = self.path
            self.addCleanup(conn.close)
            with patch("gateway.Local", return_value=client):
                conn.request("POST", gateway.CHAT, gateway.dump(req), headers)
                res = conn.getresponse()
                self.assertEqual(res.status, 200)
                self.assertEqual(json.loads(res.read())["choices"][0]["message"]["content"], "こんにちは")
            body = render.call_args.args[1] if session else json.loads(client.request.call_args.args[2])
            self.assertEqual("tools" not in body, enabled and session)
            self.assertEqual(len(body["messages"]), 3 if enabled and session else 2)
            self.assertEqual(body["messages"][-1], HELLO)
        self.assertEqual(self.server.review.review.call_count, 2)
        self.assertEqual(decide.call_count, 2)

    def implementation_request(self, question):
        self.server.answers = self.server.stable_prefix = self.server.quick_tools = self.server.edit_tools = True
        self.server.review = MagicMock()
        self.server.review.review.return_value = ("", "direct")
        system = dict(SYSTEM, content=SYSTEM["content"].replace("A test skill.", "Other metadata. " * 30))
        user = dict(USER, content=question)
        read = dict(type="function", function=dict(name="read", parameters=dict(
            type="object", properties={"path": {"type": "string"}}, required=["path"])))
        return dict(REQUEST, messages=[system, user], tools=[read, dict(type="function", function={"name":"edit"})])

    def implementation_call(self, client, req):
        conn = gateway.Local("localhost", timeout=3)
        conn.path = self.path
        self.addCleanup(conn.close)
        with patch("gateway.Local", return_value=client):
            conn.request("POST", gateway.CHAT, gateway.dump(req),
                         {"Authorization": "Bearer test-token", "X-OpenCode-Session-ID": "fixture"})
            res = conn.getresponse()
            self.assertEqual(res.status, 200)
            return json.loads(res.read())["choices"][0]["message"]

    @patch("gateway.answer.decide", return_value=("keep", ""))
    def test_manual_recheck_uses_private_companion_only(self, decide):
        self.server.answers = self.server.adaptive = True
        self.server.review = MagicMock()
        self.server.review.review.return_value = ("", "direct")
        client = MagicMock()
        reply = client.getresponse.return_value
        reply.status = 200
        reply.read.return_value = gateway.dump(dict(content="15", stop=True, stop_type="eos",
            tokens_evaluated=20, tokens_predicted=1, truncated=False))
        req = dict(REQUEST, messages=[SYSTEM, dict(USER, content="9+6は？"),
                   dict(role="assistant", content="rejected-draft"), dict(USER, content="前の回答を見直して。")])
        with patch("gateway.render_text", side_effect=lambda _, item: dict(
                prompt=str(item["messages"]), n_predict=item["max_tokens"])) as render:
            result = self.implementation_call(client, req)
        self.assertEqual(result, dict(role="assistant", content="15"))
        self.assertEqual(render.call_count, 2)
        _, path, data, _ = client.request.call_args.args
        self.assertEqual(path, "/completion")
        retry = json.loads(data)
        self.assertFalse(retry["cache_prompt"])
        self.assertEqual(retry["n_predict"], 512)
        self.assertIn("rejected-draft", retry["flex_neg_prompt"])
        self.assertNotIn("rejected-draft", retry["prompt"])
        self.assertNotIn("environment", retry["flex_neg_prompt"])
        self.assertNotIn("tools", retry)
        self.assertEqual(decide.call_count, 1)

    @patch("gateway.answer.decide", side_effect=[("retry", "GROUNDING"), ("keep", "")])
    def test_rejected_draft_retried_once_with_server_options(self, decide):
        self.server.answers = self.server.adaptive = True
        self.server.review = MagicMock()
        self.server.review.review.return_value = ("", "direct")
        client = MagicMock()
        reply = client.getresponse.return_value
        reply.status = 200
        rejected = draft([])
        rejected["choices"][0]["message"]["content"] = "bad-draft"
        reply.read.side_effect = [gateway.dump(rejected),
            gateway.dump(dict(content="revised", stop=True, stop_type="eos",
                              tokens_evaluated=20, tokens_predicted=1, truncated=False))]
        with patch("gateway.render_text", side_effect=lambda _, item: dict(
                prompt=str(item["messages"]), n_predict=item["max_tokens"])):
            msg = self.implementation_call(client, dict(REQUEST, wss_scale=50, flex_neg_prompt="injected"))
        self.assertEqual(msg["content"], "revised")
        first, retry = [json.loads(c.args[2]) for c in client.request.call_args_list]
        self.assertNotIn("wss_scale", first)
        self.assertEqual(retry["wss_scale"], 0.04)
        self.assertIn("bad-draft", retry["flex_neg_prompt"])
        self.assertNotIn("bad-draft", retry["prompt"])
        self.assertNotIn("injected", str(retry))
        self.assertEqual(decide.call_count, 2)

    @patch("gateway.answer.decide", side_effect=[("keep", ""), ("retry", "NONE"), ("keep", "")])
    @patch("gateway.render_text", return_value={"prompt": "text only"})
    @patch("gateway.select_tool", return_value=None)
    def test_implementation_opt_out_deferred_read_and_text_only_repair(self, vote, render, decide):
        client = MagicMock()
        reply = client.getresponse.return_value
        reply.status = 200
        chat = gateway.dump({"choices": [{"finish_reason": "stop", "message": {"content": "draft"}}]})
        reply.read.side_effect = [chat, chat, gateway.dump(dict(
            content="revised", stop=True, stop_type="eos", tokens_evaluated=32, tokens_predicted=2, truncated=False))]
        req = self.implementation_request("src/parser.py のパーサーを実装して")
        for enabled in (False, True):
            self.server.code_tasks = enabled
            result = self.implementation_call(client, req)
            self.assertEqual(result, dict(role="assistant", content="revised" if enabled else "draft"))
        vote.assert_called_once()
        self.assertEqual(vote.call_args.args[2].name, "read")
        before, after, retry = client.request.call_args_list
        self.assertEqual([c.args[1] for c in (before, after, retry)], [gateway.CHAT, gateway.CHAT, "/completion"])
        self.assertIn("Other metadata.", json.loads(before.args[2])["messages"][0]["content"])
        compact = json.loads(after.args[2])
        self.assertNotIn("Other metadata.", compact["messages"][0]["content"])
        self.assertEqual(compact["tools"], req["tools"])
        self.assertEqual(render.call_args.args[1]["messages"][:-1], compact["messages"])
        self.assertEqual(decide.call_count, 3)
        self.assertEqual(self.server.review.review.call_count, 2)

    @patch("gateway.answer.decide", return_value=("keep", ""))
    @patch("gateway.select_tool", return_value=None)
    def test_multi_file_requires_both_flags_and_declined_batch_defers(self, vote, decide):
        req = self.implementation_request("src/a.py と src/b.py にまたがる機能を実装して")
        self.server.code_tasks = True
        client = MagicMock()
        reply = client.getresponse.return_value
        reply.status = 200
        reply.read.return_value = gateway.dump({"choices": [{"finish_reason": "stop", "message": {"content": "draft"}}]})
        for multi, batch, use in ((False, True, True), (True, False, True), (True, True, False),
                                  (True, True, True), (True, True, None)):
            self.server.multi_tools, self.server.multi_file = multi, batch
            self.server.decision = MagicMock(return_value=use) if use is not None else None
            vote.reset_mock()
            result = self.implementation_call(client, req)
            self.assertEqual(result, dict(role="assistant", content="draft"))
            if use is not None:
                self.assertEqual(self.server.decision.called, multi and batch)
            self.assertEqual(vote.called, multi and batch and use is not False)
            self.assertEqual(client.request.call_args.args[1], gateway.CHAT)
            full = json.loads(client.request.call_args.args[2])
            self.assertEqual(full["tools"], req["tools"])
            self.assertEqual(full["messages"][-1], req["messages"][-1])
        vote.assert_called_once()
        self.assertEqual([p.name for p in vote.call_args.args[2].items], ["read", "read"])
        self.assertEqual(decide.call_count, 5)

    @patch("gateway.answer.decide", side_effect=[("retry", "NONE"), ("keep", "")])
    @patch("gateway.render_text", return_value={"prompt": "text only"})
    def test_first_text_retry_preserves_template_but_cannot_issue_calls(self, render, decide):
        self.server.answers = self.server.stable_prefix = True
        self.server.review = MagicMock()
        self.server.review.review.return_value = ("", "direct")
        question = dict(USER, content="作業ディレクトリの名前だけで答えて。")
        req = dict(REQUEST, messages=[SYSTEM, question])
        client = MagicMock()
        reply = client.getresponse.return_value
        reply.status = 200
        reply.read.side_effect = [gateway.dump(dict(content=value, stop=True, stop_type="eos",
            tokens_evaluated=32, tokens_predicted=2, truncated=False)) for value in ("other", "one")]
        conn = gateway.Local("localhost", timeout=3)
        conn.path = self.path
        self.addCleanup(conn.close)
        with patch("gateway.Local", return_value=client):
            conn.request("POST", gateway.CHAT, gateway.dump(req),
                         {"Authorization": "Bearer test-token", "X-OpenCode-Session-ID": "fixture"})
            res = conn.getresponse()
            self.assertEqual(res.status, 200)
            msg = json.loads(res.read())["choices"][0]["message"]
        self.assertEqual(msg, dict(role="assistant", content="one"))
        first, retry = [call.args[1] for call in render.call_args_list]
        self.assertEqual(first["tools"], retry["tools"])
        self.assertEqual(first["messages"], retry["messages"][:-1])
        self.assertIn("追加のツールは使えません", retry["messages"][-1]["content"])
        self.assertEqual([call.args[1] for call in client.request.call_args_list], ["/completion"] * 2)
        self.assertEqual(decide.call_count, 2)
        self.server.review.review.assert_called_once()

    def test_opencode_only_current_user_review_and_tool_boundary(self):
        client = MagicMock()
        client.getresponse.return_value.status = 200
        client.getresponse.return_value.read.return_value = gateway.dump({
            "choices": [{"finish_reason":"stop", "message":{"content":"ok"}}]})
        self.server.review = MagicMock()
        review = self.server.review.review
        review.return_value = ("確認済みの話題", "recall")
        headers = {"X-OpenCode-Session-ID": "fixture"}
        prompt = dict(USER, content="好きな色は何だっけ？")
        # Never include an old instruction, title request or tool return in writeback.
        req = dict(REQUEST, messages=[USER, ASSISTANT, RESULT, prompt])

        def invoke(body):
            conn = gateway.Local("localhost", timeout=3)
            conn.path = self.path
            self.addCleanup(conn.close)
            with patch("gateway.Local", return_value=client):
                conn.request("POST", gateway.CHAT, gateway.dump(body),
                             {"Authorization": "Bearer test-token", **headers})
                res = conn.getresponse()
                self.assertEqual(res.status, 200)
                self.assertNotIn("確認済みの話題", res.read().decode())
            return json.loads(client.request.call_args.args[2])

        invoke(dict(req, tools=[]))
        invoke(dict(req, messages=[USER, ASSISTANT, RESULT]))
        review.assert_not_called()
        sent = invoke(req)
        self.assertEqual(review.call_args.args[0], prompt["content"])
        self.assertEqual(sent["messages"][-2], RESULT)
        self.assertIn("確認済みの話題", sent["messages"][-1]["content"])
        self.assertNotIn("確認済みの話題", sent["messages"][0]["content"])
        self.assertNotIn("tools", sent)
        review.side_effect = TimeoutError()
        fallback = invoke(REQUEST)
        self.assertIn("未確認", fallback["messages"][-1]["content"])
        self.assertEqual(fallback["tools"], [TOOL])

    def test_streaming_response_and_incomplete_call(self):
        for valid in (True, False):
            conn = gateway.Local("localhost", timeout=2)
            conn.path = self.path
            self.addCleanup(conn.close)
            response = draft([CALL])
            if not valid:
                response["choices"][0]["finish_reason"] = "length"
            client = MagicMock(timeout=600)
            reply = client.getresponse.return_value
            reply.status = 200
            reply.read.return_value = gateway.dump(response)
            with patch("gateway.Local", return_value=client), patch(
                "gateway.poll.select", side_effect=[([], [], []), ([1], [], [])]
            ):
                conn.request("POST", gateway.CHAT, gateway.dump(dict(REQUEST, stream=True)),
                             {"Authorization": "Bearer test-token"})
                res = conn.getresponse()
                self.assertEqual(res.status, 200)
                self.assertEqual(res.getheader("Content-Type"), "text/event-stream")
                payload = res.read()
            self.assertTrue(payload.startswith(b": waiting\n\n"))
            self.assertNotIn(b"private", payload)
            client.close.assert_called_once()
            if valid:
                self.assertIn(b'"finish_reason":"tool_calls"', payload)
                self.assertTrue(payload.endswith(b"data: [DONE]\n\n"))
            else:
                self.assertIn(b'"error"', payload)
                self.assertNotIn(b'"tool_calls"', payload)
                self.assertNotIn(b"[DONE]", payload)

    def live_stream(self, frames, done=True):
        self.server.progress = True
        conn = gateway.Local("localhost", timeout=2)
        conn.path = self.path
        self.addCleanup(conn.close)
        data = b": private-ping\n\n" + b"".join(b"data: " + gateway.dump(frame) + b"\n\n" for frame in frames)
        if done:
            data += b"data: [DONE]\n\n"
        client = MagicMock(timeout=600)
        reply = client.getresponse.return_value
        reply.status = 200
        reply.readline.side_effect = io.BytesIO(data).readline
        with patch("gateway.Local", return_value=client), patch(
            "gateway.poll.select", return_value=([1], [], [])
        ):
            conn.request("POST", gateway.CHAT, gateway.dump(dict(
                REQUEST, stream=True, stream_options={"include_usage": True})),
                {"Authorization": "Bearer test-token"})
            payload = conn.getresponse().read()
        request = json.loads(client.request.call_args.args[2])
        self.assertTrue(request["return_progress"] and request["stream"])
        self.assertNotIn(b"private", payload)
        return [json.loads(line[6:]) for line in payload.splitlines()
                if line.startswith(b"data: ") and line != b"data: [DONE]"]

    def test_live_progress_and_tool_assembly(self):
        frames = [
            {"prompt_progress": {"processed": 512, "total": 1024, "cache": 500}, "choices": []},
            {"choices": [{"delta": {"reasoning_content": "private"}}]},
            {"choices": [{"delta": {"tool_calls": [dict(CALL, index=0, function={
                "name": "read", "arguments": '{"path":'})]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {
                "arguments": '"sample.txt"}'}}]}, "finish_reason": "tool_calls"}]},
            {"choices": [], "usage": {"completion_tokens": 42}},
        ]
        events = self.live_stream(frames)
        self.assertEqual(len({e["id"] for e in events}), 1)
        self.assertEqual(events[-1]["usage"]["completion_tokens"], 42)
        rows = [e["choices"][0] for e in events if e["choices"]]
        progress = "".join(row["delta"].get("reasoning_content", "") for row in rows)
        self.assertIn("512 / 1,024", progress)
        self.assertIn("500 再利用", progress)
        self.assertNotIn("sample", progress)
        self.assertEqual(rows[-2]["delta"]["tool_calls"], [dict(CALL, index=0)])
        self.assertEqual(rows[-1]["finish_reason"], "tool_calls")
        self.assertFalse(any("tool_calls" in row["delta"] for row in rows[:-2]))

    def test_live_stream_incomplete_or_invalid(self):
        text = {"choices": [{"delta": {"content": "private"}, "finish_reason": "stop"}]}
        for frames, done in [([text], False), ([{"error": "private"}], True),
                             ([{"prompt_progress": {"processed": "private", "total": 30},
                                "choices": []}], True),
                             ([{"choices": [{"delta": {"tool_calls": [dict(CALL, index=1)]},
                                            "finish_reason": "tool_calls"}]}], True)]:
            events = self.live_stream(frames, done)
            self.assertIn("error", events[-1])
            self.assertNotIn("tool_calls", json.dumps(events))

    def test_confirmed_rank_response_uses_original_order_and_full_review(self):
        fixture = RankAndText()
        self.server.rank = lambda query, candidates: [1, 0, 2]
        self.server.answers = True
        team = self.server.review = MagicMock()
        team.rank.return_value = [1, 0]
        team.vote.return_value = 1
        data = {"query": fixture.query, "candidates": fixture.candidates}
        self.assertEqual(self.call(gateway.RANK, data), (200, {"indices": [1, 0, 2]}))
        conn = gateway.Local("localhost", timeout=2)
        conn.path = self.path
        self.addCleanup(conn.close)
        req = dict(REQUEST, messages=fixture.messages(), stream=True)
        with patch("answer.assess", return_value=dict(reason="NONE", overlap=0)) as assess:
            conn.request("POST", gateway.CHAT, gateway.dump(req),
                         {"Authorization": "Bearer test-token", "X-OpenCode-Session-ID": "fixture"})
            res = conn.getresponse()
            self.assertEqual(res.status, 200)
            payload = res.read()
        self.assertIn(b'"content":"1"', payload)
        self.assertTrue(payload.endswith(b"data: [DONE]\n\n"))
        assess.assert_called_once()
        team.rank.assert_called_once()
        team.vote.assert_called_once()


    def test_direct_memory_excludes_inference_options(self):
        self.server.subject = "fixture"
        self.server.progress = True
        for dual_slot in (False, True):
            for stream in (False, True):
                with self.subTest(dual_slot=dual_slot, stream=stream):
                    self.server.dual_slot = dual_slot
                    req = dict(REQUEST, stream=stream, messages=[
                        SYSTEM, USER, ASSISTANT, RESULT, dict(USER, content="mio: /mio")])
                    client = MagicMock(timeout=120)
                    reply = client.getresponse.return_value
                    reply.status = 200
                    reply.read.return_value = gateway.dump({
                        "choices": [{"finish_reason": "stop", "message": {"content": "ready"}}]})
                    conn = gateway.Local("localhost", timeout=2)
                    conn.path = self.path
                    self.addCleanup(conn.close)
                    with patch("gateway.http.client.HTTPConnection", return_value=client), patch(
                        "gateway.poll.select", return_value=([1], [], [])
                    ):
                        conn.request("POST", gateway.CHAT, gateway.dump(req),
                                     {"Authorization": "Bearer test-token"})
                        res = conn.getresponse()
                        self.assertEqual(res.status, 200)
                        payload = res.read()
                    client.request.assert_called_once()
                    method, path, data, _ = client.request.call_args.args
                    self.assertEqual((method, path), ("POST", gateway.CHAT))
                    self.assertEqual(json.loads(data), {
                        "model": "mio", "user": "fixture",
                        "messages": [{"role": "user", "content": "/mio"}]})
                    if stream:
                        self.assertIn(b'"content":"ready"', payload)
                        self.assertTrue(payload.endswith(b"data: [DONE]\n\n"))
                    else:
                        self.assertEqual(json.loads(payload)["choices"][0]["message"]["content"], "ready")

    def test_dual_slot_chat_keeps_generation_slot(self):
        self.server.dual_slot = True
        client = MagicMock()
        reply = client.getresponse.return_value
        reply.status = 200
        reply.read.return_value = gateway.dump({
            "choices": [{"finish_reason": "stop", "message": {"content": "hello"}}]})
        conn = gateway.Local("localhost", timeout=2)
        conn.path = self.path
        self.addCleanup(conn.close)
        with patch("gateway.Local", return_value=client):
            conn.request("POST", gateway.CHAT, gateway.dump(REQUEST),
                         {"Authorization": "Bearer test-token"})
            self.assertEqual(conn.getresponse().status, 200)
        self.assertEqual(json.loads(client.request.call_args.args[2])["id_slot"], 0)

    def test_endpoint_scope(self):
        self.assertEqual(self.call(gateway.MODELS, token="wrong")[0], 401)
        self.assertEqual(self.call(gateway.MODELS)[1]["data"][0]["id"], "mio")
        self.assertEqual(self.call("/admin")[0], 404)
        self.assertEqual(self.call(gateway.RANK, {"query": "a", "candidates": ["a"]})[1], {"indices": [0]})
        self.assertEqual(self.call(gateway.RANK, {"query": "a", "candidates": []})[0], 400)
        req = copy.deepcopy(REQUEST)
        req["messages"][0]["content"] = "mio: 明示的な記憶"
        self.assertEqual(self.call(gateway.CHAT, req)[0], 503)
        self.assertEqual(self.call(gateway.CHAT, {"model": "invalid"})[0], 400)


if __name__ == "__main__":
    unittest.main()
