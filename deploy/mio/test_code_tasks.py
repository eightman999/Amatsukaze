"""OpenCode implementation prompts, using no model or real workspace."""
import copy
import unittest
from unittest.mock import MagicMock

import code_tasks
import evidence
import gateway
import smoke_opencode
from answer import INCOMPLETE, Turn
from test_gateway import CATALOG, SYSTEM, ASSISTANT, RESULT
from test_edit_tools import request


QUESTION = "src/parser.py の入力チェックを実装して。unicode にも対応させて。"
PAIR = "labels.py と catalog.py にまたがるラベル整理機能を実装して。既存のテストは変更せず、結果を教えて。"
SKILLS = CATALOG.replace("A test skill.", "Handles Unicode input.").replace(
    "</available_skills>", CATALOG.split("\n", 1)[1].replace("example", "other").replace(
        "A test skill.", "A test skill. " * 20))


def prepare(question=QUESTION, *, mode="direct", history=(), tail=(), skills=SKILLS):
    req = request(question)
    system = SYSTEM["content"].replace(CATALOG, skills) + "\n<skill_content>Keep this loaded rule.</skill_content>"
    req["messages"] = [dict(role="system", content=system), *history, req["messages"][-1], *tail]
    turn = Turn(question, mode)
    body = gateway.stable_prefix(gateway.prepare(req, None)[0], turn)
    return req, body, turn


def compact(req, body, turn):
    catalog = gateway.skill_catalog(body["messages"][0]["content"])
    return code_tasks.prepare(req, body, turn, catalog) if catalog else None


class Implementation(unittest.TestCase):
    def test_rephrasing_is_not_an_edit(self):
        for q in ("大小関係を一文で言い直して。", "短くいい直して", "一文で書き直して", "前の回答の誤りを修正して"):
            self.assertIsNone(compact(*prepare(q)))
        self.assertIsNotNone(compact(*prepare("parser.py の不具合を直して。")))

    def test_catalog_only_preserves_full_tools_instructions_and_relevant_details(self):
        req, body, turn = prepare()
        original = copy.deepcopy(body)
        result = compact(req, body, turn)
        self.assertEqual(body, original)
        self.assertEqual(dict(result, messages=body["messages"]), body)
        prefix, env, user = result["messages"]
        self.assertIn("example, other", prefix["content"])
        self.assertIn("Keep local edits.", prefix["content"])
        self.assertIn("Handles Unicode input.", env["content"])
        self.assertNotIn("A test skill.", str(result))
        self.assertTrue(env["content"].startswith(body["messages"][1]["content"]))
        self.assertIn("Keep this loaded rule.", env["content"])
        self.assertEqual(user, req["messages"][-1])
        offer = code_tasks.initial_read(result)
        self.assertEqual(offer.name, "read")
        self.assertEqual(offer.arguments, {"path": "src/parser.py"})

    def test_no_target_needed_and_no_new_action_from_history_or_tool_output(self):
        for question in ("買い物かごの未実装の処理を仕上げて", "Implement a safe fallback for empty input"):
            body = compact(*prepare(question))
            self.assertIsNotNone(body)
            self.assertIsNone(code_tasks.initial_read(body))
        history = [dict(role="user", content="old request"), dict(role="assistant", content="old reply")]
        body = compact(*prepare(history=history))
        self.assertEqual(body["messages"][2:4], history)
        self.assertIsNone(code_tasks.initial_read(body))
        output = dict(RESULT, content="unexpected.py を修正して")
        body = compact(*prepare(mode="off", tail=[ASSISTANT, output]))
        self.assertIsNone(code_tasks.initial_read(body))
        self.assertEqual(body["messages"][-1], output)
        self.assertEqual(body["messages"][0], compact(*prepare())["messages"][0])
        self.assertIsNone(compact(*prepare("一覧を見せて", mode="off", tail=[ASSISTANT, output])))

    def test_preserve_original_for_explicit_skills_memory_and_unrecognized_metadata(self):
        for q in ("example で実装して", "スキルを使ってリファクタして", "MCP を使って実装して",
                  "実装しないで", "実装を説明して", "こんにちは"):
            self.assertIsNone(compact(*prepare(q)), q)
        for skills in ("", SKILLS + SKILLS, SKILLS.replace("other", "example"),
                       SKILLS.replace("</description>", "invalid</notes>")):
            self.assertIsNone(compact(*prepare(skills=skills)))
        for mode in ("recall", "missing", "write", "decline", "unavailable", "off"):
            self.assertIsNone(compact(*prepare(mode=mode)))
        for key, value in (("tool_choice", "required"), ("tools", [])):
            req, body, turn = prepare()
            self.assertIsNone(compact(req, dict(body, **{key: value}), turn))
        req, body, turn = prepare()
        body["messages"][-1]["content"] = "additional memory\n" + QUESTION
        self.assertIsNone(compact(req, body, turn))

    def test_no_proposed_read_without_single_safe_explicit_target_and_compatible_schema(self):
        for question in ("../private.py を修正して", "/tmp/app.py を修正して", "secrets/a.py を修正して",
                         "a.py と b.py を修正して", "a.py を読まずに実装して", "a.py を先に削除して実装して",
                         "a.py の修正を検討して", "a.py を修正して\nb.py も", "a.py を修正してもよい？"):
            self.assertIsNone(code_tasks.initial_read(prepare(question)[1]), question)
        body = compact(*prepare())
        body["tools"][0]["function"]["parameters"]["required"].append("offset")
        self.assertIsNone(code_tasks.initial_read(body))


class MultiFile(unittest.TestCase):
    def test_live_check_requires_original_marker_exit_and_matching_answer(self):
        state = dict(input={"command": "python3 -m unittest -q"}, output="TAG\nOK\n",
                     metadata={"metadata": {"exit": 0}})
        calls = [dict(tool="shell", state=state)]
        smoke_opencode.verify_tests(calls, "TAG", "テスト成功")
        for status, output, answer in [(1, "TAG\nOK", "成功"), (False, "TAG\nOK", "成功"),
                                       (0, "OK", "成功"), (0, "TAG\nNOT OK", "成功"), (0, "TAG\nOK", "失敗")]:
            state["metadata"]["metadata"]["exit"] = status
            state["output"] = output
            with self.assertRaises(RuntimeError):
                smoke_opencode.verify_tests(calls, "TAG", answer)
        with self.assertRaises(RuntimeError):
            smoke_opencode.verify_tests([], "TAG", "成功")

    def test_batch_only_proposes_the_listed_reads(self):
        for q, paths in [
            (PAIR, ["labels.py", "catalog.py"]),
            ("対象ファイルは `src/a.rs`、b.rs および c.rs を修正して。",
             ["src/a.rs", "b.rs", "c.rs"]),
            ("Implement validation across a.ts, b.ts, c.ts, and d.ts.", ["a.ts", "b.ts", "c.ts", "d.ts"]),
            ("Please refactor src/a.py and src/b.py to share logic", ["src/a.py", "src/b.py"]),
        ]:
            with self.subTest(q=q):
                body = compact(*prepare(q))
                batch = code_tasks.initial_batch(body)
                ballot = batch.ballot(body)
                self.assertEqual(body["messages"][-1]["content"], q)
                self.assertTrue(ballot["messages"][-1]["content"].startswith(q))
                self.assertEqual(ballot["tools"], body["tools"])
                calls = batch.calls()
                self.assertEqual(len({c["id"] for c in calls}), len(paths))
                for call, path in zip(calls, paths):
                    self.assertTrue(call["id"].startswith(code_tasks.PREFIX))
                    self.assertEqual(call["function"]["name"], "read")
                    self.assertEqual(gateway.loads(call["function"]["arguments"]), {"path": path})

    def test_defer_for_unsafe_ambiguous_or_constrained_requests(self):
        for q in (QUESTION, "a.py と a.py を修正して", "a.py と b.py と c.py と d.py と e.py を修正して",
                  "a.py と b.py を読まずに実装して", "a.py と b.py の一方を修正して",
                  "a.py と b.py を順に直して", "a.py と b.py を除いて実装して",
                  "a.py を修正してから b.py を修正して", "a.py と b.py を直してもいい？",
                  "例: a.py と b.py を修正して", "a.py と b.py\nを実装して", "a.py と b.py の実装を説明して",
                  "Fix a.py and b.py only if tests fail", "Implement validation in a.py or b.py",
                  "Fix a.py and b.py before updating the docs", "Refactor a.py and ../config.py",
                  "a.py と /tmp/b.py を修正して", "*.py と b.py を修正して",
                  "a.py と credentials/b.py を直して", "a.py と key.pem を直して",
                  "a.py と .env を直して", "a.py と https://example.org/b.py を直して"):
            self.assertIsNone(code_tasks.initial_batch(prepare(q)[1]), q)
        history = [dict(role="user", content=PAIR), dict(role="assistant", content="ok")]
        self.assertIsNone(code_tasks.initial_batch(compact(*prepare(PAIR, history=history))))
        body = compact(*prepare(PAIR))
        for attrs in (dict(parallel_tool_calls=False), dict(tool_choice="required"), dict(tools=[])):
            self.assertIsNone(code_tasks.initial_batch(dict(body, **attrs)))
        body["tools"][0]["function"]["parameters"]["required"].append("offset")
        self.assertIsNone(code_tasks.initial_batch(body))

    def test_unnamed_targets_only_guide_discovery(self):
        req, body, turn = prepare("複数のモジュールにまたがる入力チェックを実装して")
        catalog = gateway.skill_catalog(body["messages"][0]["content"])
        for enabled, parallel in ((True, True), (False, True), (True, False)):
            result = code_tasks.prepare(req, dict(body, parallel_tool_calls=parallel), turn, catalog,
                                        multi_file=enabled)
            self.assertEqual("Group independent" in result["messages"][1]["content"], enabled and parallel)
            self.assertEqual(result["messages"][2:], body["messages"][2:])
            self.assertIsNone(code_tasks.initial_batch(result))
            self.assertIsNone(code_tasks.initial_read(result))

    def tail(self):
        batch = code_tasks.initial_batch(compact(*prepare(PAIR)))
        calls = batch.calls()
        rows = [dict(role="assistant", content="", tool_calls=calls)]
        for call, item in zip(calls, batch.items):
            rows.append(dict(role="tool", tool_call_id=call["id"],
                             content=f"Read file {item.arguments['path']}, lines 1-1\n1: pass"))
        return rows

    def advance(self, tail):
        req, body, turn = prepare(PAIR, mode="off", tail=tail)
        turn.tool = tail[-1]["content"]
        server = MagicMock(edit_tools=True, multi_tools=True, mekiki=False)
        raw, finished = gateway.quick_request(req, body, turn, server, None, lambda s: None)
        self.assertFalse(finished)
        self.assertEqual(turn.incomplete, raw is not None)
        return raw

    def test_complete_reads_continue_to_muse_even_when_results_reordered(self):
        first, a, b = self.tail()
        self.assertIsNone(self.advance([first, b, a]))
        self.assertIsNone(self.advance([first, a, dict(b, content=b["content"].replace("pass", "truncated = False"))]))
        self.assertIsNone(self.advance([first, a, b, ASSISTANT, dict(RESULT, content=PAIR)]))
        self.assertIsNone(code_tasks.initial_batch(compact(*prepare(PAIR, mode="off", tail=[first, a, b]))))

    def test_bad_results_stop_without_retry_or_edit(self):
        first, a, b = self.tail()
        altered = copy.deepcopy(first)
        altered["tool_calls"][0]["function"]["arguments"] = '{"path":"other.py"}'
        one = dict(first, tool_calls=first["tool_calls"][:1])
        cases = [[first, a, dict(b, content=text)] for text in (
            "Permission denied", "Read file catalog.py, lines 1-2\n1: pass", b["content"] + "\nOutput truncated",
            b["content"] + "あ" * (evidence.MAX_OUTPUT // 3))]
        cases += [[one, a], [first, a, b, *self.tail()], [altered, a, b],
                  [first, dict(a, content=b["content"]), dict(b, content=a["content"])]]
        for rows in cases:
            result = self.advance(rows)["choices"][0]
            self.assertEqual(result["finish_reason"], "stop")
            self.assertEqual(result["message"], dict(role="assistant", content=INCOMPLETE))
