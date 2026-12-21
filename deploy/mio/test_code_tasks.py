"""OpenCode implementation prompts, using no model or real workspace."""
import copy
import unittest

import code_tasks
import gateway
from answer import Turn
from test_gateway import CATALOG, SYSTEM, ASSISTANT, RESULT
from test_edit_tools import request


QUESTION = "src/parser.py の入力チェックを実装して。unicode にも対応させて。"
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
