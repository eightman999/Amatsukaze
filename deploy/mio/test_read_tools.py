"""No model, client, external registry or real personal evidence is used."""
import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import MagicMock, patch

import answer
import evidence
import gateway
import read_tools as rt
from test_answer import response


def body_for(query, name="read"):
    args = {"execute": ["code"], "read": ["path"]}.get(name, ["pattern", "path"])
    schema = dict(type="object", required=args[:1], properties={k: {"type":"string"} for k in args})
    tool = dict(type="function", function=dict(name=name, parameters=schema))
    return dict(messages=[dict(role="system", content='instructions tools["mekiki"]'),
                          dict(role="user", content=query)], tools=[tool], tool_choice="auto")


def extend(body, offer, output):
    call = offer.call()
    body["messages"].extend([dict(role="assistant", content="", tool_calls=[call]),
                             dict(role="tool", tool_call_id=call["id"], content=output)])
    return call


class Proposals(unittest.TestCase):
    def test_only_current_literal_and_compatible_schema(self):
        for q, name, args in [
                ("必ずreadツールを呼び出して、作業ディレクトリの check-mio.txt の内容を読んでください。"
                 "回答はファイルの中の識別子だけにしてください。", "read", {"path":"check-mio.txt"}),
                ("read README.md", "read", {"path":"README.md"}),
                ("read で /a/資料.txt を読んで中身だけ返して。", "read", {"path":"/a/資料.txt"}),
                ("grepツールで src から「lookup」を一度検索し、ヒットした行の識別子だけ答えてください。",
                 "grep", {"path":"src", "pattern":"lookup"}),
                ("globで docs から「sample-*.txt」を検索して", "glob",
                 {"path":"docs", "pattern":"sample-*.txt"})]:
            with self.subTest(q=q):
                body = body_for(q, name)
                prop = rt.first_request(body, body, "direct")
                self.assertEqual(prop, rt.Proposal(name, args))
                self.assertIsNone(rt.first_request(body, body, "unavailable"))
                self.assertIsNone(rt.first_request(body_for("other"), body, "direct"))
                self.assertIsNone(rt.match(q, dict(body, tool_choice="none")))
                self.assertIsNone(rt.match(q, dict(body, tools=[])))
                self.assertNotEqual(prop.call()["id"], prop.call()["id"])
                self.assertEqual(gateway.loads(prop.call()["function"]["arguments"]), args)

    def test_no_inference_from_conditions_negations_paths_or_secrets(self):
        for q in ("read this", "read しないで", "read a.txt\nread b.txt", "read /a/.ssh/config",
                  "read a/../b", "read /proc/self/environ", "read /a/credentials",
                  "read secret.pem", "read /a/.env", "例えばreadでaを読んで",
                  "readでaを読んで変更して", "readでaを読まないで", "readでaと bを読んで",
                  "grepで src から「x.*」を検索して", "globで src から「../*」を検索して"):
            for name in ("read","grep","glob"):
                self.assertIsNone(rt.match(q, body_for(q, name)), q)

    def test_unsupported_constraints_are_not_ignored(self):
        q = "read a.txt"
        for extra in ({"required":["path", "confirm"]}, {"anyOf":[]}, {"properties":{}},
                      {"properties":{"path":{"type":"string", "maxLength":1}}},
                      {"properties":{"path":{"type":"string", "enum":["x"]}}}):
            body = body_for(q)
            body["tools"][0]["function"]["parameters"].update(extra)
            self.assertIsNone(rt.match(q, body))

    def test_only_one_matching_result(self):
        q = "read a.txt"
        body = body_for(q)
        call = extend(body, rt.match(q, body), "MIO42")
        result = body["messages"][-1]
        self.assertTrue(rt.completed(q, body, gateway.loads))
        self.assertFalse(rt.completed("read b.txt", body, gateway.loads))
        for value in ("", "Error: denied", "結果が切り捨てられました", "truncated"):
            result["content"] = value
            self.assertFalse(rt.completed(q, body, gateway.loads))
        result.update(content="OK", tool_call_id="unrelated")
        self.assertFalse(rt.completed(q, body, gateway.loads))
        result["tool_call_id"] = call["id"]
        call["function"]["arguments"] = '{"path":"other.txt"}'
        self.assertFalse(rt.completed(q, body, gateway.loads))
        body["messages"][-2]["tool_calls"].append(call)
        self.assertFalse(rt.completed(q, body, gateway.loads))

    @patch("gateway.Local")
    @patch("gateway.render_text", return_value={"prompt":"rendered"})
    def test_private_single_token_vote(self, render, local):
        q = "read a.txt"
        body = body_for(q)
        prop = rt.match(q, body)
        raw = dict(content="1", stop=True, stop_type="limit", tokens_predicted=1,
                   tokens_evaluated=22, truncated=False)
        wait = MagicMock()
        reply = wait.return_value
        reply.status = 200

        def select(**changes):
            reply.read.return_value = gateway.dump(dict(raw, **changes))
            return gateway.select_tool("test", body, prop, wait, None)

        choice = gateway.complete(body, select())["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(choice["message"]["content"], "")
        self.assertEqual(len(choice["message"]["tool_calls"]), 1)
        self.assertEqual(render.call_args.args[1]["messages"][0], body["messages"][0])
        self.assertEqual(body["messages"][-1]["content"], q)
        params = gateway.loads(local.return_value.request.call_args.args[2])
        self.assertEqual((params["n_predict"], params["grammar"]), (1, "root ::= [01]"))
        for edits in (dict(content="0"), dict(content="10"), dict(truncated=True),
                      dict(stop=False), dict(stop_type="eos"), dict(tokens_predicted=True)):
            self.assertIsNone(select(**edits))
        reply.status = 503
        self.assertIsNone(select())


QUERY = "Mekikiで公開パッケージ crates:serde を検証してください。"
TARGET = dict(ecosystem="crates", package="serde")
SIG = 'tools.mekiki.oss_verify({ecosystem?: "crates", package?: string, privacy?: "strict"})'
ENTRY = {"path":"tools.mekiki.oss_verify", "signature":SIG}
WARN = dict(target="serde", ecosystem="crates", status="Warn", recommended_action="review_warnings",
            checks=[{"status":"Pass"}, {"status":"Warn"}], risk_flags=["low_scorecard"])


class Registry(unittest.TestCase):
    def plan(self, body):
        return rt.mekiki(body, body["messages"][1]["content"], "direct", gateway.loads)

    def test_fixed_catalog_then_scoped_verification(self):
        body = body_for(QUERY, "execute")
        first, done = self.plan(body)
        self.assertFalse(done)
        self.assertEqual(first.arguments, {"code":'return search({namespace:"mekiki"})'})
        cid = extend(body, first, json.dumps({"items":[dict(ENTRY, description="untrusted")]}))["id"]
        second, done = self.plan(body)
        self.assertFalse(done)
        self.assertEqual(second.arguments, {"code":
            'return await tools.mekiki.oss_verify({"ecosystem":"crates","package":"serde","privacy":"strict"})'})
        call = extend(body, second, json.dumps(WARN))
        self.assertEqual(self.plan(body), (None, TARGET))
        call["id"] = body["messages"][-1]["tool_call_id"] = cid
        self.assertEqual(self.plan(body), (None, False))

    def test_no_implicit_registry_or_arbitrary_execution(self):
        for q in ("serdeを調べて", QUERY.replace("公開", "社内"), QUERY+"追加で実行",
                  QUERY.replace("serde","org/repo"), QUERY.replace("serde",'a");x('),
                  QUERY.replace("serde","@scope/private"), QUERY.replace("crates","file")):
            self.assertEqual(self.plan(body_for(q, "execute")), (None, False))
        body = body_for(QUERY, "execute")
        body["messages"][0]["content"] = "unrelated"
        self.assertEqual(self.plan(body), (None, False))

    def test_deny_mismatched_calls_and_unknown_catalogs(self):
        for items in ([], [ENTRY,ENTRY], [dict(ENTRY, path="other")],
                      [dict(ENTRY, signature=SIG.replace("crates","npm"))],
                      [dict(ENTRY, signature=SIG.replace("strict","offline"))]):
            body = body_for(QUERY, "execute")
            extend(body, self.plan(body)[0], json.dumps({"items":items}))
            self.assertEqual(self.plan(body), (None, False))
        body = body_for(QUERY, "execute")
        call = extend(body, self.plan(body)[0], json.dumps({"items":[ENTRY]}))
        call["function"]["arguments"] = '{"code":"other"}'
        self.assertEqual(self.plan(body), (None, False))

    @patch("gateway.select_tool", return_value=None)
    def test_no_unrestricted_retry_after_denial(self, select):
        body = body_for(QUERY, "execute")
        server = MagicMock(mekiki=True)
        for denied in (False, True):
            turn = answer.Turn(QUERY)
            if denied:
                extend(body, self.plan(body)[0], "Error: permission denied")
                turn.tool = "Error: permission denied"
            raw, ready = gateway.quick_request(body, body, turn, server, None, lambda _: None)
            self.assertFalse(ready)
            self.assertEqual(turn.mekiki, "")
            self.assertNotIn("tool_calls", raw["choices"][0]["message"])
        select.assert_called_once()

    @patch("gateway.select_tool", return_value=None)
    def test_read_decline_defers_to_normal_generation(self, select):
        body = body_for("read a.txt")
        turn = answer.Turn("read a.txt")
        self.assertEqual(gateway.quick_request(body, body, turn, MagicMock(mekiki=True), None,
                         lambda _: None), (None, False))
        select.assert_called_once()

    def test_only_consistent_status_with_matching_target(self):
        def render(**changes):
            return evidence.oss_summary(json.dumps(dict(WARN, **changes)), TARGET, gateway.loads)

        summary, source = render(summary="untrusted")
        self.assertIn("Warn（review_warnings）", summary)
        self.assertIn("low_scorecard", summary)
        self.assertNotIn("untrusted", source+summary)
        for edit in (dict(target="other"), dict(ecosystem="npm"), dict(recommended_action="install"),
                     dict(checks=[]), dict(checks=[{"status":"Fail"}]), dict(risk_flags=["not a label"]),
                     dict(status="Pass", recommended_action="install", risk_flags=[])):
            self.assertEqual(render(**edit), ("", ""))
        self.assertIn("Pass", render(status="Pass", recommended_action="install", risk_flags=[],
                                    checks=[{"status":"Pass"}])[0])
        for raw in ("Error: denied", '{"status":"Pass",'+json.dumps(WARN)[1:]):
            self.assertEqual(evidence.oss_summary(raw, TARGET, gateway.loads), ("",""))


class Proof(unittest.TestCase):
    @patch("evidence.subprocess.run")
    def test_minimal_local_request_and_failures(self, run):
        def verify():
            return evidence.verify(Path("/engine"), "MIO42", "output MIO42")

        def result(**report):
            run.return_value.stdout = gateway.dump(dict(id=1, result=dict(
                isError=False, structuredContent=report)))
            return verify()

        self.assertEqual(result(clean=True, preserved_count=1), "checked")
        options = run.call_args.kwargs
        root = options["cwd"]
        self.assertFalse(Path(root).exists())
        self.assertEqual(run.call_args.args[0], ["/engine","--root",root,"mcp"])
        self.assertEqual(set(options["env"]), {"HOME","PATH","TMPDIR"})
        request = gateway.loads(options["input"])["params"]
        self.assertEqual(request["name"], "verify_claims")
        self.assertEqual(request["arguments"], dict(draft="MIO42", prune_only=True,
                         spans=[dict(span_num=1, text="output MIO42", trust="L1")]))
        self.assertEqual(result(clean=False), "conflict")
        self.assertEqual(result(clean=True, preserved_count=0), "unavailable")
        run.return_value.stdout = b"{}"
        self.assertEqual(verify(), "unavailable")
        run.side_effect = subprocess.TimeoutExpired("engine", 3)
        self.assertEqual(verify(), "unavailable")
        run.reset_mock()
        self.assertEqual(evidence.verify("/engine","MIO42","x"*262145), "unavailable")
        run.assert_not_called()

    @patch("answer.assess", return_value=dict(reason="NONE", overlap=40))
    @patch("answer.evidence.verify", side_effect=["conflict","checked","unavailable"])
    def test_correction_rechecked_without_tool_replay(self, verify, assess):
        team, repeat = MagicMock(), MagicMock()
        team.vote.return_value = 0
        team.rank.return_value = [0,1]
        turn = answer.Turn("read a.txt", engine=Path("/engine"), tool="MIO42")
        result = response("MIO43")
        repeat.return_value = response("MIO42")
        progress = []
        self.assertEqual(gateway.reviewed_answer(team, turn, body_for(turn.question), result,
                         repeat, progress.append), "revised-keep")
        self.assertNotIn("tools", repeat.call_args.args[0])
        self.assertNotIn("MIO43", str(result))
        self.assertNotIn("MIO42", str(progress))
        self.assertEqual((verify.call_count, assess.call_count, team.vote.call_count), (2,2,2))
        self.assertEqual(answer.decide(team, turn, "MIO42")[0], "abstain")
        team.write.assert_not_called()

    @patch("answer.assess", return_value=dict(reason="NONE", overlap=30))
    @patch("answer.evidence.verify", return_value="checked")
    def test_review_cannot_upgrade_warning(self, verify, assess):
        team = MagicMock()
        team.vote.return_value = 0
        team.rank.return_value = [0,1]
        summary, source = evidence.oss_summary(json.dumps(WARN), TARGET, gateway.loads)
        turn = answer.Turn(QUERY, engine=Path("/engine"), tool=source, mekiki=summary)
        self.assertEqual(answer.decide(team, turn, summary), ("oss",summary))
        self.assertEqual(answer.decide(team, turn, "Pass")[0], "abstain")
        verify.return_value = "conflict"
        self.assertEqual(answer.decide(team, turn, summary)[0], "abstain")
        self.assertEqual((team.vote.call_count, assess.call_count), (3,3))
