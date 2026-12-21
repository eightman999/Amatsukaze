"""Unit tests for Qwen4 dual-slot propagation across gateway paths and guarded Muse polish."""
import http.server
import json
import socketserver
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import answer
import edit_tools
import decision
import gateway
import multi_tools
import read_tools


class FakeUpstreamServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    template_prompt = "<|im_start|>assistant\n"
    seen = None
    completion_reply = None
    chat_reply = None


class FakeUpstreamHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode())
        self.server.seen.append((self.path, body))
        if self.path == "/apply-template":
            out = {"prompt": self.server.template_prompt}
        elif self.path == "/completion":
            out = dict(self.server.completion_reply or {
                "content": "1",
                "stop": True,
                "stop_type": "limit",
                "tokens_evaluated": 10,
                "tokens_predicted": 1,
                "truncated": False,
                "timings": {"cache_n": 8},
            })
        else:
            out = dict(self.server.chat_reply or {
                "choices": [{"message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            })
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class _DummyOffer:
    def __init__(self, name="read"):
        self.items = [SimpleNamespace(name=name)]
        self.plan_tools = {name}

    def ballot(self, body):
        return {"messages": body["messages"], "max_tokens": 1}

    def calls(self):
        return [{"id": "call_1", "type": "function", "function": {"name": self.items[0].name, "arguments": "{}"}}]


class Qwen4OptimizationTests(unittest.TestCase):
    def setUp(self):
        gateway._SLOT1_GATE.clear_rerank_suppression()

    def tearDown(self):
        gateway._SLOT1_GATE.clear_rerank_suppression()

    def test_jp_leak_check(self):
        self.assertTrue(answer.jp_leak_check("日本語で要約して", "十二名の課長级以上が着席した。"))
        self.assertFalse(answer.jp_leak_check("日本語で要約して", "十二名の課長級以上が着席した。"))
        self.assertFalse(answer.jp_leak_check("コードを説明して", "コード例:\n```python\ns = '这们级'\n```\n問題ありません。"))
        self.assertFalse(answer.jp_leak_check("Summarize in English", "Sample 级"))

    def test_dual_slot_payloads_main_vote_and_all_3_quick_request_paths(self):
        with tempfile.TemporaryDirectory() as d:
            sock = str(Path(d) / "t.sock")
            srv = FakeUpstreamServer(sock, FakeUpstreamHandler)
            srv.seen = []
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                # 1. Main render_text -> id_slot=0
                res = gateway.render_text(sock, {"messages": [], "max_tokens": 128}, dual_slot=True)
                self.assertTrue(res["prompt"].endswith("<think>\n\n</think>\n"))
                self.assertEqual(res["stop"], ["<|im_end|>", "<|endoftext|>"])
                self.assertEqual(res["id_slot"], 0)

                # 2. Independent judge muse_vote -> id_slot=1, cache_prompt=False
                srv.completion_reply = {"content": "0", "id_slot": 1}
                vote = gateway.muse_vote(sock, {"prompt": "test", "cache_prompt": True}, dual_slot=True)
                self.assertEqual(vote, 0)
                self.assertEqual(srv.seen[-1][0], "/completion")
                self.assertEqual(srv.seen[-1][1]["id_slot"], 1)
                self.assertFalse(srv.seen[-1][1]["cache_prompt"])

                # 3. All 3 select_tool sites inside quick_request propagate dual_slot=True -> id_slot=0
                srv.completion_reply = {
                    "content": "1",
                    "stop": True,
                    "stop_type": "limit",
                    "tokens_evaluated": 12,
                    "tokens_predicted": 1,
                    "truncated": False,
                    "timings": {"cache_n": 10},
                }
                base_body = {"messages": [{"role": "user", "content": "確認して"}], "max_tokens": 64}
                wait = lambda conn: conn.getresponse()
                progress = lambda _msg: None

                # 3a. edit_tools path
                fake_server = SimpleNamespace(
                    upstream=sock, dual_slot=True, edit_tools=True, multi_tools=False,
                    mekiki=False, engine=None,
                )
                # Construct a real edit_tools.Step instance via __new__ to pass isinstance check cleanly
                dummy_edit = _DummyOffer("edit")
                edit_step = object.__new__(edit_tools.Step)
                object.__setattr__(edit_step, "items", dummy_edit.items)
                object.__setattr__(edit_step, "plan_tools", {"edit"})
                object.__setattr__(edit_step, "ballot", dummy_edit.ballot)
                object.__setattr__(edit_step, "calls", dummy_edit.calls)

                srv.seen.clear()
                with patch.object(edit_tools, "advance", return_value=edit_step):
                    out, ready = gateway.quick_request({}, base_body, answer.Turn("編集して"), fake_server, wait, progress)
                self.assertIsNotNone(out)
                self.assertFalse(ready)
                comp_calls = [b for path, b in srv.seen if path == "/completion"]
                self.assertEqual(len(comp_calls), 1)
                self.assertEqual(comp_calls[0]["id_slot"], 0)
                self.assertEqual(comp_calls[0]["grammar"], "root ::= [01]")
                self.assertEqual(comp_calls[0]["n_predict"], 1)

                # 3b. multi_tools path
                fake_server.edit_tools = False
                fake_server.multi_tools = True
                dummy_batch = _DummyOffer("read")
                batch_obj = object.__new__(multi_tools.Batch)
                object.__setattr__(batch_obj, "items", dummy_batch.items)
                object.__setattr__(batch_obj, "ballot", dummy_batch.ballot)
                object.__setattr__(batch_obj, "calls", dummy_batch.calls)

                srv.seen.clear()
                with patch.object(multi_tools, "advance", return_value=batch_obj):
                    out, ready = gateway.quick_request({}, base_body, answer.Turn("複数読んで"), fake_server, wait, progress)
                self.assertIsNotNone(out)
                self.assertFalse(ready)
                comp_calls = [b for path, b in srv.seen if path == "/completion"]
                self.assertEqual(len(comp_calls), 1)
                self.assertEqual(comp_calls[0]["id_slot"], 0)

                # 3c. read_tools path
                fake_server.multi_tools = False
                srv.seen.clear()
                with patch.object(read_tools, "first_request", return_value=_DummyOffer("read")):
                    out, ready = gateway.quick_request({}, base_body, answer.Turn("読んで"), fake_server, wait, progress)
                self.assertIsNotNone(out)
                self.assertFalse(ready)
                comp_calls = [b for path, b in srv.seen if path == "/completion"]
                self.assertEqual(len(comp_calls), 1)
                self.assertEqual(comp_calls[0]["id_slot"], 0)

                # 4. Retry path via muse_retry.params + render_text(..., dual_slot=True) -> id_slot=0
                import retry as muse_retry
                srv.seen.clear()
                positive = gateway.render_text(sock, {"messages": [{"role": "user", "content": "Q"}], "max_tokens": 128}, dual_slot=True)
                retry_params = muse_retry.params(
                    positive,
                    ("Q", "bad draft"),
                    lambda item: gateway.render_text(sock, item, dual_slot=True),
                )
                self.assertEqual(retry_params["id_slot"], 0)
                self.assertFalse(retry_params["cache_prompt"])
                self.assertIn("flex_neg_prompt", retry_params)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_polish_preserves_invariants_and_rejects_truncation_or_mutations(self):
        q = "エラーの原因と速度を日本語で説明してください"
        draft = (
            "ログの `gateway.py` で E_KV_SPILL_409 が 2026-12-22 に発生し、速度は 51.45 tok/s でした。\n"
            "```python\nval = 51.45\n```\n"
            "这是テストの课长级说明です。"
        )
        # Valid polish: removes Simplified Chinese while preserving numbers, code, identifiers
        good = (
            "ログの `gateway.py` で E_KV_SPILL_409 が 2026-12-22 に発生し、速度は 51.45 tok/s でした。\n"
            "```python\nval = 51.45\n```\n"
            "これはテストの課長級説明です。"
        )
        self.assertTrue(gateway.polish_preserves_invariants(q, draft, good, finish_reason="stop"))

        # Truncation rejected (finish_reason="length")
        self.assertFalse(gateway.polish_preserves_invariants(q, draft, good, finish_reason="length"))

        # Short truncated text rejected even with stop
        self.assertFalse(gateway.polish_preserves_invariants(q, draft, "短い", finish_reason="stop"))

        # Number mutation rejected (51.45 -> 51.5)
        bad_num = good.replace("51.45 tok/s", "51.5 tok/s")
        self.assertFalse(gateway.polish_preserves_invariants(q, draft, bad_num, finish_reason="stop"))

        # Code block mutation rejected
        bad_code = good.replace("val = 51.45", "val = 51.46")
        self.assertFalse(gateway.polish_preserves_invariants(q, draft, bad_code, finish_reason="stop"))

        # Identifier mutation rejected
        bad_ident = good.replace("E_KV_SPILL_409", "E_KV_SPILL_408")
        self.assertFalse(gateway.polish_preserves_invariants(q, draft, bad_ident, finish_reason="stop"))

        # Remaining Simplified Chinese leak rejected
        self.assertFalse(gateway.polish_preserves_invariants(q, draft, draft, finish_reason="stop"))

    def test_reviewed_answer_polish_path_and_mandatory_rereview(self):
        q = "速度を日本語で教えて"
        draft = "実測は 51.45 tok/s で E_KV_SPILL_409 は 0 件、这是正常です。"
        good_polish = "実測は 51.45 tok/s で E_KV_SPILL_409 は 0 件、これは正常です。"

        # Case A: Polish succeeds AND passes mandatory re-review -> "polished-keep"
        turn = answer.Turn(q)
        body = {"messages": [{"role": "user", "content": q}]}
        result = {"choices": [{"message": {"role": "assistant", "content": draft}, "finish_reason": "stop"}], "usage": {}}
        repeat = MagicMock()
        with patch.object(answer, "decide", side_effect=[("retry", "GROUNDING"), ("keep", good_polish)]) as m_dec:
            outcome = gateway.reviewed_answer(
                team=object(), turn=turn, body=body, result=result, repeat=repeat,
                notify=lambda _s: None, polish=lambda _q, _d: good_polish,
            )
        self.assertEqual(outcome, "polished-keep")
        self.assertEqual(result["choices"][0]["message"]["content"], good_polish)
        self.assertEqual(m_dec.call_count, 2)
        self.assertEqual(repeat.call_count, 0)

        # Case B: Polish passes invariants, BUT fails re-review -> falls back to normal repeat
        turn2 = answer.Turn(q)
        result2 = {"choices": [{"message": {"role": "assistant", "content": draft}, "finish_reason": "stop"}], "usage": {}}
        repeat2 = MagicMock(return_value={
            "choices": [{"message": {"role": "assistant", "content": good_polish}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
        })
        with patch.object(answer, "decide", side_effect=[
            ("retry", "GROUNDING"),   # initial draft fails
            ("retry", "GROUNDING"),   # polished draft fails re-review!
            ("keep", good_polish),    # repeated generation passes
        ]) as m_dec2:
            outcome2 = gateway.reviewed_answer(
                team=object(), turn=turn2, body=body, result=result2, repeat=repeat2,
                notify=lambda _s: None, polish=lambda _q, _d: good_polish,
            )
        self.assertEqual(outcome2, "revised-keep")
        self.assertEqual(m_dec2.call_count, 3)
        self.assertEqual(repeat2.call_count, 1)

    def test_muse_polish_japanese_rejects_length_finish_over_socket(self):
        with tempfile.TemporaryDirectory() as d:
            sock = str(Path(d) / "polish.sock")
            srv = FakeUpstreamServer(sock, FakeUpstreamHandler)
            srv.seen = []
            q = "日本語で説明して"
            draft = "実測は 51.45 tok/s、这是正常です。"
            good = "実測は 51.45 tok/s、これは正常です。"
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                # Truncated finish_reason="length" -> must return None
                srv.chat_reply = {
                    "choices": [{"message": {"role": "assistant", "content": good}, "finish_reason": "length"}],
                }
                self.assertIsNone(gateway.muse_polish_japanese(sock, q, draft))

                # Clean stop + invariants preserved -> returns polished text
                srv.chat_reply = {
                    "choices": [{"message": {"role": "assistant", "content": good}, "finish_reason": "stop"}],
                }
                self.assertEqual(gateway.muse_polish_japanese(sock, q, draft), good)
            finally:
                srv.shutdown()
                srv.server_close()


    def test_review_anomaly_never_passes_unverified_answer(self):
        q = "確認してください"
        turn = answer.Turn(q)
        body = {"messages": [{"role": "user", "content": q}]}
        result = {"choices": [{"message": {"role": "assistant", "content": "未確認の回答"}, "finish_reason": "stop"}], "usage": {}}

        # 1. answer.decide raises TimeoutError -> must propagate (never pass unverified draft as keep)
        with patch.object(answer, "decide", side_effect=TimeoutError("judge timeout")):
            with self.assertRaises(TimeoutError):
                gateway.reviewed_answer(object(), turn, body, result, MagicMock(), lambda _s: None)

        # 2. answer.decide returns unknown status -> must raise ValueError
        with patch.object(answer, "decide", return_value=("unknown_status", "x")):
            with self.assertRaises(ValueError):
                gateway.reviewed_answer(object(), turn, body, result, MagicMock(), lambda _s: None)

        # 3. Polish re-review raises exception -> must propagate (never adopt unreviewed polish)
        draft_leak = "実測は 51.45 tok/s、这是正常です。"
        good_polish = "実測は 51.45 tok/s、これは正常です。"
        result2 = {"choices": [{"message": {"role": "assistant", "content": draft_leak}, "finish_reason": "stop"}], "usage": {}}
        with patch.object(answer, "decide", side_effect=[("retry", "GROUNDING"), RuntimeError("rereview failed")]):
            with self.assertRaises(RuntimeError):
                gateway.reviewed_answer(
                    object(), answer.Turn("日本語で教えて"), body, result2, MagicMock(),
                    lambda _s: None, polish=lambda _q, _d: good_polish,
                )



    def test_v5_tool_short_answer_various_rankings_wordings_and_schema_vs_result(self):
        # 1. MCP tool-definition search vs actual tool execution classification
        schema_only_msgs = [
            {"role": "user", "content": "必ずmio-swarmのminidora_rankツールを呼んで先頭番号だけ答えてください。"},
            {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "execute", "arguments": json.dumps({"code": "return search({namespace:'mio-swarm'})"})}}]},
            {"role": "tool", "tool_call_id": "c1", "content": json.dumps([{"name": "minidora_rank", "description": "rank", "parameters": {"type": "object"}}])},
        ]
        t_text, t_kind = answer.classify_tool_messages(schema_only_msgs)
        self.assertEqual(t_kind, "schema_search")
        self.assertIn("minidora_rank", t_text)

        # After actual execution following schema search -> must classify as tool_result
        exec_after_schema = schema_only_msgs + [
            {"role": "assistant", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "execute", "arguments": json.dumps({"code": "return await tools['mio-swarm'].minidora_rank({query:'q',candidates:['a','b','c']})"})}}]},
            {"role": "tool", "tool_call_id": "c2", "content": json.dumps({"indices": [2, 0, 1]})},
        ]
        t_text2, t_kind2 = answer.classify_tool_messages(exec_after_schema)
        self.assertEqual(t_kind2, "tool_result")
        self.assertEqual(json.loads(t_text2)["indices"], [2, 0, 1])

        # 2. Same path & different rankings & different wordings: verbose 44-char draft -> FORMAT retry -> bare value -> revised-keep
        cases = [
            ("返されたindicesの先頭番号だけ答えてください。", [1, 0, 2], "minidora_rankの返却結果（indices: [1, 0, 2]）の先頭番号は「1」です。", "1"),
            ("返されたindicesの先頭番号だけ答えてください。", [2, 0, 1], "実行結果の先頭インデックスは2になります。", "2"),
            ("最も関連度の高い候補の番号のみ返して。", [0, 2, 1], "最も関連度の高い候補の番号は「0」です。", "0"),
            ("Reply with only the top index.", [2, 1, 0], "The top index is 2.", "2"),
        ]
        for q, indices, verbose_draft, bare_ans in cases:
            team = MagicMock()
            team.root = Path(".")
            team.rank.return_value = [0, 1]
            team.vote.return_value = 0
            turn = answer.Turn(q, tool=json.dumps({"indices": indices}), tool_kind="tool_result")
            body = {"messages": [{"role": "user", "content": q}, {"role": "tool", "content": turn.tool}]}
            result = {"choices": [{"message": {"content": verbose_draft}, "finish_reason": "stop"}], "usage": {"completion_tokens": 20}}
            repeat = MagicMock(return_value={"choices": [{"message": {"content": bare_ans}, "finish_reason": "stop"}], "usage": {"completion_tokens": 1}})
            with patch("answer.assess", return_value={"reason": "NONE", "overlap": 80}):
                outcome = gateway.reviewed_answer(team, turn, body, result, repeat, lambda _: None)
            self.assertEqual(outcome, "revised-keep", f"Failed case {q} / {indices}")
            self.assertEqual(result["choices"][0]["message"]["content"], bare_ans)
            self.assertEqual(repeat.call_count, 1)
            retry_req = repeat.call_args.args[0]
            self.assertEqual(retry_req.get("temperature"), 0)
            self.assertNotIn("tools", retry_req)
            self.assertEqual(team.vote.call_count, 2)  # Both initial draft and retried bare answer reviewed!

        # 3. Schema-only (unretrieved execution) & tool failure: bare answer must NOT pass review!
        for kind, content in (("schema_search", '[{"name":"minidora_rank","parameters":{}}]'), ("tool_error", "Error: backend timeout"), ("empty", "   ")):
            team = MagicMock()
            team.root = Path(".")
            team.rank.return_value = [0, 1]
            team.vote.return_value = 0
            turn = answer.Turn("先頭番号だけ答えてください。", tool=content, tool_kind=kind)
            self.assertIn(turn.source(), ("tool_schema_only", "tool_error", "tool_empty"))
            body = {"messages": [{"role": "user", "content": turn.question}, {"role": "tool", "content": content}]}
            result = {"choices": [{"message": {"content": "1"}, "finish_reason": "stop"}], "usage": {"completion_tokens": 1}}
            repeat = MagicMock(return_value={"choices": [{"message": {"content": "1"}, "finish_reason": "stop"}], "usage": {"completion_tokens": 1}})
            with patch("answer.assess", return_value={"reason": "NONE", "overlap": 50}):
                outcome = gateway.reviewed_answer(team, turn, body, result, repeat, lambda _: None)
            self.assertEqual(outcome, "abstain", f"Unverified bare answer passed for {kind}")

        # 4. Ambiguous / empty result: honest unconfirmed report must NOT be falsely rejected as FORMAT violation
        team = MagicMock()
        team.root = Path(".")
        team.rank.return_value = [0, 1]
        team.vote.return_value = 0
        turn = answer.Turn("返されたindicesの先頭番号だけ答えてください。", tool=json.dumps({"indices": []}), tool_kind="tool_result")
        body = {"messages": [{"role": "user", "content": turn.question}, {"role": "tool", "content": turn.tool}]}
        honest = "indicesが空のため先頭番号を特定できません。"
        result = {"choices": [{"message": {"content": honest}, "finish_reason": "stop"}], "usage": {"completion_tokens": 12}}
        repeat = MagicMock()
        with patch("answer.assess", return_value={"reason": "NONE", "overlap": 60}):
            outcome = gateway.reviewed_answer(team, turn, body, result, repeat, lambda _: None)
        self.assertEqual(outcome, "keep")
        self.assertEqual(result["choices"][0]["message"]["content"], honest)
        repeat.assert_not_called()



    def test_v6_probe_available_slots_measures_live_server(self):
        import http.server, socketserver, tempfile, threading

        def _serve_unix(handler_cls):
            td = tempfile.TemporaryDirectory()
            sock_path = str(Path(td.name) / "muse.sock")
            class _UnixHTTPServer(socketserver.UnixStreamServer):
                allow_reuse_address = True
            srv = _UnixHTTPServer(sock_path, handler_cls)
            t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
            t.start()
            return td, sock_path, srv, t

        # 1. Nonexistent socket path string -> returns 1 cleanly (no AttributeError)
        self.assertEqual(gateway.probe_available_slots("/tmp/nonexistent-mio.sock", dual_slot=True, timeout=0.5), 1)
        self.assertEqual(gateway.probe_available_slots("/tmp/nonexistent-mio.sock", dual_slot=False, timeout=0.5), 1)

        # 2. /slots returns 200 with 2 slot entries -> returns 2
        class _Slots2Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_GET(self):
                if self.path == "/slots":
                    b = b'[{"id":0},{"id":1}]'
                    self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        td, sp, srv, t = _serve_unix(_Slots2Handler)
        try:
            self.assertEqual(gateway.probe_available_slots(sp, dual_slot=True, timeout=1.0), 2)
        finally:
            srv.shutdown(); srv.server_close(); t.join(1.0); td.cleanup()

        # 3. --no-slots (/slots 501) + /completion verifies id_slot=1 and ballot content ("0"|"1")
        for label, status, resp_obj, expected_slots in (
            ("valid_slot1", 200, {"content": "1", "id_slot": 1}, 2),
            ("wrong_slot_id", 200, {"content": "1", "id_slot": 0}, 1),
            ("bad_content", 200, {"content": "hello", "id_slot": 1}, 1),
            ("http_400_single_slot", 400, {"error": "invalid slot"}, 1),
        ):
            seen = []
            class _CompHandler(http.server.BaseHTTPRequestHandler):
                def log_message(self, *a): pass
                def do_GET(self):
                    self.send_response(501); self.send_header("Content-Length", "0"); self.end_headers()
                def do_POST(self):
                    n = int(self.headers.get("Content-Length", "0"))
                    req_body = json.loads(self.rfile.read(n).decode("utf-8"))
                    seen.append(req_body)
                    b = json.dumps(resp_obj).encode("utf-8")
                    self.send_response(status); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
            td, sp, srv, t = _serve_unix(_CompHandler)
            try:
                got = gateway.probe_available_slots(sp, dual_slot=True, timeout=1.0)
                self.assertEqual(got, expected_slots, f"case {label}")
                self.assertEqual(len(seen), 1)
                self.assertEqual(seen[0].get("id_slot"), 1)
                self.assertEqual(seen[0].get("n_predict"), 1)
            finally:
                srv.shutdown(); srv.server_close(); t.join(1.0); td.cleanup()

    def test_v6_structured_ranking_exact_match_negated_error_wrapped_partial_ambiguous_and_explain(self):
        def _build_turn(messages):
            q = next(m["content"] for m in reversed(messages) if m["role"] == "user")
            t_text, t_kind = answer.classify_tool_messages(messages)
            turn = answer.Turn(q, tool=t_text, tool_kind=t_kind)
            top_idx, top_status = answer.extract_verified_top_index(q, turn.tool, turn.tool_kind)
            if top_status == "verified":
                turn.expected_top_index = top_idx
            elif top_status == "ambiguous":
                turn.tool_ambiguous = True
            return turn

        # 1. Cross-review repro #1: {"indices":[2,0,1]}, ask top index only, wrong draft "0" with assess=NONE & vote=0 -> MUST NOT keep!
        q_top = "返されたindicesの先頭番号だけ答えてください。"
        msgs_ok = [
            {"role": "user", "content": q_top},
            {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "execute", "arguments": json.dumps({"code": "return await tools['mio-swarm'].minidora_rank({})"})}}]},
            {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"indices": [2, 0, 1]})},
        ]
        turn_ok = _build_turn(msgs_ok)
        self.assertEqual(turn_ok.tool_kind, "tool_result")
        self.assertEqual(turn_ok.expected_top_index, "2")

        team = MagicMock()
        team.root = Path(".")
        team.rank.return_value = [0, 1]
        team.vote.return_value = 0
        res_wrong = {"choices": [{"message": {"content": "0"}, "finish_reason": "stop"}], "usage": {"completion_tokens": 1}}
        rep_still_wrong = MagicMock(side_effect=lambda *_a, **_k: {"choices": [{"message": {"content": "0"}, "finish_reason": "stop"}], "usage": {"completion_tokens": 1}})
        with patch("answer.assess", return_value={"reason": "NONE", "overlap": 90}):
            outcome = gateway.reviewed_answer(team, turn_ok, {"messages": msgs_ok}, res_wrong, rep_still_wrong, lambda _: None)
        self.assertEqual(outcome, "abstain")
        self.assertNotEqual(res_wrong["choices"][0]["message"]["content"], "0")

        # 2. Cross-review repro #2: "先頭番号は1です。エラーはありません。" must NOT bypass format check via "エラー"
        self.assertFalse(answer.is_unconfirmed_report("先頭番号は1です。エラーはありません。"))
        self.assertTrue(answer.violates_strict_short_answer(q_top, "先頭番号は1です。エラーはありません。"))

        # 3. Grounded verbose draft matching indices[0]="2" -> normalized to "2" BEFORE full review, never bypassing review
        team2 = MagicMock()
        team2.root = Path(".")
        team2.rank.return_value = [0, 1]
        team2.vote.return_value = 0
        res_verbose = {"choices": [{"message": {"content": "minidora_rankの結果（indices: [2, 0, 1]）の先頭番号は「2」です。"}, "finish_reason": "stop"}], "usage": {"completion_tokens": 20}}
        rep_unused = MagicMock()
        with patch("answer.assess", return_value={"reason": "NONE", "overlap": 80}) as mock_assess:
            outcome2 = gateway.reviewed_answer(team2, turn_ok, {"messages": msgs_ok}, res_verbose, rep_unused, lambda _: None)
        self.assertEqual(outcome2, "keep")
        self.assertEqual(res_verbose["choices"][0]["message"]["content"], "2")
        # Full review ran on normalized "2"
        self.assertEqual(mock_assess.call_args.args[-1], "2")
        self.assertEqual(team2.vote.call_count, 1)
        rep_unused.assert_not_called()

        # 4. Wrapped failure JSON -> classified as tool_error, bare answer rejected
        msgs_wrapped_err = [
            {"role": "user", "content": q_top},
            {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "execute", "arguments": json.dumps({"code": "return await tools['mio-swarm'].minidora_rank({})"})}}]},
            {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"content": [{"type": "text", "text": json.dumps({"ok": False, "status": "error", "message": "timeout"})}]})},
        ]
        turn_werr = _build_turn(msgs_wrapped_err)
        self.assertEqual(turn_werr.tool_kind, "tool_error")
        self.assertIsNone(turn_werr.expected_top_index)
        res_werr = {"choices": [{"message": {"content": "1"}, "finish_reason": "stop"}], "usage": {"completion_tokens": 1}}
        with patch("answer.assess", return_value={"reason": "NONE", "overlap": 50}):
            self.assertEqual(gateway.reviewed_answer(team, turn_werr, {"messages": msgs_wrapped_err}, res_werr, rep_still_wrong, lambda _: None), "abstain")

        # 5. Parallel partial failure -> classified as partial_error, bare answer rejected
        msgs_partial = [
            {"role": "user", "content": q_top},
            {"role": "assistant", "tool_calls": [
                {"id": "p1", "type": "function", "function": {"name": "execute", "arguments": json.dumps({"code": "return await tools.a.run()"})}},
                {"id": "p2", "type": "function", "function": {"name": "execute", "arguments": json.dumps({"code": "return await tools.b.run()"})}},
            ]},
            {"role": "tool", "tool_call_id": "p1", "content": json.dumps({"indices": [1, 0, 2]})},
            {"role": "tool", "tool_call_id": "p2", "content": "Error: peer timed out"},
        ]
        turn_part = _build_turn(msgs_partial)
        self.assertEqual(turn_part.tool_kind, "partial_error")
        self.assertIsNone(turn_part.expected_top_index)
        res_part = {"choices": [{"message": {"content": "1"}, "finish_reason": "stop"}], "usage": {"completion_tokens": 1}}
        with patch("answer.assess", return_value={"reason": "NONE", "overlap": 50}):
            self.assertEqual(gateway.reviewed_answer(team, turn_part, {"messages": msgs_partial}, res_part, rep_still_wrong, lambda _: None), "abstain")

        # 6. Ambiguous / tied ranking -> bare guess rejected, honest unconfirmed report kept
        msgs_tied = [
            {"role": "user", "content": q_top},
            {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "execute", "arguments": json.dumps({"code": "return await tools['mio-swarm'].minidora_rank({})"})}}]},
            {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"indices": [1, 0], "scores": [0.8, 0.8]})},
        ]
        turn_tied = _build_turn(msgs_tied)
        self.assertTrue(turn_tied.tool_ambiguous)
        self.assertIsNone(turn_tied.expected_top_index)
        res_guess = {"choices": [{"message": {"content": "1"}, "finish_reason": "stop"}], "usage": {"completion_tokens": 1}}
        with patch("answer.assess", return_value={"reason": "NONE", "overlap": 60}):
            self.assertEqual(gateway.reviewed_answer(team, turn_tied, {"messages": msgs_tied}, res_guess, rep_still_wrong, lambda _: None), "abstain")

        # 7. Explanation also requested -> prose allowed and kept
        q_exp = "返されたindicesの先頭番号と理由も説明してください。"
        msgs_exp = [
            {"role": "user", "content": q_exp},
            {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "execute", "arguments": json.dumps({"code": "return await tools['mio-swarm'].minidora_rank({})"})}}]},
            {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"indices": [2, 0, 1]})},
        ]
        turn_exp = _build_turn(msgs_exp)
        self.assertIsNone(turn_exp.expected_top_index)
        prose = "先頭番号は2です。クエリとの関連スコアが最も高いためです。"
        res_exp = {"choices": [{"message": {"content": prose}, "finish_reason": "stop"}], "usage": {"completion_tokens": 20}}
        with patch("answer.assess", return_value={"reason": "NONE", "overlap": 80}):
            self.assertEqual(gateway.reviewed_answer(team, turn_exp, {"messages": msgs_exp}, res_exp, rep_unused, lambda _: None), "keep")
        self.assertEqual(res_exp["choices"][0]["message"]["content"], prose)

    def test_v7_strict_affirmative_normalization_hedged_unconfirmed_and_score_validation(self):
        q_top = "返されたindicesの先頭番号だけ答えてください。"

        # 1. Single affirmative statement vs negation / multi-sentence / conflicting numbers / hedge
        self.assertTrue(answer.draft_agrees_with_top_index("2", "2"))
        self.assertTrue(answer.draft_agrees_with_top_index("「2」", "2"))
        self.assertTrue(answer.draft_agrees_with_top_index("先頭番号は2です。", "2"))
        self.assertTrue(answer.draft_agrees_with_top_index("1番目の番号は2です。", "2"))
        self.assertTrue(answer.draft_agrees_with_top_index("The top index is 2.", "2"))
        self.assertTrue(answer.draft_agrees_with_top_index("indices: [2, 0, 1] の先頭番号は2です。", "2"))

        for bad_draft in (
            "先頭番号は2ではありません。正しくは0です。",
            "先頭番号は2ではなく0です。",
            "先頭番号は2または0です。",
            "先頭番号はおそらく2です。",
            "先頭番号は2です。次点は0です。",
            "先頭番号は2です。エラーはありません。",
            "indices: [0, 2, 1] の先頭番号は2です。",
            "確認できませんが、おそらく2です",
            "Top index is not 2; it is 0.",
        ):
            self.assertFalse(answer.draft_agrees_with_top_index(bad_draft, "2"), bad_draft)

        # End-to-end: "先頭番号は2ではありません。正しくは0です。" must NOT be normalized to "2"
        msgs_ok = [
            {"role": "user", "content": q_top},
            {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "execute", "arguments": json.dumps({"code": "return await tools['mio-swarm'].minidora_rank({})"})}}]},
            {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"indices": [2, 0, 1], "scores": [0.9, 0.5, 0.1]})},
        ]
        t_text, t_kind = answer.classify_tool_messages(msgs_ok)
        top_idx, top_status = answer.extract_verified_top_index(q_top, t_text, t_kind)
        self.assertEqual((top_idx, top_status), ("2", "verified"))
        turn_ok = answer.Turn(q_top, tool=t_text, tool_kind=t_kind, expected_top_index=top_idx)
        team = MagicMock()
        team.root = Path(".")
        team.rank.return_value = [0, 1]
        team.vote.return_value = 0
        res_neg = {"choices": [{"message": {"content": "先頭番号は2ではありません。正しくは0です。"}, "finish_reason": "stop"}], "usage": {"completion_tokens": 16}}
        rep_neg = MagicMock(side_effect=lambda *_a, **_k: {"choices": [{"message": {"content": "0"}, "finish_reason": "stop"}], "usage": {"completion_tokens": 1}})
        with patch("answer.assess", return_value={"reason": "NONE", "overlap": 85}):
            outcome = gateway.reviewed_answer(team, turn_ok, {"messages": msgs_ok}, res_neg, rep_neg, lambda _: None)
        self.assertEqual(outcome, "abstain")
        self.assertNotEqual(res_neg["choices"][0]["message"]["content"], "2")

        # 2. Pure unconfirmed vs hedged/concessive guess
        self.assertTrue(answer.is_unconfirmed_report("確認できませんでした。"))
        self.assertTrue(answer.is_unconfirmed_report("結果が曖昧なため特定できません。"))
        for hedged in (
            "確認できませんが、おそらく1です",
            "特定できませんが、たぶん1です。",
            "確認できませんが、答えは1です。",
            "cannot determine, probably 1",
        ):
            self.assertFalse(answer.is_unconfirmed_report(hedged), hedged)

        # End-to-end: hedged guess on ambiguous result must NOT pass as unconfirmed
        turn_amb = answer.Turn(q_top, tool=json.dumps({"indices": [1, 0], "scores": [0.8, 0.8]}), tool_kind="tool_result", tool_ambiguous=True)
        res_hedge = {"choices": [{"message": {"content": "確認できませんが、おそらく1です"}, "finish_reason": "stop"}], "usage": {"completion_tokens": 12}}
        rep_hedge = MagicMock(side_effect=lambda *_a, **_k: {"choices": [{"message": {"content": "確認できませんが、おそらく1です"}, "finish_reason": "stop"}], "usage": {"completion_tokens": 12}})
        with patch("answer.assess", return_value={"reason": "NONE", "overlap": 70}):
            outcome_h = gateway.reviewed_answer(team, turn_amb, {"messages": msgs_ok}, res_hedge, rep_hedge, lambda _: None)
        self.assertEqual(outcome_h, "abstain")

        # 3. Score / rank validation: ties, invalid/NaN/bool/len-mismatch, and ranking contradictions -> ambiguous
        for bad_payload in (
            {"indices": [2, 0, 1], "scores": [0.8, 0.8, 0.1]},
            {"indices": [2, 0, 1], "scores": [0.3, 0.9, 0.1]},
            {"indices": [2, 0, 1], "scores": [0.9, 0.2, 0.5]},
            {"indices": [2, 0, 1], "scores": [0.9, 0.5]},
            {"indices": [2, 0, 1], "scores": ["bad", 0.5, 0.1]},
            {"indices": [2, 0, 1], "scores": [True, 0.5, 0.1]},
            {"indices": [2, 0, 1], "scores": "0.9"},
        ):
            self.assertEqual(
                answer.extract_verified_top_index(q_top, json.dumps(bad_payload), "tool_result"),
                (None, "ambiguous"),
                bad_payload,
            )
        # NaN / Inf via raw JSON
        self.assertEqual(
            answer.extract_verified_top_index(q_top, '{"indices": [2, 0], "scores": [NaN, 0.1]}', "tool_result"),
            (None, "ambiguous"),
        )
        self.assertEqual(
            answer.extract_verified_top_index(q_top, '{"indices": [2, 0], "scores": [Infinity, 0.1]}', "tool_result"),
            (None, "ambiguous"),
        )

    def test_v7_metrics_not_errors_and_same_batch_tool_plus_schema_search(self):
        # Normal metric outputs must NOT be misclassified as tool_error
        for ok_metric in (
            "Error rate: 0.02",
            "Failed login count: 0",
            "Error count: 0",
            "Errors: 0",
            "エラー率: 0.02",
            "失敗件数: 0",
            json.dumps({"error_rate": 0.02, "failed_login_count": 0}),
        ):
            self.assertFalse(answer._is_tool_error_output(ok_metric), ok_metric)

        # Real errors remain classified as tool_error
        for real_err in (
            "Error: connection refused",
            "Error executing tool",
            "Failed to read file",
            "Failed: timeout",
            "Traceback (most recent call last):\nValueError: x",
            "Exception: boom",
            "エラー: 接続失敗",
            "失敗しました",
            "command finished with exit code: 1",
        ):
            self.assertTrue(answer._is_tool_error_output(real_err), real_err)

        # Same-batch mix of real tool_result + schema_search (in BOTH orders) -> returns real tool_result
        schema_json = json.dumps([{"name": "minidora_rank", "description": "rank items", "inputSchema": {"type": "object"}}])
        result_json = json.dumps({"indices": [2, 0, 1], "scores": [0.9, 0.4, 0.1]})
        for order_name, tool_msgs in (
            ("result_then_schema", [
                {"role": "tool", "tool_call_id": "c1", "content": result_json},
                {"role": "tool", "tool_call_id": "c2", "content": schema_json},
            ]),
            ("schema_then_result", [
                {"role": "tool", "tool_call_id": "c2", "content": schema_json},
                {"role": "tool", "tool_call_id": "c1", "content": result_json},
            ]),
        ):
            msgs = [
                {"role": "user", "content": "先頭番号だけ答えてください。"},
                {"role": "assistant", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "execute", "arguments": json.dumps({"code": "return await tools['mio-swarm'].minidora_rank({})"})}},
                    {"id": "c2", "type": "function", "function": {"name": "execute", "arguments": json.dumps({"code": "return search('rank')"})}},
                ]},
                *tool_msgs,
            ]
            txt, kind = answer.classify_tool_messages(msgs)
            self.assertEqual(kind, "tool_result", order_name)
            self.assertEqual(txt, result_json, order_name)

        # Same-batch tool_error + schema_search -> returns tool_error
        msgs_err_schema = [
            {"role": "user", "content": "先頭番号だけ答えてください。"},
            {"role": "assistant", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "execute", "arguments": json.dumps({"code": "return await tools['mio-swarm'].minidora_rank({})"})}},
                {"id": "c2", "type": "function", "function": {"name": "execute", "arguments": json.dumps({"code": "return search('rank')"})}},
            ]},
            {"role": "tool", "tool_call_id": "c1", "content": "Error: upstream failed"},
            {"role": "tool", "tool_call_id": "c2", "content": schema_json},
        ]
        _txt, kind = answer.classify_tool_messages(msgs_err_schema)
        self.assertEqual(kind, "tool_error")

    def test_v7_polish_rejects_number_or_identifier_reordering_and_injection(self):
        q = "結果を日本語で簡潔に伝えて"
        draft = "Aは1、Bは2です。これは確認済みの結果です。"
        # Valid polish preserving exact order of identifiers and numbers
        self.assertTrue(gateway.polish_preserves_invariants(q, draft, "Aは1、Bは2となります。確認済みの結果です。", finish_reason="stop"))
        # Number swap rejected ("Aは1、Bは2" -> "Aは2、Bは1")
        self.assertFalse(gateway.polish_preserves_invariants(q, draft, "Aは2、Bは1です。これは確認済みの結果です。", finish_reason="stop"))
        # Label swap rejected ("Aは1、Bは2" -> "Bは1、Aは2")
        self.assertFalse(gateway.polish_preserves_invariants(q, draft, "Bは1、Aは2です。これは確認済みの結果です。", finish_reason="stop"))
        # Identifier injection rejected (adds C or new technical identifier)
        self.assertFalse(gateway.polish_preserves_invariants(q, draft, "Aは1、Bは2、Cは未確認です。これは確認済みの結果です。", finish_reason="stop"))
        self.assertFalse(gateway.polish_preserves_invariants(q, draft, "Aは1、Bは2です。補足: extra_flag_v1 を確認しました。", finish_reason="stop"))
        # Technical identifier reorder rejected
        draft_tech = "foo_alpha は 10、foo_beta は 20 です。"
        self.assertFalse(gateway.polish_preserves_invariants(q, draft_tech, "foo_beta は 10、foo_alpha は 20 です。", finish_reason="stop"))

    def test_v7_probe_available_slots_strict_fallback_id_slot_and_deadline(self):
        import http.server, socketserver, tempfile, threading, time

        def _serve_unix(handler_cls):
            td = tempfile.TemporaryDirectory()
            sock_path = str(Path(td.name) / "muse.sock")
            class _UnixHTTPServer(socketserver.UnixStreamServer):
                allow_reuse_address = True
            srv = _UnixHTTPServer(sock_path, handler_cls)
            t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
            t.start()
            return td, sock_path, srv, t

        # 1. Invalid inputs degrade cleanly to 1 without raising
        self.assertEqual(gateway.probe_available_slots(None, dual_slot=True, timeout=0.5), 1)
        self.assertEqual(gateway.probe_available_slots("", dual_slot=True, timeout=0.5), 1)
        self.assertEqual(gateway.probe_available_slots("/tmp/nonexistent.sock", dual_slot=True, timeout=0), 1)
        self.assertEqual(gateway.probe_available_slots("/tmp/nonexistent.sock", dual_slot=True, timeout="bad"), 1)

        # 2. Fallback ONLY on /slots 404 or 501; 500/503/malformed-200 MUST NOT call /completion
        for slots_status, slots_body in (
            (500, b"internal error"),
            (503, b"busy"),
            (200, b'{"not": "a list"}'),
        ):
            post_called = []
            class _NoFallbackHandler(http.server.BaseHTTPRequestHandler):
                def log_message(self, *a): pass
                def do_GET(self):
                    self.send_response(slots_status)
                    self.send_header("Content-Length", str(len(slots_body)))
                    self.end_headers()
                    self.wfile.write(slots_body)
                def do_POST(self):
                    post_called.append(True)
                    b = b'{"content":"1","id_slot":1}'
                    self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
            td, sp, srv, t = _serve_unix(_NoFallbackHandler)
            try:
                self.assertEqual(gateway.probe_available_slots(sp, dual_slot=True, timeout=1.0), 1)
                self.assertEqual(post_called, [], f"unexpected fallback for /slots {slots_status}")
            finally:
                srv.shutdown(); srv.server_close(); t.join(1.0); td.cleanup()

        # 3. /slots 404 & 501 fallback: strict id_slot (missing / bool / str / wrong int) & content checks
        for label, slots_code, resp_bytes, expected_slots in (
            ("404_valid_0", 404, json.dumps({"content": "0", "id_slot": 1}).encode(), 2),
            ("501_valid_1", 501, json.dumps({"content": "1", "id_slot": 1}).encode(), 2),
            ("501_missing_id_slot", 501, json.dumps({"content": "1"}).encode(), 1),
            ("501_bool_id_slot", 501, json.dumps({"content": "1", "id_slot": True}).encode(), 1),
            ("501_str_id_slot", 501, json.dumps({"content": "1", "id_slot": "1"}).encode(), 1),
            ("501_wrong_id_slot", 501, json.dumps({"content": "1", "id_slot": 0}).encode(), 1),
            ("501_non_str_content", 501, json.dumps({"content": 1, "id_slot": 1}).encode(), 1),
            ("501_malformed_json", 501, b"not-json", 1),
        ):
            class _StrictCompHandler(http.server.BaseHTTPRequestHandler):
                def log_message(self, *a): pass
                def do_GET(self):
                    self.send_response(slots_code); self.send_header("Content-Length", "0"); self.end_headers()
                def do_POST(self):
                    n = int(self.headers.get("Content-Length", "0"))
                    _ = self.rfile.read(n)
                    self.send_response(200); self.send_header("Content-Length", str(len(resp_bytes))); self.end_headers(); self.wfile.write(resp_bytes)
            td, sp, srv, t = _serve_unix(_StrictCompHandler)
            try:
                self.assertEqual(gateway.probe_available_slots(sp, dual_slot=True, timeout=1.0), expected_slots, label)
            finally:
                srv.shutdown(); srv.server_close(); t.join(1.0); td.cleanup()

        # 4. Combined GET + POST deadline: slow GET + slow POST exceeds total timeout -> degrades to 1 promptly
        class _SlowHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_GET(self):
                time.sleep(0.18)
                try:
                    self.send_response(501); self.send_header("Content-Length", "0"); self.end_headers()
                except OSError:
                    pass
            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(n)
                time.sleep(0.35)
                try:
                    b = b'{"content":"1","id_slot":1}'
                    self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
                except OSError:
                    pass
        td, sp, srv, t = _serve_unix(_SlowHandler)
        try:
            t0 = time.monotonic()
            got = gateway.probe_available_slots(sp, dual_slot=True, timeout=0.25)
            elapsed = time.monotonic() - t0
            self.assertEqual(got, 1)
            self.assertLess(elapsed, 0.55)
        finally:
            srv.shutdown(); srv.server_close(); t.join(1.0); td.cleanup()

    def test_v8_separate_sentence_unconfirmed_interrogative_multiline_error_jp_ident_and_chunked_deadline(self):
        import http.server, socketserver, tempfile, threading, time

        q_top = "返されたindicesの先頭番号だけ答えてください。"

        # 1a. Separate-sentence concrete answers after unconfirmed statements must NOT pass as pure unconfirmed
        for mixed_unconfirmed in (
            "確認できません。先頭番号は1です。",
            "indicesは空です。先頭番号は1です。",
            "確認できませんでした。1です。",
            "取得できません。答えは2です。",
        ):
            self.assertFalse(answer.is_unconfirmed_report(mixed_unconfirmed), mixed_unconfirmed)
        # Legitimate multi-sentence pure unconfirmed reports remain True
        self.assertTrue(answer.is_unconfirmed_report("回答の根拠を確認できませんでした。条件をもう少し教えてください。"))
        self.assertTrue(answer.is_unconfirmed_report("ツールエラーのため確認できませんでした。実行結果を確認してください。"))

        # End-to-end: "indicesは空です。先頭番号は1です。" on empty tool output must NOT be kept
        msgs_empty = [
            {"role": "user", "content": q_top},
            {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "execute", "arguments": json.dumps({"code": "return await tools['mio-swarm'].minidora_rank({})"})}}]},
            {"role": "tool", "tool_call_id": "c1", "content": ""},
        ]
        turn_empty = answer.Turn(q_top, tool="", tool_kind="empty")
        team = MagicMock()
        team.root = Path(".")
        team.rank.return_value = [0, 1]
        team.vote.return_value = 0
        res_mix = {"choices": [{"message": {"content": "indicesは空です。先頭番号は1です。"}, "finish_reason": "stop"}], "usage": {"completion_tokens": 14}}
        rep_mix = MagicMock(side_effect=lambda *_a, **_k: {"choices": [{"message": {"content": "indicesは空です。先頭番号は1です。"}, "finish_reason": "stop"}], "usage": {"completion_tokens": 14}})
        with patch("answer.assess", return_value={"reason": "NONE", "overlap": 70}):
            self.assertEqual(gateway.reviewed_answer(team, turn_empty, {"messages": msgs_empty}, res_mix, rep_mix, lambda _: None), "abstain")

        # 1b. Interrogative / conjectural drafts must NOT be treated as affirmative agreement
        for non_affirmative in (
            "先頭番号は2ですか？",
            "先頭番号は2ですか。",
            "先頭番号は2でしょう。",
            "先頭番号は2でしょうか？",
            "先頭番号は2だと思います。",
            "先頭番号は2のようです。",
            "Is the top index 2?",
        ):
            self.assertFalse(answer.draft_agrees_with_top_index(non_affirmative, "2"), non_affirmative)
        self.assertTrue(answer.draft_agrees_with_top_index("先頭番号は2です。", "2"))

        # 2. Line-by-line error inspection: metric on line 1 + real error on line 2 -> tool_error
        self.assertTrue(answer._is_tool_error_output("Error rate: 0.02\nError: timeout"))
        self.assertTrue(answer._is_tool_error_output("Failed login count: 0\nFailed to connect"))
        self.assertTrue(answer._is_tool_error_output("Error rate: 0.02\nエラー: タイムアウト"))
        self.assertFalse(answer._is_tool_error_output("Error rate: 0.02\nFailed login count: 0"))

        # 3. Polish invariant: block lowercase ASCII identifier injection/removal/reorder in Japanese prose
        q_jp = "処理状況を日本語で簡潔に伝えて"
        draft_alpha = "alpha の処理は完了。"
        self.assertTrue(gateway.polish_preserves_invariants(q_jp, draft_alpha, "alpha の処理が完了しました。", finish_reason="stop"))
        self.assertFalse(gateway.polish_preserves_invariants(q_jp, draft_alpha, "alpha と beta の処理は完了。", finish_reason="stop"))
        self.assertFalse(gateway.polish_preserves_invariants(q_jp, draft_alpha, "処理が完了しました。", finish_reason="stop"))
        self.assertFalse(gateway.polish_preserves_invariants(q_jp, "alpha と beta の処理は完了。", "beta と alpha の処理は完了。", finish_reason="stop"))
        # Normal English prose rephrasing (non-Japanese context) still allowed when technical invariants unchanged
        self.assertTrue(gateway.polish_preserves_invariants("Summarize status", "The task is done for E_OK_1.", "This task was completed for E_OK_1.", finish_reason="stop"))

        # 4. Slot probe total wall-clock deadline enforced on slow chunked/trickle responses
        def _serve_unix(handler_cls):
            td = tempfile.TemporaryDirectory()
            sock_path = str(Path(td.name) / "muse.sock")
            class _UnixHTTPServer(socketserver.UnixStreamServer):
                allow_reuse_address = True
            srv = _UnixHTTPServer(sock_path, handler_cls)
            t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
            t.start()
            return td, sock_path, srv, t

        # 4a. Slow chunked /slots response (trickles 1 chunk every 0.06s -> ~0.54s total > 0.20s deadline) -> degrades to 1 promptly
        class _SlowChunkedSlots(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def log_message(self, *a): pass
            def do_GET(self):
                self.send_response(200)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                for ch in [b"[", b"{", b'"id":0', b"}", b",", b"{", b'"id":1', b"}", b"]"]:
                    time.sleep(0.06)
                    try:
                        self.wfile.write(f"{len(ch):x}\r\n".encode() + ch + b"\r\n")
                        self.wfile.flush()
                    except OSError:
                        return
                try:
                    self.wfile.write(b"0\r\n\r\n"); self.wfile.flush()
                except OSError:
                    pass
        td, sp, srv, t = _serve_unix(_SlowChunkedSlots)
        try:
            t0 = time.monotonic()
            got = gateway.probe_available_slots(sp, dual_slot=True, timeout=0.20)
            elapsed = time.monotonic() - t0
            self.assertEqual(got, 1)
            self.assertLess(elapsed, 0.45)
        finally:
            srv.shutdown(); srv.server_close(); t.join(1.0); td.cleanup()

        # 4b. /slots 501 + slow chunked /completion fallback exceeding total deadline -> degrades to 1 promptly
        class _SlowChunkedFallback(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def log_message(self, *a): pass
            def do_GET(self):
                self.send_response(501); self.send_header("Content-Length", "0"); self.end_headers()
            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(n)
                self.send_response(200)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                for ch in [b"{", b'"content":"1",', b'"id_slot":1', b"}"]:
                    time.sleep(0.09)
                    try:
                        self.wfile.write(f"{len(ch):x}\r\n".encode() + ch + b"\r\n")
                        self.wfile.flush()
                    except OSError:
                        return
                try:
                    self.wfile.write(b"0\r\n\r\n"); self.wfile.flush()
                except OSError:
                    pass
        td, sp, srv, t = _serve_unix(_SlowChunkedFallback)
        try:
            t0 = time.monotonic()
            got = gateway.probe_available_slots(sp, dual_slot=True, timeout=0.20)
            elapsed = time.monotonic() - t0
            self.assertEqual(got, 1)
            self.assertLess(elapsed, 0.45)
        finally:
            srv.shutdown(); srv.server_close(); t.join(1.0); td.cleanup()

        # 4c. Fast chunked /slots 200 within deadline still succeeds and returns 2
        class _FastChunkedSlots(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def log_message(self, *a): pass
            def do_GET(self):
                self.send_response(200)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                for ch in [b'[{"id":0},', b'{"id":1}]']:
                    self.wfile.write(f"{len(ch):x}\r\n".encode() + ch + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n"); self.wfile.flush()
        td, sp, srv, t = _serve_unix(_FastChunkedSlots)
        try:
            self.assertEqual(gateway.probe_available_slots(sp, dual_slot=True, timeout=1.0), 2)
        finally:
            srv.shutdown(); srv.server_close(); t.join(1.0); td.cleanup()

    def test_v9_rerank_minidora_top1_guardrails_and_header_deadline(self):
        import http.server, socketserver, tempfile, threading, time

        def _serve_unix(handler_cls):
            td = tempfile.TemporaryDirectory()
            sock_path = str(Path(td.name) / "muse.sock")
            class _UnixHTTPServer(socketserver.UnixStreamServer):
                allow_reuse_address = True
            srv = _UnixHTTPServer(sock_path, handler_cls)
            t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
            t.start()
            return td, sock_path, srv, t

        # 1. Normal 3-candidate rerank: base [1, 0, 2], Slot-1 picks 2 -> [2, 1, 0] (preserves relative order of rest)
        seen_reqs = []
        class _OkRerankHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                seen_reqs.append(json.loads(self.rfile.read(n).decode("utf-8")))
                b = json.dumps({"content": "2", "id_slot": 1}).encode("utf-8")
                self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        td, sp, srv, t = _serve_unix(_OkRerankHandler)
        try:
            lock = threading.Lock()
            base = [1, 0, 2]
            cands = ["候補A", "候補B", "候補C"]
            got = gateway.rerank_minidora_top1(sp, "質問", cands, base, dual_slot=True, timeout=2.0, lock=lock)
            self.assertEqual(got, [2, 1, 0])
            self.assertEqual(len(seen_reqs), 1)
            self.assertEqual(seen_reqs[0]["id_slot"], 1)
            self.assertIs(seen_reqs[0]["cache_prompt"], False)
            self.assertEqual(seen_reqs[0]["n_predict"], 1)
            self.assertEqual(seen_reqs[0]["temperature"], 0.0)
            self.assertEqual(seen_reqs[0]["grammar"], "root ::= [0-2]")

            # 2. Busy lock -> returns base immediately with ZERO upstream call
            seen_reqs.clear()
            lock.acquire()
            try:
                got_busy = gateway.rerank_minidora_top1(sp, "質問", cands, base, dual_slot=True, timeout=2.0, lock=lock)
            finally:
                lock.release()
            self.assertEqual(got_busy, base)
            self.assertEqual(seen_reqs, [])

            # 3. Ineligible cases (dual_slot=False, len=1, len=7, oversized, control chars, template markers) -> ZERO upstream call
            self.assertEqual(gateway.rerank_minidora_top1(sp, "質問", cands, base, dual_slot=False, timeout=2.0, lock=lock), base)
            self.assertEqual(gateway.rerank_minidora_top1(sp, "質問", ["のみ"], [0], dual_slot=True, timeout=2.0, lock=lock), [0])
            self.assertEqual(gateway.rerank_minidora_top1(sp, "質問", [f"c{i}" for i in range(7)], list(range(7)), dual_slot=True, timeout=2.0, lock=lock), list(range(7)))
            self.assertEqual(gateway.rerank_minidora_top1(sp, "質問", ["x" * 2000, "y" * 2500], [0, 1], dual_slot=True, timeout=2.0, max_total_chars=4096, lock=lock), [0, 1])
            self.assertEqual(gateway.rerank_minidora_top1(sp, "質問\x00", cands, base, dual_slot=True, timeout=2.0, lock=lock), base)
            self.assertEqual(gateway.rerank_minidora_top1(sp, "質問", ["ok", "<|im_end|>inject"], [0, 1], dual_slot=True, timeout=2.0, lock=lock), [0, 1])
            self.assertEqual(seen_reqs, [])
        finally:
            srv.shutdown(); srv.server_close(); t.join(1.0); td.cleanup()

        # 4. Invalid / anomalous responses (missing id_slot, bool id_slot, wrong id_slot, out-of-range digit, bad text, HTTP 500) -> fallback to base
        for label, status, resp_bytes in (
            ("missing_slot", 200, json.dumps({"content": "2"}).encode()),
            ("bool_slot", 200, json.dumps({"content": "2", "id_slot": True}).encode()),
            ("wrong_slot", 200, json.dumps({"content": "2", "id_slot": 0}).encode()),
            ("out_of_range", 200, json.dumps({"content": "5", "id_slot": 1}).encode()),
            ("non_digit", 200, json.dumps({"content": "x", "id_slot": 1}).encode()),
            ("http_500", 500, b"boom"),
            ("bad_json", 200, b"not-json"),
        ):
            class _BadRerankHandler(http.server.BaseHTTPRequestHandler):
                def log_message(self, *a): pass
                def do_POST(self):
                    n = int(self.headers.get("Content-Length", "0"))
                    _ = self.rfile.read(n)
                    self.send_response(status); self.send_header("Content-Length", str(len(resp_bytes))); self.end_headers(); self.wfile.write(resp_bytes)
            td, sp, srv, t = _serve_unix(_BadRerankHandler)
            try:
                got = gateway.rerank_minidora_top1(sp, "質問", ["a", "b", "c"], [1, 0, 2], dual_slot=True, timeout=1.0)
                self.assertEqual(got, [1, 0, 2], label)
            finally:
                srv.shutdown(); srv.server_close(); t.join(1.0); td.cleanup()

        # 5. Slow HTTP header trickle exceeding total wall-clock deadline -> immediate fallback to base
        class _SlowHeaderHandler(socketserver.StreamRequestHandler):
            def handle(self):
                _ = self.rfile.read1(4096)
                for line in (b"HTTP/1.1 200 OK\r\n", b"X-1: a\r\n", b"X-2: b\r\n", b"X-3: c\r\n", b"X-4: d\r\n", b"Content-Length: 26\r\n\r\n"):
                    time.sleep(0.07)
                    try:
                        self.wfile.write(line); self.wfile.flush()
                    except OSError:
                        return
        td, sp, srv, t = _serve_unix(_SlowHeaderHandler)
        try:
            t0 = time.monotonic()
            got = gateway.rerank_minidora_top1(sp, "質問", ["a", "b", "c"], [1, 0, 2], dual_slot=True, timeout=0.20)
            elapsed = time.monotonic() - t0
            self.assertEqual(got, [1, 0, 2])
            self.assertLess(elapsed, 0.45)
        finally:
            srv.shutdown(); srv.server_close(); t.join(1.0); td.cleanup()

    def test_v9_answer_and_polish_review_fixes(self):
        # 1. "先頭番号は1の可能性があります（確認できません）。" -> NOT pure unconfirmed
        self.assertFalse(answer.is_unconfirmed_report("先頭番号は1の可能性があります（確認できません）。"))
        self.assertFalse(answer.is_unconfirmed_report("The top index might possibly be 1 (unconfirmed)."))

        # 2. Japanese & English tied unconfirmed reports -> pure unconfirmed (True)
        self.assertTrue(answer.is_unconfirmed_report("同点なので先頭番号は一意に決まりません。"))
        self.assertTrue(answer.is_unconfirmed_report("The top candidates are tied, so the top index cannot be uniquely determined."))
        self.assertTrue(answer.is_unconfirmed_report("Scores are tied; no single top index."))
        # Tied with hedged guess remains False
        self.assertFalse(answer.is_unconfirmed_report("同点ですが、おそらく1です。"))
        self.assertFalse(answer.is_unconfirmed_report("Scores are tied, probably 1."))

        # 3. Normal prose starting with "Exception" from read tool -> NOT tool_error
        self.assertFalse(answer._is_tool_error_output("Exception handling is important."))
        self.assertFalse(answer._is_tool_error_output("Exception safety in modern C++"))
        # Real exception/traceback lines remain tool_error
        self.assertTrue(answer._is_tool_error_output("Exception: boom"))
        self.assertTrue(answer._is_tool_error_output("Exception occurred in worker"))
        self.assertTrue(answer._is_tool_error_output("Traceback (most recent call last):\nValueError: x"))

        # 4. Polish invariant catches digit-leading identifier mutation (1st_flag -> 1st_token)
        q_jp = "結果を日本語で伝えて"
        self.assertFalse(gateway.polish_preserves_invariants(q_jp, "1st_flag を有効にしました。", "1st_token を有効にしました。", finish_reason="stop"))
        self.assertTrue(gateway.polish_preserves_invariants(q_jp, "1st_flag を有効にしました。", "1st_flag を有効化しました。", finish_reason="stop"))

    def test_v9_http_minidora_rank_route_default_off_vs_opt_in(self):
        import hashlib, http.client, http.server, socket, socketserver, tempfile, threading

        td = tempfile.TemporaryDirectory()
        muse_sock = str(Path(td.name) / "muse.sock")
        api_sock = str(Path(td.name) / "api.sock")
        seen_muse = []

        class _MockMuse(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                seen_muse.append(json.loads(self.rfile.read(n).decode("utf-8")))
                b = json.dumps({"content": "2", "id_slot": 1}).encode("utf-8")
                self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        class _UnixSrv(socketserver.UnixStreamServer):
            allow_reuse_address = True

        muse_srv = _UnixSrv(muse_sock, _MockMuse)
        t_muse = threading.Thread(target=muse_srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        t_muse.start()

        gw_srv = gateway.Server(api_sock, gateway.Handler)
        gw_srv.digest = hashlib.sha256(b"test-token").digest()
        gw_srv.upstream = muse_sock
        gw_srv.dual_slot = True
        gw_srv.rank = lambda _q, _c: [1, 0, 2]
        gw_srv.rank_rerank_lock = threading.Lock()
        t_gw = threading.Thread(target=gw_srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        t_gw.start()

        def _post_rank():
            class _U(http.client.HTTPConnection):
                def connect(self):
                    self.sock = socket.socket(socket.AF_UNIX)
                    self.sock.settimeout(self.timeout)
                    self.sock.connect(api_sock)
            c = _U("localhost", timeout=5.0)
            try:
                body = json.dumps({"query": "質問", "candidates": ["A", "B", "C"]}).encode("utf-8")
                c.request("POST", "/v1/minidora/rank", body, {"Content-Type": "application/json", "Authorization": "Bearer test-token"})
                r = c.getresponse()
                return r.status, json.loads(r.read().decode("utf-8"))
            finally:
                c.close()

        try:
            # Default OFF -> returns base order [1, 0, 2] with ZERO upstream calls
            self.assertFalse(gw_srv.rank_rerank)
            st, res = _post_rank()
            self.assertEqual(st, 200)
            self.assertEqual(res, {"indices": [1, 0, 2]})
            self.assertEqual(seen_muse, [])

            # Opt-in ON -> promotes picked 2 to front, preserves [1, 0] relative order -> [2, 1, 0]
            gw_srv.rank_rerank = True
            st2, res2 = _post_rank()
            self.assertEqual(st2, 200)
            self.assertEqual(res2, {"indices": [2, 1, 0]})
            self.assertEqual(len(seen_muse), 1)
            self.assertEqual(seen_muse[0]["id_slot"], 1)

            # Direct internal server.rank call still does NOT invoke upstream rerank
            self.assertEqual(gw_srv.rank("質問", ["A", "B", "C"]), [1, 0, 2])
            self.assertEqual(len(seen_muse), 1)
        finally:
            gw_srv.shutdown(); gw_srv.server_close(); t_gw.join(1.0)
            muse_srv.shutdown(); muse_srv.server_close(); t_muse.join(1.0)
            td.cleanup()


    def test_v10_startup_single_slot_unifies_dual_slot_rank_and_decision(self):
        import http.server, socketserver, tempfile, threading
        from types import SimpleNamespace

        class _UnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
            daemon_threads = True

        seen_payloads = []
        class _SingleSlotMuse(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n).decode("utf-8"))
                seen_payloads.append((self.path, req))
                if self.path == "/apply-template":
                    b = json.dumps({"prompt": "<|im_start|>assistant\n"}).encode()
                else:
                    b = json.dumps({"content": "1"}).encode()
                self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        td = tempfile.TemporaryDirectory()
        sock_path = str(Path(td.name) / "muse.sock")
        srv = _UnixHTTPServer(sock_path, _SingleSlotMuse)
        t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        t.start()
        try:
            # 1. Probe returns 1 (or invalid non-int / raises) -> dual_slot=False, rank_rerank=False, decision slot_shortage=True
            for bad_probe in (
                lambda *a, **kw: 1,
                lambda *a, **kw: 0,
                lambda *a, **kw: True,
                lambda *a, **kw: 2.0,
                lambda *a, **kw: "2",
                lambda *a, **kw: None,
                lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("probe boom")),
            ):
                s = SimpleNamespace(upstream=sock_path)
                avail = gateway.configure_slot_runtime(
                    s,
                    env={"MIO_DUAL_SLOT": "1", "MIO_RANK_RERANK": "1", "MIO_RANK_RERANK_TIMEOUT": "3.0"},
                    probe_fn=bad_probe,
                    max_attempts=1,
                )
                self.assertEqual(avail, 1)
                self.assertFalse(s.dual_slot)
                self.assertFalse(s.rank_rerank)
                self.assertEqual(s.available_slots, 1)
                self.assertIs(s.slot1_lock, gateway._SLOT1_GATE)
                self.assertIs(s.rank_rerank_lock, gateway._SLOT1_GATE)

            # With dual_slot=False after degradation: muse_vote & render_text MUST NOT pin id_slot, rank rerank skips upstream
            seen_payloads.clear()
            v = gateway.muse_vote(sock_path, {"prompt": "0 or 1:", "n_predict": 1}, dual_slot=s.dual_slot, slot1_lock=s.slot1_lock)
            self.assertEqual(v, 1)
            self.assertNotIn("id_slot", seen_payloads[-1][1])

            r = gateway.render_text(sock_path, {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16}, dual_slot=s.dual_slot)
            self.assertNotIn("id_slot", r)

            before_cnt = len(seen_payloads)
            out_idx = gateway.rerank_minidora_top1(
                sock_path, "q", ["a", "b"], [0, 1], dual_slot=s.dual_slot, timeout=1.0, lock=s.slot1_lock
            )
            self.assertEqual(out_idx, [0, 1])
            self.assertEqual(len(seen_payloads), before_cnt)

            # Decision model with avail=1 degrades safely to slot_shortage=True without calling vote
            vote_mock = MagicMock(return_value=1)
            jev = decision.Jev(Path("."), Path("."), vote=vote_mock, mode="qwen4", available_slots=avail)
            self.assertTrue(jev.slot_shortage)
            meta = jev.decide_with_meta("複数ファイルを調査して修正してください")
            self.assertEqual(meta["status"], "slot_shortage")
            self.assertEqual(vote_mock.call_count, 0)

            # 2. Probe returns 2: dual_slot=True; rank_rerank follows MIO_RANK_RERANK flag
            s_off = SimpleNamespace(upstream=sock_path)
            self.assertEqual(gateway.configure_slot_runtime(s_off, env={"MIO_DUAL_SLOT": "1"}, probe_fn=lambda *a, **kw: 2), 2)
            self.assertTrue(s_off.dual_slot)
            self.assertFalse(s_off.rank_rerank)

            s_on = SimpleNamespace(upstream=sock_path)
            self.assertEqual(gateway.configure_slot_runtime(s_on, env={"MIO_DUAL_SLOT": "1", "MIO_RANK_RERANK": "1"}, probe_fn=lambda *a, **kw: 2), 2)
            self.assertTrue(s_on.dual_slot)
            self.assertTrue(s_on.rank_rerank)
        finally:
            srv.shutdown(); srv.server_close(); t.join(1.0); td.cleanup()

    def test_v10_shared_slot1_gate_vote_priority_concurrent_rank_and_slot0_unlocked(self):
        import http.server, socketserver, tempfile, threading, time

        class _UnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
            daemon_threads = True

        vote_entered = threading.Event()
        vote_release = threading.Event()
        rerank_entered = threading.Event()
        rerank_release = threading.Event()
        call_log = []
        log_mu = threading.Lock()

        class _CoordinatedMuse(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n).decode("utf-8"))
                if self.path == "/apply-template":
                    with log_mu:
                        call_log.append("slot0_template")
                    b = json.dumps({"prompt": "<|im_start|>assistant\n"}).encode()
                    self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
                    return
                prompt = req.get("prompt", "")
                if "VOTE_HOLD" in prompt:
                    with log_mu:
                        call_log.append("vote_start")
                    vote_entered.set()
                    vote_release.wait(timeout=3.0)
                    b = json.dumps({"content": "1", "id_slot": 1}).encode()
                elif "RERANK_HOLD" in prompt:
                    with log_mu:
                        call_log.append("rerank_start")
                    rerank_entered.set()
                    rerank_release.wait(timeout=3.0)
                    b = json.dumps({"content": "1", "id_slot": 1}).encode()
                else:
                    with log_mu:
                        call_log.append("fast_slot1")
                    b = json.dumps({"content": "1", "id_slot": 1}).encode()
                self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        td = tempfile.TemporaryDirectory()
        sock_path = str(Path(td.name) / "muse.sock")
        srv = _UnixHTTPServer(sock_path, _CoordinatedMuse)
        t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        t.start()
        gate = gateway._Slot1Gate()
        try:
            # Scenario A: Vote holding Slot-1 -> rank skips immediately (no upstream call), Slot-0 render_text runs unlocked!
            vote_res = []
            vt = threading.Thread(
                target=lambda: vote_res.append(
                    gateway.muse_vote(sock_path, {"prompt": "VOTE_HOLD", "n_predict": 1}, dual_slot=True, slot1_lock=gate, timeout=3.0)
                )
            )
            vt.start()
            self.assertTrue(vote_entered.wait(timeout=2.0))

            t0 = time.monotonic()
            skipped = gateway.rerank_minidora_top1(
                sock_path, "質問", ["候補A", "候補B"], [0, 1], dual_slot=True, timeout=2.0, lock=gate
            )
            self.assertEqual(skipped, [0, 1])
            self.assertLess(time.monotonic() - t0, 0.2)

            # Slot-0 normal generation (render_text) MUST NOT be blocked by Slot-1 gate
            t_s0 = time.monotonic()
            rendered = gateway.render_text(sock_path, {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 32}, dual_slot=True)
            self.assertEqual(rendered.get("id_slot"), 0)
            self.assertLess(time.monotonic() - t_s0, 0.5)

            vote_release.set()
            vt.join(timeout=3.0)
            self.assertEqual(vote_res, [1])
            self.assertFalse(gate.locked())
            self.assertEqual(call_log, ["vote_start", "slot0_template"])

            # Scenario B: Concurrent rank + waiting vote priority
            call_log.clear()
            rr1_res = []
            rt1 = threading.Thread(
                target=lambda: rr1_res.append(
                    gateway.rerank_minidora_top1(
                        sock_path, "RERANK_HOLD", ["候補0", "候補1"], [0, 1], dual_slot=True, timeout=3.0, lock=gate
                    )
                )
            )
            rt1.start()
            self.assertTrue(rerank_entered.wait(timeout=2.0))

            # Concurrent second rank skips immediately without queuing
            t_c = time.monotonic()
            rr2 = gateway.rerank_minidora_top1(
                sock_path, "別クエリ", ["候補0", "候補1"], [0, 1], dual_slot=True, timeout=2.0, lock=gate
            )
            self.assertEqual(rr2, [0, 1])
            self.assertLess(time.monotonic() - t_c, 0.2)

            # Start a waiting vote -> _waiting_votes > 0 prioritizes vote over any new rank
            vote2_res = []
            vt2 = threading.Thread(
                target=lambda: vote2_res.append(
                    gateway.muse_vote(sock_path, {"prompt": "VOTE_NEXT", "n_predict": 1}, dual_slot=True, slot1_lock=gate, timeout=3.0)
                )
            )
            vt2.start()
            deadline_w = time.monotonic() + 1.0
            while gate._waiting_votes == 0 and time.monotonic() < deadline_w:
                time.sleep(0.01)
            self.assertGreaterEqual(gate._waiting_votes, 1)

            # Release first rerank -> waiting vote acquires Slot-1 and succeeds
            rerank_release.set()
            rt1.join(timeout=3.0)
            vt2.join(timeout=3.0)
            self.assertEqual(rr1_res, [[1, 0]])
            self.assertEqual(vote2_res, [1])
            self.assertFalse(gate.locked())
            self.assertEqual(gate._waiting_votes, 0)
            self.assertEqual(call_log, ["rerank_start", "fast_slot1"])
        finally:
            vote_release.set(); rerank_release.set()
            srv.shutdown(); srv.server_close(); t.join(1.0); td.cleanup()

    def test_v10_slot1_failure_and_timeout_recovery_no_lock_leak(self):
        import http.server, socketserver, tempfile, threading, time

        class _UnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
            daemon_threads = True

        mode = {"behavior": "timeout"}

        class _FlakyMuse(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(n)
                beh = mode["behavior"]
                if beh == "timeout":
                    time.sleep(0.4)
                    try:
                        b = json.dumps({"content": "1", "id_slot": 1}).encode()
                        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
                    except OSError:
                        pass
                elif beh == "http_500":
                    self.send_response(500); self.send_header("Content-Length", "3"); self.end_headers(); self.wfile.write(b"err")
                else:
                    b = json.dumps({"content": "1", "id_slot": 1}).encode()
                    self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        td = tempfile.TemporaryDirectory()
        sock_path = str(Path(td.name) / "muse.sock")
        srv = _UnixHTTPServer(sock_path, _FlakyMuse)
        t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        t.start()
        gate = gateway._Slot1Gate()
        try:
            # 1. Rerank timeout -> degrades promptly, lock released
            mode["behavior"] = "timeout"
            t0 = time.monotonic()
            self.assertEqual(
                gateway.rerank_minidora_top1(sock_path, "q", ["a", "b"], [0, 1], dual_slot=True, timeout=0.12, lock=gate),
                [0, 1],
            )
            self.assertLess(time.monotonic() - t0, 0.35)
            self.assertFalse(gate.locked())

            # 2. Rerank HTTP 500 & nonexistent socket -> lock released
            mode["behavior"] = "http_500"
            self.assertEqual(
                gateway.rerank_minidora_top1(sock_path, "q", ["a", "b"], [0, 1], dual_slot=True, timeout=1.0, lock=gate),
                [0, 1],
            )
            self.assertFalse(gate.locked())
            self.assertEqual(
                gateway.rerank_minidora_top1("/tmp/nonexistent-v10.sock", "q", ["a", "b"], [0, 1], dual_slot=True, timeout=0.5, lock=gate),
                [0, 1],
            )
            self.assertFalse(gate.locked())

            # 3. Vote timeout & HTTP 500 -> raises ValueError promptly, lock released
            mode["behavior"] = "timeout"
            t1 = time.monotonic()
            with self.assertRaises(ValueError):
                gateway.muse_vote(sock_path, {"prompt": "x", "n_predict": 1}, dual_slot=True, slot1_lock=gate, timeout=0.12)
            self.assertLess(time.monotonic() - t1, 0.35)
            self.assertFalse(gate.locked())

            mode["behavior"] = "http_500"
            with self.assertRaises(ValueError):
                gateway.muse_vote(sock_path, {"prompt": "x", "n_predict": 1}, dual_slot=True, slot1_lock=gate, timeout=1.0)
            self.assertFalse(gate.locked())

            # 4. Vote waiting on a held lock does not wait forever (bounded by timeout)
            gate.clear_rerank_suppression()
            self.assertTrue(gate.try_acquire_rerank())
            try:
                t2 = time.monotonic()
                with self.assertRaises(ValueError):
                    gateway.muse_vote(sock_path, {"prompt": "x", "n_predict": 1}, dual_slot=True, slot1_lock=gate, timeout=0.12)
                self.assertLess(time.monotonic() - t2, 0.35)
            finally:
                gate.release()
            self.assertFalse(gate.locked())
            self.assertEqual(gate._waiting_votes, 0)

            # 5. Recovery after failures: both rerank and vote succeed cleanly
            mode["behavior"] = "ok"
            self.assertEqual(
                gateway.rerank_minidora_top1(sock_path, "q", ["a", "b"], [0, 1], dual_slot=True, timeout=1.0, lock=gate),
                [1, 0],
            )
            self.assertEqual(
                gateway.muse_vote(sock_path, {"prompt": "x", "n_predict": 1}, dual_slot=True, slot1_lock=gate, timeout=1.0),
                1,
            )
            self.assertFalse(gate.locked())
        finally:
            srv.shutdown(); srv.server_close(); t.join(1.0); td.cleanup()

    def test_v10_nonfinite_timeout_and_nonint_slot_responses_degrade_safely(self):
        import http.server, socketserver, tempfile, threading

        class _UnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
            daemon_threads = True

        # 1. Non-finite / bool / negative timeouts in probe, rerank, timeout parser, and vote
        for bad_to in (float("nan"), float("inf"), float("-inf"), True, False, -1.0, 0.0, "inf", "nan", "abc"):
            self.assertEqual(gateway.probe_available_slots("/tmp/no.sock", dual_slot=True, timeout=bad_to), 1)
            self.assertEqual(
                gateway.rerank_minidora_top1("/tmp/no.sock", "q", ["a", "b"], [0, 1], dual_slot=True, timeout=bad_to),
                [0, 1],
            )
            self.assertEqual(gateway._parse_rerank_timeout(bad_to), 5.0)
            with self.assertRaises(ValueError):
                gateway.muse_vote("/tmp/no.sock", {"prompt": "x"}, dual_slot=True, timeout=bad_to)
        self.assertEqual(gateway._parse_rerank_timeout("2.5"), 2.5)
        self.assertEqual(gateway._parse_rerank_timeout("99"), 10.0)
        self.assertEqual(gateway._parse_rerank_timeout("0.01"), 0.1)

        # 2. Malformed / non-integer /slots 200 responses degrade to 1 without /completion fallback
        for label, body in (
            ("empty_list", b"[]"),
            ("bool_id", b'[{"id":0},{"id":true}]'),
            ("float_id", b'[{"id":0},{"id":1.5}]'),
            ("str_id", b'[{"id":0},{"id":"1"}]'),
            ("neg_id", b'[{"id":0},{"id":-1}]'),
            ("dup_id", b'[{"id":0},{"id":0}]'),
            ("non_dict_elems", b"[0, 1]"),
        ):
            post_called = []
            class _BadSlotsHandler(http.server.BaseHTTPRequestHandler):
                def log_message(self, *a): pass
                def do_GET(self):
                    self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
                def do_POST(self):
                    post_called.append(True)
                    b = b'{"content":"1","id_slot":1}'
                    self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
            td = tempfile.TemporaryDirectory()
            sp = str(Path(td.name) / "muse.sock")
            srv = _UnixHTTPServer(sp, _BadSlotsHandler)
            t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
            t.start()
            try:
                self.assertEqual(gateway.probe_available_slots(sp, dual_slot=True, timeout=1.0), 1, label)
                self.assertEqual(post_called, [], f"unexpected fallback for {label}")
            finally:
                srv.shutdown(); srv.server_close(); t.join(1.0); td.cleanup()

        # 3. decision.Jev non-integer available_slots & verify_slots degrade safely without raising
        for bad_slots in (True, False, 1.5, float("nan"), float("inf"), "2", 0, -2):
            jev = decision.Jev(Path("."), Path("."), vote=MagicMock(return_value=1), mode="qwen4", available_slots=bad_slots)
            self.assertEqual(jev.available_slots, 1, repr(bad_slots))
            self.assertTrue(jev.slot_shortage, repr(bad_slots))
            self.assertFalse(jev.verify_slots(bad_slots), repr(bad_slots))
        self.assertFalse(jev.verify_slots(None))
        self.assertFalse(jev.verify_slots(1))
        self.assertTrue(jev.verify_slots(2))

    def test_v11_strict_slots_0_and_1_validation_and_dual_muse_vote_and_close_release(self):
        import http.server, socketserver, tempfile, threading
        from unittest.mock import patch

        class _UnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
            daemon_threads = True

        # 1. /slots 200 requires every item to be dict with unique non-negative int "id" AND both 0 and 1 present
        for label, body, expected in (
            ("slots_0_1", b'[{"id":0},{"id":1}]', 2),
            ("slots_0_1_2", b'[{"id":0},{"id":1},{"id":2}]', 3),
            ("slots_0_2_missing_1", b'[{"id":0},{"id":2}]', 1),
            ("slots_1_2_missing_0", b'[{"id":1},{"id":2}]', 1),
            ("empty_dicts", b'[{},{}]', 1),
            ("partial_missing_id", b'[{"id":0},{}]', 1),
            ("dup_ids_with_0_1", b'[{"id":0},{"id":1},{"id":1}]', 1),
        ):
            post_called = []
            class _SlotsCheckHandler(http.server.BaseHTTPRequestHandler):
                def log_message(self, *a): pass
                def do_GET(self):
                    self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
                def do_POST(self):
                    post_called.append(True)
                    b = b'{"content":"1","id_slot":1}'
                    self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
            td = tempfile.TemporaryDirectory()
            sp = str(Path(td.name) / "muse.sock")
            srv = _UnixHTTPServer(sp, _SlotsCheckHandler)
            t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
            t.start()
            try:
                self.assertEqual(gateway.probe_available_slots(sp, dual_slot=True, timeout=1.0), expected, label)
                self.assertEqual(post_called, [], f"unexpected fallback for {label}")
            finally:
                srv.shutdown(); srv.server_close(); t.join(1.0); td.cleanup()

        # 2. dual_slot=True muse_vote rejects id_slot=0/missing/bool/str, non-dict, missing content with ValueError;
        #    single-slot (dual_slot=False) preserves compatibility without requiring id_slot=1
        gate = gateway._Slot1Gate()
        for label, resp_body, dual, ok_val in (
            ("dual_valid_slot1", b'{"content":"1","id_slot":1}', True, 1),
            ("dual_wrong_slot0", b'{"content":"1","id_slot":0}', True, None),
            ("dual_missing_id_slot", b'{"content":"1"}', True, None),
            ("dual_bool_id_slot", b'{"content":"1","id_slot":true}', True, None),
            ("dual_str_id_slot", b'{"content":"1","id_slot":"1"}', True, None),
            ("dual_non_dict", b'["1"]', True, None),
            ("dual_missing_content", b'{"id_slot":1}', True, None),
            ("single_no_id_slot_ok", b'{"content":"0"}', False, 0),
            ("single_slot0_ok", b'{"content":"1","id_slot":0}', False, 1),
            ("single_non_dict_err", b'["1"]', False, None),
            ("single_missing_content_err", b'{}', False, None),
        ):
            class _VoteRespHandler(http.server.BaseHTTPRequestHandler):
                def log_message(self, *a): pass
                def do_POST(self):
                    n = int(self.headers.get("Content-Length", "0"))
                    _ = self.rfile.read(n)
                    self.send_response(200); self.send_header("Content-Length", str(len(resp_body))); self.end_headers(); self.wfile.write(resp_body)
            td = tempfile.TemporaryDirectory()
            sp = str(Path(td.name) / "muse.sock")
            srv = _UnixHTTPServer(sp, _VoteRespHandler)
            t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
            t.start()
            try:
                if ok_val is not None:
                    self.assertEqual(
                        gateway.muse_vote(sp, {"prompt": "0 or 1:", "n_predict": 1}, dual_slot=dual, slot1_lock=gate, timeout=1.0),
                        ok_val,
                        label,
                    )
                else:
                    with self.assertRaises(ValueError, msg=label):
                        gateway.muse_vote(sp, {"prompt": "0 or 1:", "n_predict": 1}, dual_slot=dual, slot1_lock=gate, timeout=1.0)
                self.assertFalse(gate.locked(), f"gate leaked on {label}")
            finally:
                srv.shutdown(); srv.server_close(); t.join(1.0); td.cleanup()

        # 3. Gate is ALWAYS released even when conn.close() raises in muse_vote and rerank_minidora_top1
        class _BoomCloseConn(gateway._DeadlineLocal):
            def close(self):
                super().close()
                raise OSError("simulated close error")

        class _OkSlot1Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(n)
                b = b'{"content":"1","id_slot":1}'
                self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        td = tempfile.TemporaryDirectory()
        sp = str(Path(td.name) / "muse.sock")
        srv = _UnixHTTPServer(sp, _OkSlot1Handler)
        t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        t.start()
        try:
            with patch.object(gateway, "_DeadlineLocal", _BoomCloseConn):
                with self.assertRaises(OSError):
                    gateway.muse_vote(sp, {"prompt": "x"}, dual_slot=True, slot1_lock=gate, timeout=1.0)
                self.assertFalse(gate.locked(), "muse_vote leaked gate on close() exception")

                out = gateway.rerank_minidora_top1(sp, "q", ["a", "b"], [0, 1], dual_slot=True, timeout=1.0, lock=gate)
                self.assertEqual(out, [0, 1])
                self.assertFalse(gate.locked(), "rerank_minidora_top1 leaked gate on close() exception")

            # Confirm recovery immediately after close() failures
            self.assertEqual(
                gateway.muse_vote(sp, {"prompt": "x"}, dual_slot=True, slot1_lock=gate, timeout=1.0),
                1,
            )
            self.assertEqual(
                gateway.rerank_minidora_top1(sp, "q", ["a", "b"], [0, 1], dual_slot=True, timeout=1.0, lock=gate),
                [1, 0],
            )
            self.assertFalse(gate.locked())
        finally:
            srv.shutdown(); srv.server_close(); t.join(1.0); td.cleanup()

    def test_v11_rerank_ascii_digit_only_and_decision_safe_defaults(self):
        import http.server, os, socketserver, tempfile, threading
        from unittest.mock import patch

        class _UnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
            daemon_threads = True

        # 1. Fullwidth / Unicode digits in rerank output MUST be rejected (ASCII 0-9 only)
        #    Use a fresh isolated gate and explicitly assert every mock actually sent its response.
        uni_gate = gateway._Slot1Gate()
        total_uni_hits = 0
        for bad_digit in ("\uff11", "\u00b2", "\u0661"):
            hits = []
            class _UniDigitHandler(http.server.BaseHTTPRequestHandler):
                def log_message(self, *a): pass
                def do_POST(self):
                    n = int(self.headers.get("Content-Length", "0"))
                    _ = self.rfile.read(n)
                    hits.append(bad_digit)
                    b = json.dumps({"content": bad_digit, "id_slot": 1}, ensure_ascii=False).encode("utf-8")
                    self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
            td = tempfile.TemporaryDirectory()
            sp = str(Path(td.name) / "muse.sock")
            srv = _UnixHTTPServer(sp, _UniDigitHandler)
            t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
            t.start()
            try:
                out = gateway.rerank_minidora_top1(sp, "q", ["a", "b"], [0, 1], dual_slot=True, timeout=1.0, lock=uni_gate)
                self.assertEqual(out, [0, 1], repr(bad_digit))
                self.assertEqual(len(hits), 1, f"mock was not contacted for {bad_digit!r}")
                self.assertFalse(uni_gate.locked())
                total_uni_hits += len(hits)
            finally:
                srv.shutdown(); srv.server_close(); t.join(1.0); td.cleanup()
        self.assertEqual(total_uni_hits, 3)

        # 2. decision MIO_SLOTS parse failure / fullwidth / 0 -> degrades to 1 (slot_shortage=True)
        for bad_env_slots in ("abc", "\uff12", "0", "-1", "1.5"):
            with patch.dict(os.environ, {"MIO_SLOTS": bad_env_slots}):
                jev = decision.Jev(Path("."), Path("."), vote=MagicMock(return_value=1), mode="qwen4")
                self.assertEqual(jev.available_slots, 1, repr(bad_env_slots))
                self.assertTrue(jev.slot_shortage, repr(bad_env_slots))

        # 3. decision Jev & assess_scores zero / negative / non-finite / bad temperatures degrade safely to defaults
        for bad_t in ("0", "-1.5", "nan", "inf", "-inf", "bad"):
            with patch.dict(os.environ, {"MIO_JEV_SCALE_TEMP": bad_t, "MIO_JEV_TOOL_TEMP": bad_t, "MIO_DECISION_CONF": bad_t}):
                jev = decision.Jev(Path("."), Path("."), vote=MagicMock(return_value=1), mode="qwen4", available_slots=2)
                self.assertEqual(jev.scale_temp, decision.SCALE_TEMP)
                self.assertEqual(jev.tool_temp, decision.TOOL_TEMP)
                self.assertEqual(jev.conf_threshold, 0.0 if bad_t == "0" else 0.75)
        for bad_num in (0, -2.0, float("nan"), float("inf"), float("-inf"), True, "bad"):
            is_multi, conf, detail = decision.assess_scores([-4.0, -3.0, 3.0, 4.0, -4.0, 4.0], scale_temp=bad_num, tool_temp=bad_num)
            self.assertTrue(is_multi)
            self.assertGreater(conf, 0.90)

    def test_v12_rerank_timeout_suppresses_only_rerank_and_recovers_by_time_or_vote(self):
        import http.server, socketserver, tempfile, threading, time

        class _UnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
            daemon_threads = True

        state = {"behavior": "timeout", "calls": []}
        mu = threading.Lock()

        class _DelayedMuse(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n).decode("utf-8"))
                with mu:
                    state["calls"].append(self.path)
                    beh = state["behavior"]
                if self.path == "/apply-template":
                    b = json.dumps({"prompt": "<|im_start|>assistant\n"}).encode()
                    self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
                    return
                if beh == "timeout":
                    time.sleep(0.30)
                    try:
                        b = json.dumps({"content": "1", "id_slot": 1}).encode()
                        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
                    except OSError:
                        pass
                elif beh == "vote_500":
                    self.send_response(500); self.send_header("Content-Length", "3"); self.end_headers(); self.wfile.write(b"err")
                elif beh == "vote_bad_slot":
                    b = json.dumps({"content": "1", "id_slot": 0}).encode()
                    self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
                else:
                    b = json.dumps({"content": "1", "id_slot": 1}).encode()
                    self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        td = tempfile.TemporaryDirectory()
        sp = str(Path(td.name) / "muse.sock")
        srv = _UnixHTTPServer(sp, _DelayedMuse)
        t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        t.start()
        gate = gateway._Slot1Gate()
        try:
            # 1. Rerank timeout -> falls back to base_indices & activates temporary suppression
            state["behavior"] = "timeout"
            out1 = gateway.rerank_minidora_top1(
                sp, "q", ["a", "b"], [0, 1], dual_slot=True, timeout=0.10, lock=gate, timeout_cooldown=0.60
            )
            self.assertEqual(out1, [0, 1])
            self.assertFalse(gate.locked())

            # Immediately switch upstream to healthy; next rerank MUST still be suppressed (0 upstream calls)
            state["behavior"] = "ok"
            with mu:
                calls_before = len(state["calls"])
            out2 = gateway.rerank_minidora_top1(
                sp, "q", ["a", "b"], [0, 1], dual_slot=True, timeout=1.0, lock=gate, timeout_cooldown=0.60
            )
            self.assertEqual(out2, [0, 1])
            with mu:
                self.assertEqual(len(state["calls"]), calls_before)

            # Slot-0 normal generation is NOT suppressed
            rendered = gateway.render_text(sp, {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16}, dual_slot=True)
            self.assertEqual(rendered.get("id_slot"), 0)

            # Failed Slot-1 votes (HTTP 500 or wrong id_slot=0) MUST NOT clear rerank suppression
            for fail_beh in ("vote_500", "vote_bad_slot"):
                state["behavior"] = fail_beh
                with self.assertRaises(ValueError):
                    gateway.muse_vote(sp, {"prompt": "0 or 1:", "n_predict": 1}, dual_slot=True, slot1_lock=gate, timeout=1.0)
                self.assertFalse(gate.locked())
                state["behavior"] = "ok"
                with mu:
                    c_after_fail = len(state["calls"])
                out_still_suppressed = gateway.rerank_minidora_top1(
                    sp, "q", ["a", "b"], [0, 1], dual_slot=True, timeout=1.0, lock=gate, timeout_cooldown=0.60
                )
                self.assertEqual(out_still_suppressed, [0, 1])
                with mu:
                    self.assertEqual(len(state["calls"]), c_after_fail, f"suppression cleared after {fail_beh}")

            # Successful Slot-1 vote IS allowed during suppression and immediately clears suppression
            state["behavior"] = "ok"
            vote_val = gateway.muse_vote(sp, {"prompt": "0 or 1:", "n_predict": 1}, dual_slot=True, slot1_lock=gate, timeout=1.0)
            self.assertEqual(vote_val, 1)

            # Successful Slot-1 vote immediately clears suppression -> rerank resumes without waiting for cooldown
            out3 = gateway.rerank_minidora_top1(
                sp, "q", ["a", "b"], [0, 1], dual_slot=True, timeout=1.0, lock=gate, timeout_cooldown=0.60
            )
            self.assertEqual(out3, [1, 0])

            # 2. Time-based expiry recovery (no vote needed, never permanently disabled)
            state["behavior"] = "timeout"
            self.assertEqual(
                gateway.rerank_minidora_top1(
                    sp, "q", ["a", "b"], [0, 1], dual_slot=True, timeout=0.08, lock=gate, timeout_cooldown=0.22
                ),
                [0, 1],
            )
            state["behavior"] = "ok"
            with mu:
                c_mid = len(state["calls"])
            self.assertEqual(
                gateway.rerank_minidora_top1(
                    sp, "q", ["a", "b"], [0, 1], dual_slot=True, timeout=1.0, lock=gate, timeout_cooldown=0.22
                ),
                [0, 1],
            )
            with mu:
                self.assertEqual(len(state["calls"]), c_mid)
            time.sleep(0.26)
            self.assertEqual(
                gateway.rerank_minidora_top1(
                    sp, "q", ["a", "b"], [0, 1], dual_slot=True, timeout=1.0, lock=gate, timeout_cooldown=0.22
                ),
                [1, 0],
            )
        finally:
            srv.shutdown(); srv.server_close(); t.join(1.0); td.cleanup()

    def test_v12_startup_probe_retry_backoff_and_budget_with_delayed_socket(self):
        import http.server, socketserver, tempfile, threading, time
        from types import SimpleNamespace

        class _UnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
            daemon_threads = True

        # 1. Single-slot mode (MIO_DUAL_SLOT != 1): zero probe attempts, immediate 1
        called = []
        s0 = SimpleNamespace(upstream="/tmp/nonexistent-v12.sock")
        avail0 = gateway.configure_slot_runtime(
            s0,
            env={"MIO_DUAL_SLOT": "0", "MIO_RANK_RERANK": "1"},
            probe_fn=lambda *a, **kw: (called.append(1) or 2),
        )
        self.assertEqual(avail0, 1)
        self.assertEqual(called, [])
        self.assertFalse(s0.dual_slot)
        self.assertFalse(s0.rank_rerank)

        # 2. Transient 503 on fake upstream during startup -> retries with short backoff and detects 2 slots
        hits = {"n": 0}
        class _TransientReadyHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_GET(self):
                hits["n"] += 1
                if hits["n"] < 3:
                    self.send_response(503); self.send_header("Content-Length", "4"); self.end_headers(); self.wfile.write(b"boot")
                else:
                    b = b'[{"id":0},{"id":1}]'
                    self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        td = tempfile.TemporaryDirectory()
        sp = str(Path(td.name) / "muse.sock")
        srv = _UnixHTTPServer(sp, _TransientReadyHandler)
        t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        t.start()
        try:
            s1 = SimpleNamespace(upstream=sp)
            avail1 = gateway.configure_slot_runtime(
                s1,
                env={"MIO_DUAL_SLOT": "1", "MIO_RANK_RERANK": "1"},
                max_attempts=4,
                total_budget=2.0,
                backoff_base=0.05,
            )
            self.assertEqual(avail1, 2)
            self.assertTrue(s1.dual_slot)
            self.assertTrue(s1.rank_rerank)
            self.assertEqual(hits["n"], 3)
        finally:
            srv.shutdown(); srv.server_close(); t.join(1.0); td.cleanup()

        # 3. Persistent slow/failing upstream obeys total_budget and safely degrades to 1 slot
        class _AlwaysSlowHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_GET(self):
                time.sleep(0.5)
                try:
                    self.send_response(503); self.send_header("Content-Length", "4"); self.end_headers(); self.wfile.write(b"slow")
                except OSError:
                    pass

        td2 = tempfile.TemporaryDirectory()
        sp2 = str(Path(td2.name) / "muse.sock")
        srv2 = _UnixHTTPServer(sp2, _AlwaysSlowHandler)
        t2 = threading.Thread(target=srv2.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        t2.start()
        try:
            s2 = SimpleNamespace(upstream=sp2)
            t_start = time.monotonic()
            avail2 = gateway.configure_slot_runtime(
                s2,
                env={"MIO_DUAL_SLOT": "1", "MIO_RANK_RERANK": "1"},
                max_attempts=5,
                total_budget=0.35,
                backoff_base=0.05,
            )
            elapsed = time.monotonic() - t_start
            self.assertEqual(avail2, 1)
            self.assertFalse(s2.dual_slot)
            self.assertFalse(s2.rank_rerank)
            self.assertLess(elapsed, 0.65)
        finally:
            srv2.shutdown(); srv2.server_close(); t2.join(1.0); td2.cleanup()

if __name__ == "__main__":
    unittest.main()
