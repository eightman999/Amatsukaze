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
from context import select
from minidora_mcp import handle
from tunnel import render

USER = {"role": "user", "content": "sample"}
TOOL = {"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}
CALL = {"type": "function", "id": "t1", "function": {"name": "read", "arguments": '{"path":"sample.txt"}'}}
ASSISTANT = {"role": "assistant", "content": None, "tool_calls": [CALL]}
RESULT = {"role": "tool", "tool_call_id": "t1", "content": "mio: tool output"}
REQUEST = {"model": "mio", "messages": [USER], "tools": [TOOL]}


def draft(calls):
    return {"choices": [{"finish_reason": "stop", "message": {
        "role": "assistant", "reasoning_content": "private", "content": "", "tool_calls": calls}}],
        "usage": {"completion_tokens": 20}}


class Protocol(unittest.TestCase):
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
