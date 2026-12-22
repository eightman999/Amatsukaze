"""Unit tests for calibrated JevLite + Qwen4 Slot-1 decision routing."""
import http.server
import json
import socketserver
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import decision
import gateway


class _VoteServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    seen = None
    reply_content = "1"


class _VoteHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode())
        self.server.seen.append((self.path, body))
        data = json.dumps({"content": self.server.reply_content, "id_slot": body.get("id_slot", 0)}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class TestCalibratedDecision(unittest.TestCase):
    def test_assess_scores_confidence_high_vs_low(self):
        is_multi, conf, detail = decision.assess_scores([-4.0, -3.0, 3.0, 4.0, -4.0, 4.0])
        self.assertTrue(is_multi)
        self.assertGreater(conf, 0.90)
        self.assertGreater(detail["p_multi"], 0.95)

        _is_multi2, conf2, _ = decision.assess_scores([0.0, 0.1, 0.2, 0.1, 0.0, 0.1])
        self.assertLess(conf2, 0.25)

    def test_qwen4_vote_uses_real_completion_payload_and_slot1(self):
        with tempfile.TemporaryDirectory() as d:
            sock = str(Path(d) / "vote.sock")
            srv = _VoteServer(sock, _VoteHandler)
            srv.seen = []
            srv.reply_content = "1"
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                vote_fn = lambda params: gateway.muse_vote(sock, params, dual_slot=True)
                router = decision.Jev(root=None, lock=None, vote=vote_fn, mode="qwen4")
                self.assertIsNone(router.model)
                self.assertTrue(router("複数ファイルを調査してリファクタしてテストを実行してください"))
                # Verify real HTTP request path and payload
                self.assertEqual(len(srv.seen), 1)
                path, payload = srv.seen[0]
                self.assertEqual(path, "/completion")
                self.assertIn("prompt", payload)
                self.assertNotIn("messages", payload)
                self.assertNotIn("max_tokens", payload)
                self.assertEqual(payload["n_predict"], 1)
                self.assertEqual(payload["grammar"], "root ::= [01]")
                self.assertEqual(payload["id_slot"], 1)
                self.assertFalse(payload["cache_prompt"])
                # Second call hits LRU cache
                self.assertTrue(router("複数ファイルを調査してリファクタしてテストを実行してください"))
                self.assertEqual(len(srv.seen), 1)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_timeout_not_cached_and_retry_succeeds_qwen4(self):
        calls = {"n": 0}

        def flaky_vote(_params):
            calls["n"] += 1
            if calls["n"] == 1:
                raise TimeoutError("upstream timeout")
            return 1

        router = decision.Jev(root=None, lock=None, vote=flaky_vote, mode="qwen4")
        q = "gateway.pyとcontext.pyを修正してpytestを実行して"
        # First call times out -> returns False but MUST NOT cache
        self.assertFalse(router(q))
        self.assertEqual(calls["n"], 1)
        # Same question retried -> calls vote again and succeeds with True
        self.assertTrue(router(q))
        self.assertEqual(calls["n"], 2)
        # Third call hits LRU cache -> still 2 calls
        self.assertTrue(router(q))
        self.assertEqual(calls["n"], 2)

    def test_timeout_not_cached_and_retry_succeeds_hybrid(self):
        calls = {"n": 0}

        def flaky_vote(_params):
            calls["n"] += 1
            if calls["n"] == 1:
                raise TimeoutError("slot1 timeout")
            return 1

        router = decision.Jev(root=None, lock=None, vote=flaky_vote, mode="qwen4")
        router.mode = "hybrid"
        router.conf_threshold = 0.75
        # Low-confidence JevLite logits leaning False
        router._score_jev = MagicMock(return_value=[0.15, 0.1, 0.05, 0.0, 0.1, 0.0])

        q = "ambiguous multi-step refactor"
        # First call: escalation times out -> returns JevLite fallback (False) without caching
        self.assertFalse(router(q))
        self.assertEqual(calls["n"], 1)
        # Second call: same question retries escalation -> returns True and caches
        self.assertTrue(router(q))
        self.assertEqual(calls["n"], 2)
        # Third call: served from LRU cache
        self.assertTrue(router(q))
        self.assertEqual(calls["n"], 2)

    def test_invalid_vote_output_not_cached(self):
        vote = MagicMock(side_effect=["2", "10", "", "0"])
        router = decision.Jev(root=None, lock=None, vote=vote, mode="qwen4")
        q = "こんにちは"
        self.assertFalse(router(q))  # "2" invalid -> not cached
        self.assertFalse(router(q))  # "10" invalid -> not cached
        self.assertFalse(router(q))  # "" invalid -> not cached
        self.assertFalse(router(q))  # "0" valid -> cached
        self.assertFalse(router(q))  # cache hit
        self.assertEqual(vote.call_count, 4)

    def test_hybrid_escalates_only_on_low_confidence(self):
        vote = MagicMock(return_value="1")
        router = decision.Jev(root=None, lock=None, vote=vote, mode="qwen4")
        router.mode = "hybrid"
        router.conf_threshold = 0.75

        router._score_jev = MagicMock(return_value=[-5.0, -4.0, 4.0, 5.0, -5.0, 5.0])
        self.assertTrue(router("clear task"))
        self.assertEqual(vote.call_count, 0)

        router._score_jev = MagicMock(return_value=[0.1, 0.2, 0.1, 0.0, 0.0, 0.1])
        self.assertTrue(router("ambiguous task"))
        self.assertEqual(vote.call_count, 1)


    def test_decide_with_meta_separates_vote_failed_and_verifies_slots(self):
        router = decision.Jev(root=None, lock=None, vote=MagicMock(side_effect=TimeoutError("t")), mode="qwen4")
        self.assertEqual(router.required_slots, 2)
        self.assertFalse(router.verify_slots(1))
        self.assertTrue(router.verify_slots(2))

        meta = router.decide_with_meta("単発の質問です")
        self.assertFalse(meta["result"])
        self.assertEqual(meta["status"], "vote_failed")
        self.assertEqual(meta["effective_mode"], "qwen4")
        self.assertTrue(meta["used_slot1"])



    def test_v5_live_path_slot_shortage_detected_for_qwen4_and_hybrid(self):
        vote = MagicMock(return_value=1)
        jev_q = decision.Jev(Path("."), Path("."), vote=vote, mode="qwen4", available_slots=1)
        self.assertTrue(jev_q.slot_shortage)
        self.assertFalse(jev_q.verify_slots(1))
        meta_q = jev_q.decide_with_meta("複数ファイルを調査して修正しテストしてください")
        self.assertEqual(meta_q["status"], "slot_shortage")
        self.assertTrue(meta_q.get("slot_shortage"))
        self.assertEqual(vote.call_count, 0)
        self.assertEqual(len(jev_q._cache), 0)

        # Hybrid with slot_shortage must skip Slot-1 escalation and surface slot_shortage_fallback
        jev_h = object.__new__(decision.Jev)
        jev_h.vote = vote
        jev_h.mode = "hybrid"
        jev_h.required_slots = 2
        jev_h.available_slots = 1
        jev_h.slot_shortage = True
        jev_h.conf_threshold = 0.99
        jev_h.scale_temp = 1.0
        jev_h.tool_temp = 1.0
        jev_h._cache = decision.OrderedDict()
        jev_h._cache_lock = decision.threading.Lock()
        jev_h.busy = decision.threading.Lock()
        jev_h.last_meta = None
        jev_h._score_jev = MagicMock(return_value={"scale": [0.1, 0.2], "tool": [0.1, 0.2]})
        meta_h = jev_h.decide_with_meta("複数ファイルを調査して修正しテストしてください")
        self.assertEqual(meta_h["status"], "slot_shortage_fallback")
        self.assertTrue(meta_h.get("slot_shortage"))
        self.assertEqual(vote.call_count, 0)
        self.assertEqual(len(jev_h._cache), 0)



    def test_v6_hybrid_busy_and_exception_skip_vote_on_slot_shortage(self):
        vote = MagicMock(return_value=1)
        jev_h = object.__new__(decision.Jev)
        jev_h.vote = vote
        jev_h.mode = "hybrid"
        jev_h.required_slots = 2
        jev_h.available_slots = 1
        jev_h.slot_shortage = True
        jev_h.conf_threshold = 0.75
        jev_h.scale_temp = 1.0
        jev_h.tool_temp = 1.0
        jev_h._cache = decision.OrderedDict()
        jev_h._cache_lock = decision.threading.Lock()
        jev_h.busy = decision.threading.Lock()
        jev_h.last_meta = None

        # (a) Busy branch with slot_shortage must NOT call vote
        jev_h.busy.acquire()
        try:
            meta_busy = jev_h.decide_with_meta("busy時の質問")
        finally:
            jev_h.busy.release()
        self.assertEqual(meta_busy["status"], "slot_shortage")
        self.assertEqual(meta_busy["effective_mode"], "hybrid_busy_slot_shortage")
        self.assertTrue(meta_busy.get("slot_shortage"))
        self.assertEqual(vote.call_count, 0)
        self.assertEqual(len(jev_h._cache), 0)

        # (b) Exception branch with slot_shortage must NOT call vote
        jev_h._score_jev = MagicMock(side_effect=RuntimeError("jev boom"))
        meta_exc = jev_h.decide_with_meta("例外時の質問")
        self.assertEqual(meta_exc["status"], "slot_shortage")
        self.assertEqual(meta_exc["effective_mode"], "hybrid_err_slot_shortage")
        self.assertTrue(meta_exc.get("slot_shortage"))
        self.assertEqual(vote.call_count, 0)
        self.assertEqual(len(jev_h._cache), 0)

    def test_v7_score_jev_typeerror_and_oserror_degrade_without_caching(self):
        def _make_jev(mode, vote=None, available_slots=None):
            j = object.__new__(decision.Jev)
            j.vote = vote
            j.mode = mode
            j.required_slots = 2 if (mode in ("qwen4", "hybrid") and vote is not None) else 1
            j.available_slots = available_slots
            j.slot_shortage = bool(available_slots is not None and available_slots < j.required_slots)
            j.conf_threshold = 0.75
            j.scale_temp = 1.0
            j.tool_temp = 1.0
            j._cache = decision.OrderedDict()
            j._cache_lock = decision.threading.Lock()
            j.busy = decision.threading.Lock()
            j.last_meta = None
            return j
        # 1. jev mode: TypeError / OSError degrades to fallback and does NOT cache failure
        for exc_cls in (TypeError, OSError):
            jev = _make_jev("jev", vote=None)
            calls = [0]
            def _flaky_score(_q, _exc=exc_cls):
                calls[0] += 1
                if calls[0] == 1:
                    raise _exc("transient failure")
                return [-4.0, -4.0, 4.0, 4.0, -4.0, 4.0]
            jev._score_jev = _flaky_score
            m1 = jev.decide_with_meta("複数ファイルを調査して修正し、テストを実行してください。")
            self.assertEqual(m1["result"], False)
            self.assertEqual(m1["status"], "fallback")
            # Second call MUST NOT hit cache; recovers cleanly
            m2 = jev.decide_with_meta("複数ファイルを調査して修正し、テストを実行してください。")
            self.assertEqual(m2["result"], True)
            self.assertEqual(m2["status"], "ok")
            self.assertEqual(calls[0], 2)

        # 2. hybrid mode with slot_shortage: TypeError degrades to slot_shortage, never calls vote, never caches
        vote_called = []
        jev_short = _make_jev("hybrid", vote=lambda _p: (vote_called.append(1), 1)[1], available_slots=1)
        jev_short._score_jev = lambda _q: (_ for _ in ()).throw(TypeError("bad tensor"))
        ms = jev_short.decide_with_meta("テスト依頼")
        self.assertEqual(ms["status"], "slot_shortage")
        self.assertEqual(ms["result"], False)
        self.assertEqual(vote_called, [])
        self.assertIsNone(jev_short._cache_get("テスト依頼"))

        # 3. hybrid mode with 2 slots: OSError escalates to vote; if vote fails, does NOT cache
        jev_hyb = _make_jev("hybrid", vote=lambda _p: (_ for _ in ()).throw(OSError("sock down")), available_slots=2)
        jev_hyb._score_jev = lambda _q: (_ for _ in ()).throw(OSError("io err"))
        mh = jev_hyb.decide_with_meta("別テスト依頼")
        self.assertEqual(mh["status"], "vote_failed")
        self.assertEqual(mh["result"], False)
        self.assertIsNone(jev_hyb._cache_get("別テスト依頼"))


if __name__ == "__main__":
    unittest.main()
