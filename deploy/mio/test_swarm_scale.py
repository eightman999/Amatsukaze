"""Unit tests for scaled MiniDora Swarm, bit-exact WIDX Engram hashing, MCP safety, and defaults."""
import os
from pathlib import Path
import struct
import subprocess, sys, time
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import gguf_widx
import swarm_scale


def _build_synthetic_widx(
    path: Path,
    *,
    token_map: list[int],
    pad_comp: int = 0,
    mults_l1: list[int] | None = None,
    primes_l1: list[int] | None = None,
    offsets_l1: list[int] | None = None,
    layer_ids: tuple[int, int] = (1, 14),
    magic: bytes = b"WIDX",
    version: int = 1,
    truncate_bytes: int = 0,
) -> Path:
    """Create a valid (or intentionally corrupted) `.widx v1` file with SEC_ENGRAM_HASH_META."""
    if mults_l1 is None:
        mults_l1 = [-1, 0, 0, 0]
    if primes_l1 is None:
        primes_l1 = [11] + [101 + 2 * i for i in range(23)]
    if offsets_l1 is None:
        offsets_l1 = [0] + [i * 1000 for i in range(1, 24)]

    sec_buf = bytearray()
    sec_buf.extend(struct.pack("<III", len(token_map), pad_comp, len(token_map)))
    for v in token_map:
        sec_buf.extend(struct.pack("<I", v))

    for lid in layer_ids:
        sec_buf.extend(struct.pack("<IHHQ", lid, 0, 0, 100_000))
        for p in primes_l1:
            sec_buf.extend(struct.pack("<Q", p))
        for o in offsets_l1:
            sec_buf.extend(struct.pack("<Q", o))
        for m in mults_l1:
            sec_buf.extend(struct.pack("<q", m))
        sec_buf.extend(struct.pack("<QQ", 0, 0))

    sec_off = 104 + 32
    hdr = bytearray(sec_off)
    struct.pack_into("<4sHHQQQII", hdr, 0, magic, version, 0, sec_off + len(sec_buf), 0, 0, 1, 1)
    struct.pack_into("<IIQQQ", hdr, 104, 3, 0, sec_off, len(sec_buf), 0)
    raw = bytes(hdr) + bytes(sec_buf)
    if truncate_bytes > 0:
        raw = raw[:-truncate_bytes]
    path.write_bytes(raw)
    return path


def _reference_engram_hash_sequence(token_ids, token_map, pad, primes, offsets, mults):
    """Exact replica of minidora-swarm-runtime-public/weight-index/src/rust/engram.rs."""
    comp = [int(token_map[tid]) for tid in token_ids]
    out = np.empty((len(comp), 24), dtype=np.int64)
    for pos in range(len(comp)):
        toks = [comp[pos - s] if pos >= s else pad for s in range(4)]
        prods = [(((int(toks[s]) * int(mults[s])) & 0xFFFFFFFFFFFFFFFF) - (0x10000000000000000 if ((int(toks[s]) * int(mults[s])) & 0x8000000000000000) else 0)) for s in range(4)]
        rolling = prods[0]
        for ng in range(1, 4):
            rolling ^= prods[ng]
            base = (ng - 1) * 8
            for h in range(8):
                c = base + h
                p = int(primes[c])
                out[pos, c] = (rolling % p) + int(offsets[c])
    return out


class TestScaledViewsAndWidx(unittest.TestCase):
    def test_n3_matches_original_layout(self):
        data = ("先頭の文章です。" * 20 + "末尾の文章です。").encode("utf-8")
        views = swarm_scale.make_scaled_views(data, n_peers=3)
        self.assertEqual(len(views), 3)
        self.assertTrue(all(len(v) == 96 for v in views))
        self.assertEqual(bytes(views[0]), data[-12:].rjust(96, b" "))
        self.assertEqual(bytes(views[1]), data[-96:].rjust(96, b" "))

    def test_scales_to_arbitrary_peer_counts(self):
        data = ("alpha_func_01 日本語テスト payload " * 30).encode("utf-8")
        for n in (3, 6, 9, 12, 16, 20):
            views = swarm_scale.make_scaled_views(data, n_peers=n)
            self.assertEqual(len(views), n)
            self.assertTrue(all(len(v) == 96 for v in views))

    def test_widx_signature_appends_extra_peer(self):
        data = b"short text"
        sig = b"widx:1a 2b 3c 4d"
        views = swarm_scale.make_scaled_views(data, n_peers=9, widx_signature=sig)
        self.assertEqual(len(views), 10)
        self.assertEqual(bytes(views[-1]), sig.rjust(96, b" "))

    def test_overlap_score(self):
        self.assertEqual(swarm_scale.StaticWeightFeeder.overlap_score(frozenset(), frozenset({1})), 0.0)
        self.assertAlmostEqual(
            swarm_scale.StaticWeightFeeder.overlap_score(frozenset({1, 2, 3}), frozenset({2, 3, 4})),
            0.5,
        )

    def test_signed_i64_boundary_matches_rust_rem_euclid(self):
        # Review boundary case: t=3, mult=-1, other prods=0, prime=11 -> (-3) rem_euclid 11 == 8 (NOT 5)
        with tempfile.TemporaryDirectory() as d:
            p = _build_synthetic_widx(
                Path(d) / "boundary.widx",
                token_map=[0, 1, 2, 3, 4, 5],
                pad_comp=0,
                mults_l1=[-1, 0, 0, 0],
                primes_l1=[11] + [13 + 2 * i for i in range(23)],
                offsets_l1=[0] * 24,
            )
            hasher = gguf_widx.WidxDirectEngramHasher(p, tokenizer_path=None, layer_id=1)
            self.assertEqual(hasher.MODE, "row_id_only")
            mat = hasher.hash_sequence([3], layer_id=1)
            self.assertEqual(int(mat[0, 0]), 8)

            # Overflow + negative multipliers matching reference engram.rs across all 24 columns
            mults_ovf = [-4611686018427387911, 3037000501, -999999937, 1000000007]
            primes_ovf = [10007 + 2 * i for i in range(24)]
            offsets_ovf = [i * 50000 for i in range(24)]
            tmap = [i * 7 + 3 for i in range(64)]
            p2 = _build_synthetic_widx(
                Path(d) / "overflow.widx",
                token_map=tmap,
                pad_comp=5,
                mults_l1=mults_ovf,
                primes_l1=primes_ovf,
                offsets_l1=offsets_ovf,
            )
            hasher2 = gguf_widx.WidxDirectEngramHasher(p2, tokenizer_path=None, layer_id=1)
            seq = [0, 3, 17, 63, 42, 1, 19]
            got = hasher2.hash_sequence(seq, layer_id=1)
            ref = _reference_engram_hash_sequence(seq, tmap, 5, primes_ovf, offsets_ovf, mults_ovf)
            np.testing.assert_array_equal(got, ref)

    def test_strict_out_of_range_token_and_unknown_layer_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = _build_synthetic_widx(Path(d) / "strict.widx", token_map=[0, 1, 2, 3])
            # Unknown layer MUST raise (never silently substitute layer 1)
            with self.assertRaises(ValueError):
                gguf_widx.WidxDirectEngramHasher(p, tokenizer_path=None, layer_id=2)

            hasher = gguf_widx.WidxDirectEngramHasher(p, tokenizer_path=None, layer_id=1)
            # Out-of-range token MUST raise (never silently substitute pad)
            with self.assertRaises(ValueError):
                hasher.hash_sequence([0, 99])
            with self.assertRaises(ValueError):
                hasher.hash_sequence([-1])

    def test_corrupt_widx_and_invalid_layer_disable_index_without_crashing(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            fake_tok = tmp / "tok.json"
            fake_tok.write_text("{}", encoding="utf-8")

            cases = [
                ("empty", b""),
                ("bad_magic", b"NOPE" + b"\x00" * 200),
            ]
            for name, content in cases:
                cp = tmp / f"{name}.widx"
                cp.write_bytes(content)
                feeder = swarm_scale.StaticWeightFeeder(widx_index=cp, tokenizer_path=fake_tok, layer_id=1)
                self.assertFalse(feeder.enabled)
                self.assertEqual(feeder.status["direct_widx_mode"], "disabled")
                self.assertTrue(feeder.disabled_reasons)
                self.assertEqual(feeder.signature("テスト"), (b"", frozenset()))

            # Truncated valid file
            tp = _build_synthetic_widx(tmp / "trunc.widx", token_map=[0, 1, 2, 3], truncate_bytes=40)
            feeder_t = swarm_scale.StaticWeightFeeder(widx_index=tp, tokenizer_path=fake_tok, layer_id=1)
            self.assertFalse(feeder_t.enabled)
            self.assertTrue(feeder_t.disabled_reasons)

            # Invalid layer_id -> disabled cleanly & observable
            vp = _build_synthetic_widx(tmp / "valid.widx", token_map=[0, 1, 2, 3])
            feeder_l = swarm_scale.StaticWeightFeeder(widx_index=vp, tokenizer_path=fake_tok, layer_id=99)
            self.assertFalse(feeder_l.enabled)
            self.assertTrue(any("layer_id" in r for r in feeder_l.disabled_reasons))

    def test_missing_tokenizer_disables_pseudo_id_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            fake_bin = Path(d) / "widx"
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            feeder = swarm_scale.StaticWeightFeeder(widx_bin=fake_bin, tokenizer_path=None)
            self.assertFalse(feeder.enabled)
            self.assertEqual(feeder.status["mcp_widx_mode"], "disabled")
            self.assertEqual(feeder._tokenize("hello world"), [])
            self.assertTrue(any("tokenizer missing" in r for r in feeder.disabled_reasons))

    def test_mcp_timeout_and_child_reaping_and_no_failure_caching(self):
        with tempfile.TemporaryDirectory() as d:
            # Hanging child script that ignores stdin and sleeps
            hang_bin = Path(d) / "hang_widx.py"
            hang_bin.write_text(
                f"#!{sys.executable}\nimport time\ntime.sleep(30)\n",
                encoding="utf-8",
            )
            hang_bin.chmod(0o755)
            fake_tok = Path(d) / "tok.json"
            fake_tok.write_text("{}", encoding="utf-8")

            feeder = swarm_scale.StaticWeightFeeder(
                widx_bin=hang_bin, tokenizer_path=fake_tok, rpc_timeout=0.15
            )
            self.assertTrue(feeder.enabled)
            self.assertEqual(feeder.status["mcp_widx_mode"], "weight_lookup")
            feeder._tokenize = MagicMock(return_value=[1, 2, 3])

            with self.assertRaises(TimeoutError):
                feeder.call_tool("weight_index_engram", {"token_ids": [1, 2, 3], "layer_id": 1})
            # Child must have been reaped and cleared
            self.assertIsNone(feeder._proc)

            # Failure during signature() MUST NOT cache empty result; subsequent success caches
            feeder.call_tool = MagicMock(side_effect=[TimeoutError("boom"), {"sample_row_ids": [16, 32]}])
            sig1, rows1 = feeder.signature("retry_me")
            self.assertEqual((sig1, rows1), (b"", frozenset()))
            self.assertEqual(feeder.failure_count, 1)
            self.assertEqual(feeder.status["cache_size"], 0)

            sig2, rows2 = feeder.signature("retry_me")
            self.assertEqual(rows2, frozenset({16, 32}))
            self.assertTrue(sig2.startswith(b"widx:"))
            self.assertEqual(feeder.status["cache_size"], 1)
            # Third call hits cache
            sig3, rows3 = feeder.signature("retry_me")
            self.assertEqual((sig3, rows3), (sig2, rows2))
            self.assertEqual(feeder.call_tool.call_count, 2)

    def test_gwidx_disabled_by_default_in_from_env(self):
        with tempfile.TemporaryDirectory() as d:
            npz = Path(d) / "router.npz"
            np.savez_compressed(
                npz,
                codes=np.zeros((8, 16), dtype=np.uint8),
                ids=np.arange(8, dtype=np.uint32),
                proj_dim=np.int32(128),
            )
            env_default = {"MIO_GWIDX_PATH": str(npz)}
            with patch.dict(os.environ, env_default, clear=True):
                self.assertIsNone(swarm_scale.StaticWeightFeeder.from_env())

            env_opt_in = {"MIO_GWIDX_PATH": str(npz), "MIO_GWIDX_ENABLE": "1"}
            with patch.dict(os.environ, env_opt_in, clear=True):
                f = swarm_scale.StaticWeightFeeder.from_env()
                self.assertIsNotNone(f)
                self.assertEqual(f.status["gwidx_mode"], "experimental_router_sketch")




class TestV4SwarmCacheAndRpc(unittest.TestCase):
    def _make_stub_swarm(self, feeder, widx_weight=0.55):
        import collections
        import subprocess, threading, time
        import context

        # Lightweight torch-free tensor stub supporting matmul, max, mean, sum
        class _Vec:
            def __init__(self, arr):
                self.a = np.asarray(arr, dtype=np.float32)
            @property
            def T(self):
                return _Vec(self.a.T)
            def __getitem__(self, idx):
                return _Vec(self.a[idx])
            def __matmul__(self, other):
                return _Vec(self.a @ other.a)
            def __mul__(self, other):
                return _Vec(self.a * other.a)
            def max(self, dim=-1):
                return type("M", (), {"values": _Vec(self.a.max(axis=dim))})()
            def mean(self):
                return float(self.a.mean())
            def sum(self):
                return float(self.a.sum())

        class _NoGrad:
            def __enter__(self): return None
            def __exit__(self, *a): return False

        sw = object.__new__(context.Swarm)
        sw.torch = type("T", (), {"inference_mode": staticmethod(lambda: _NoGrad())})()
        sw.n_peers = 3
        sw.widx_weight = widx_weight
        sw.feeder = feeder
        sw._lock = threading.Lock()
        sw._cache = collections.OrderedDict()
        sw._engine = MagicMock()
        sw._engine.encode_with_stats.side_effect = lambda text, n_peers=3, widx_signature=None: (
            _Vec(np.ones((4, 8), dtype=np.float32) / np.sqrt(8.0)),
            {"n_peers": 3, "dispersion": 1.0},
        )
        return sw

    def test_swarm_encode_cached_timeout_then_success_3_calls(self):
        # Exact review scenario: 1st call Timeout -> 2nd call succeeds -> 3rd call hits cache
        feeder = swarm_scale.StaticWeightFeeder()
        feeder.enabled = True
        feeder._mcp_ready = True
        feeder._tokenize = MagicMock(return_value=[10, 20, 30])
        feeder.call_tool = MagicMock(side_effect=[TimeoutError("first timeout"), {"sample_row_ids": [100, 200]}])

        sw = self._make_stub_swarm(feeder)
        _v1, _s1, rows1 = sw._encode_cached("same_query")
        self.assertEqual(rows1, frozenset())
        self.assertEqual(len(sw._cache), 0)

        _v2, _s2, rows2 = sw._encode_cached("same_query")
        self.assertEqual(rows2, frozenset({100, 200}))
        self.assertEqual(len(sw._cache), 1)

        _v3, _s3, rows3 = sw._encode_cached("same_query")
        self.assertEqual(rows3, frozenset({100, 200}))
        # Real tool called twice (1st failed + 2nd succeeded), 3rd served from cache
        self.assertEqual(feeder.call_tool.call_count, 2)

    def test_partial_failure_not_cached_in_feeder_or_swarm(self):
        feeder = swarm_scale.StaticWeightFeeder()
        feeder.enabled = True
        feeder._direct_widx = MagicMock()
        feeder._direct_widx.hash_text.return_value = (b"widx:1", frozenset({1, 2}))
        feeder._gwidx = MagicMock()
        feeder._gwidx.scan.side_effect = [RuntimeError("partial gwidx fail"), (b"gwidx:3", frozenset({3}))]

        sw = self._make_stub_swarm(feeder)
        sig1, rows1, ok1 = feeder.signature_with_status("partial_q")
        self.assertFalse(ok1)
        # v5: partial-failure signature/rows must NOT be returned or used for scoring on this request
        self.assertEqual(sig1, b"")
        self.assertEqual(rows1, frozenset())
        self.assertEqual(feeder.status["cache_size"], 0)

        # Through Swarm._encode_cached: partial failure must neither be used for scoring nor cached
        feeder._gwidx.scan.side_effect = [RuntimeError("partial gwidx fail"), (b"gwidx:3", frozenset({3}))]
        _v1, _s1, r1 = sw._encode_cached("partial_q2")
        self.assertEqual(r1, frozenset())
        self.assertIsNone(sw._engine.encode_with_stats.call_args.kwargs.get("widx_signature"))
        self.assertEqual(len(sw._cache), 0)
        _v2, _s2, r2 = sw._encode_cached("partial_q2")
        self.assertIn((1 << 40) | 3, r2)
        self.assertEqual(len(sw._cache), 1)

    def test_row_missing_candidate_cannot_beat_matched_candidate_via_unscaled_sim(self):
        feeder = swarm_scale.StaticWeightFeeder()
        feeder.enabled = True
        mapping = {
            "query": (b"widx:1 2", frozenset({1, 2}), True),
            "missing_rows_high_sim": (b"", frozenset(), True),
            "matched_rows_med_sim": (b"widx:1 2", frozenset({1, 2}), True),
        }
        feeder.signature_with_status = lambda t: mapping[t]
        sw = self._make_stub_swarm(feeder, widx_weight=0.55)
        # Make missing_rows_high_sim have higher raw vector sim (1.0) than matched_rows_med_sim (0.7)
        import context
        def enc_side_effect(text, n_peers=3, widx_signature=None):
            if text == "matched_rows_med_sim":
                v = np.zeros((4, 8), dtype=np.float32)
                v[:, 0] = 0.7
                v[:, 1] = np.sqrt(1.0 - 0.49)
            else:
                v = np.zeros((4, 8), dtype=np.float32)
                v[:, 0] = 1.0
            class _V:
                def __init__(self, a): self.a = a
                @property
                def T(self): return _V(self.a.T)
                def __getitem__(self, i): return _V(self.a[i])
                def __matmul__(self, o): return _V(self.a @ o.a)
                def __mul__(self, o): return _V(self.a * o.a)
                def max(self, dim=-1): return type("M", (), {"values": _V(self.a.max(axis=dim))})()
                def mean(self): return float(self.a.mean())
                def sum(self): return float(self.a.sum())
            return _V(v), {"n_peers": 3, "dispersion": 1.0}
        sw._engine.encode_with_stats.side_effect = enc_side_effect
        order = sw.rank("query", ["missing_rows_high_sim", "matched_rows_med_sim"])
        # With uniform blending: missing -> 0.45*1.0 + 0.55*0.0 = 0.45; matched -> 0.45*0.7 + 0.55*1.0 = 0.865
        self.assertEqual(order[0], 1)

    def test_mcp_notifications_fragmented_response_and_init_timeout_reaping(self):
        with tempfile.TemporaryDirectory() as d:
            # 1. Mock MCP server sending JSON-RPC notification + fragmented response in chunks
            proto_bin = Path(d) / "proto_widx.py"
            proto_bin.write_text(
                f"#!{sys.executable}\n"
                "import json, sys, time\n"
                "for line in sys.stdin:\n"
                "    req = json.loads(line)\n"
                "    rid = req['id']\n"
                "    if req['method'] == 'initialize':\n"
                "        notif = json.dumps({'jsonrpc':'2.0','method':'notifications/ready','params':{}}) + '\\n'\n"
                "        resp = json.dumps({'jsonrpc':'2.0','id':rid,'result':{'protocolVersion':'2024-11-05'}}) + '\\n'\n"
                "        # Send notification + response coalesced in one write\n"
                "        sys.stdout.write(notif + resp); sys.stdout.flush()\n"
                "    else:\n"
                "        notif = json.dumps({'jsonrpc':'2.0','method':'notifications/progress','params':{'p':1}}) + '\\n'\n"
                "        payload = json.dumps({'jsonrpc':'2.0','id':rid,'result':{'content':[{'text':json.dumps({'sample_row_ids':[7,14,21]})}]}}) + '\\n'\n"
                "        sys.stdout.write(notif); sys.stdout.flush()\n"
                "        mid = len(payload) // 2\n"
                "        sys.stdout.write(payload[:mid]); sys.stdout.flush()\n"
                "        time.sleep(0.03)\n"
                "        sys.stdout.write(payload[mid:]); sys.stdout.flush()\n",
                encoding="utf-8",
            )
            proto_bin.chmod(0o755)
            fake_tok = Path(d) / "tok.json"
            fake_tok.write_text("{}", encoding="utf-8")

            feeder = swarm_scale.StaticWeightFeeder(widx_bin=proto_bin, tokenizer_path=fake_tok, rpc_timeout=5.0)
            try:
                res = feeder.call_tool("weight_index_engram", {"token_ids": [1, 2], "layer_id": 1})
                self.assertEqual(res["sample_row_ids"], [7, 14, 21])
            finally:
                feeder.close()
            self.assertIsNone(feeder._proc)

            # 2. Slow init exceeding deadline must timeout and reap child
            slow_init = Path(d) / "slow_init.py"
            slow_init.write_text(
                f"#!{sys.executable}\nimport time\ntime.sleep(10)\n",
                encoding="utf-8",
            )
            slow_init.chmod(0o755)
            feeder2 = swarm_scale.StaticWeightFeeder(widx_bin=slow_init, tokenizer_path=fake_tok, rpc_timeout=0.15)
            with self.assertRaises(TimeoutError):
                feeder2.call_tool("weight_index_engram", {"token_ids": [1], "layer_id": 1})
            self.assertIsNone(feeder2._proc)



    def test_v5_rpc_lock_timeout_and_stdin_write_timeout(self):
        import threading
        feeder = swarm_scale.StaticWeightFeeder(rpc_timeout=0.08)
        # Hold lock from another thread so call_tool must fail within rpc_timeout
        acquired = threading.Event()
        release = threading.Event()
        def _holder():
            feeder._lock.acquire()
            acquired.set()
            release.wait(2.0)
            feeder._lock.release()
        t = threading.Thread(target=_holder, daemon=True)
        t.start()
        acquired.wait(1.0)
        t0 = time.monotonic()
        try:
            with self.assertRaises(TimeoutError):
                feeder.call_tool("weight_index_engram", {"token_ids": [1], "layer_id": 1})
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 0.5)
        finally:
            release.set()
            t.join(1.0)

        # Write timeout test: mock a non-reading child pipe with huge payload
        with tempfile.TemporaryDirectory() as d:
            sink = Path(d) / "no_read.py"
            sink.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(5)\n", encoding="utf-8")
            sink.chmod(0o755)
            proc = subprocess.Popen([str(sink)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            try:
                huge = b"x" * (4 * 1024 * 1024)
                with self.assertRaises(TimeoutError):
                    feeder._write_all_with_timeout(proc, huge, time.monotonic() + 0.08)
            finally:
                proc.kill()
                proc.wait(timeout=2)
                for pipe in (proc.stdin, proc.stdout):
                    if pipe is not None:
                        pipe.close()


if __name__ == "__main__":
    unittest.main()
