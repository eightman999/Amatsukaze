"""Scaled MiniDora Swarm (N-peer centrality + dispersion) with Static Weight Index (widx) feeder.

Uses the exact frozen `minidora.safetensors` weights (SHA-256 unchanged) while:
1. Scaling peer population N (default 9, configurable via MIO_SWARM_SIZE, N >= 3) across
   multi-scale positional, structural, identifier, and UTF-8 Japanese views.
2. Computing centrality consensus and peer dispersion (from minidora-swarm-runtime's
   FrozenMinidoraGLA) to downweight noisy/outlier peers.
3. Optionally feeding static LLM weight-index signatures into MiniDora:
   - `row_id_only` mode (`WidxDirectEngramHasher`): bit-exact Engram row-ID calculation
     from `.widx v1` metadata in RAM (zero disk weight-row lookup).
   - `weight_lookup` mode (`widx mcp` child process): bounded deadline across init +
     fragmented reads + JSON-RPC notifications, strict child reaping, and no pseudo-ID fallback.
   - `experimental_router_sketch` mode (`GgufStaticRouterIndex`): OFF by default unless
     explicitly enabled via `MIO_GWIDX_ENABLE=1`.
"""
from __future__ import annotations

import atexit
from collections import OrderedDict
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import threading
import time
from typing import Any

PUNCT = b" \t\n\r.,;:!?()[]{}<>\"'`=+-*/\\|@#$_"


def _struct_of(buf: bytes) -> bytes:
    return bytes(b for i, b in enumerate(buf) if (i % 2 == 0) or (b in PUNCT))


def make_scaled_views(
    data: bytes,
    n_peers: int = 9,
    widx_signature: bytes | None = None,
) -> list[list[int]]:
    """Build `n_peers` 96-byte views (+ optional static-weight-index peer view).

    Peers 0..2 match the original 3-peer MiniDora layout byte-for-byte.
    """
    n_peers = max(3, int(n_peers))
    total = len(data)
    views: list[bytes] = [
        data[-12:],
        data[-96:],
        _struct_of(data[-144:])[-96:],
    ]
    if n_peers > 3:
        mid = max(0, (total - 96) // 2)
        q1 = max(0, (total - 96) // 4)
        q3 = max(0, (3 * (total - 96)) // 4)
        stride = max(1, total // 96)
        ident = bytes(
            b for b in data
            if (48 <= b <= 57) or (65 <= b <= 90) or (97 <= b <= 122) or b in b"_./:-"
        )
        non_ascii = bytes(b for b in data if b >= 128 or b in b" \n")
        extra: list[bytes] = [
            data[:96],
            data[mid : mid + 96],
            _struct_of(data[:144])[:96],
            data[-192:-96] if total > 96 else data[:96],
            data[::stride][:96],
            ident[-96:] if ident else data[-48:],
            non_ascii[-96:] if non_ascii else data[:96],
            data[q1 : q1 + 96],
            data[q3 : q3 + 96],
        ]
        views.extend(extra)
        if n_peers > len(views):
            rem = n_peers - len(views)
            span = max(0, total - 96)
            for k in range(rem):
                pos = int((k + 1) * span / (rem + 1))
                views.append(data[pos : pos + 96])
    selected = views[:n_peers]
    if widx_signature:
        selected = selected + [widx_signature[-96:]]
    return [list(v[-96:].rjust(96, b" ")) for v in selected]


class PrecomputedMiniDora:
    """Caches static recurrent matrices & runs batched N-peer MiniDora GLA on CPU."""

    def __init__(self, weights: dict[str, Any], torch_mod: Any) -> None:
        self.w = weights
        self.torch = torch_mod
        self.F = torch_mod.nn.functional
        self.pre_blocks: list[tuple[Any, Any]] = []
        for b in range(4):
            p = f"blks.{b}."
            mat = weights[p + "U"].mT @ weights[p + "W"] * 0.8
            gain = weights[p + "la"].sigmoid().view(8, 32)
            self.pre_blocks.append((mat, gain))
        self.layer_mix = weights["comm_router.layer_logits"].softmax(-1)
        self.has_head = ("wr" in weights) and ("br" in weights) and ("comm_router.norm.weight" in weights)

    def _linear(self, x: Any, key: str) -> Any:
        return self.F.linear(x, self.w[key + ".weight"], self.w.get(key + ".bias"))

    def _norm(self, x: Any, key: str) -> Any:
        return self.F.layer_norm(x, x.shape[-1:], self.w[key + ".weight"], self.w[key + ".bias"])

    def _rms(self, x: Any, weight: Any) -> Any:
        return self.F.rms_norm(x, x.shape[-1:], weight, eps=1e-6)

    def _conv(self, x: Any, key: str, pad: int) -> Any:
        y = self.F.conv1d(
            x.transpose(-1, -2),
            self.w[key + ".weight"],
            self.w[key + ".bias"],
            groups=x.shape[-1],
            padding=pad,
        )
        return y[..., : x.shape[-2]].transpose(-1, -2)

    def encode_with_stats(
        self,
        text: str,
        n_peers: int = 9,
        widx_signature: bytes | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Return `(embeddings [P+1, 256], stats)` where P = n_peers (+1 if widx_signature)."""
        torch = self.torch
        F = self.F
        w = self.w
        data = text.encode("utf-8", errors="ignore")
        views = make_scaled_views(data, n_peers=n_peers, widx_signature=widx_signature)
        n = len(views)
        ids = torch.tensor(views, device=w["e0"].device, dtype=torch.long).view(n, 32, 3)
        x = w["e0"][ids[:, :, 0]] + w["e1"][ids[:, :, 1]] + w["e2"][ids[:, :, 2]]

        for b in range(4):
            p = f"blks.{b}."
            u = F.linear(self._rms(x, w[p + "n1"]), w[p + "wi"]).reshape(n, 32, 8, 32)
            matrix, gain = self.pre_blocks[b]
            h = x.new_zeros(n, 8, 32)
            states = []
            for row in u.unbind(1):
                delta = torch.bmm(h.transpose(0, 1), matrix).transpose(0, 1)
                h = gain * h + (1.0 - gain) * (row + delta).tanh()
                states.append(h)
            x = x + F.linear(torch.stack(states, 1).flatten(2), w[p + "wo"])
            gate, up = F.linear(self._rms(x, w[p + "n2"]), w[p + "wgu"]).chunk(2, -1)
            x = x + F.linear(F.silu(gate) * up, w[p + "wd"])

        x = self._rms(x, w["nf"])
        value = 0
        for b in range(4):
            p = f"af_blocks.{b}."
            m = self._norm(x, p + "norm_conv")
            x = x + self._conv(m, p + "conv.conv", 6) * self._linear(m, p + "conv_gate").sigmoid()
            m = self._norm(x, p + "norm_mix")
            q, k, v, g = self._linear(m, p + "mixer.qkvg").chunk(4, -1)
            q_h = F.silu(q).reshape(n, 32, 8, 32).transpose(1, 2)
            k_h = F.silu(k).reshape(n, 32, 8, 32).transpose(1, 2)
            v_h = v.reshape(n, 32, 8, 32).transpose(1, 2)
            decay = F.logsigmoid(2.0 + self._linear(m, p + "mixer.decay_proj")).transpose(1, 2).cumsum(-1)
            mask = (decay.unsqueeze(-1) - decay.unsqueeze(-2)).tril().exp().tril()
            result = ((q_h @ k_h.mT) * mask) @ v_h
            x = x + self._linear(result.transpose(1, 2).flatten(2) * F.silu(g), p + "mixer.proj")
            m = self._norm(x, p + "norm_mlp")
            y = F.silu(self._linear(m, p + "w_gate")) * self._linear(m, p + "w_up")
            x = x + self._linear(y, p + "w_down")
            value = value + self.layer_mix[b] * x[:, -1]

        unit = F.normalize(value, dim=-1)
        cos = unit @ unit.T
        central = cos.mean(dim=-1).softmax(dim=0)
        consensus = F.normalize((central[:, None] * unit).sum(dim=0), dim=0)
        mixed = F.normalize(unit * 0.65 + consensus[None, :] * 0.35, dim=-1)
        geom_disp = float((0.5 * (1.0 - (mixed * consensus[None, :]).sum(dim=-1))).mean().item())

        if self.has_head:
            normed = self._norm(value, "comm_router.norm")
            probs = F.linear(normed, w["wr"], w["br"]).softmax(dim=-1)
            p_bar = (central[:, None] * probs).sum(dim=0, keepdim=True)
            ent = -(probs * probs.clamp_min(1e-20).log()).sum(-1)
            kl = (probs * (probs.clamp_min(1e-20).log() - p_bar.clamp_min(1e-20).log())).sum(-1)
            dispersion = float((ent + kl).mean().item()) + geom_disp
        else:
            dispersion = geom_disp

        out = torch.cat((mixed, consensus[None, :]), dim=0)
        return out, {
            "n_peers": n,
            "centrality": central.tolist(),
            "dispersion": dispersion,
        }


class StaticWeightFeeder:
    """Bridges `.widx v1` Engram row-ID hashing and/or `widx mcp` weight-row lookup into MiniDora.

    v4 guarantees:
      - `signature_with_status(text)` returns `(sig_bytes, row_ids, ok)` so upstream callers
        (such as `context.Swarm._encode_cached`) can strictly distinguish clean results from
        transient or partial failures and NEVER cache failed/partial entries.
      - Buffered JSON-RPC reader preserves bytes across fragmented reads and multi-line chunks,
        skips JSON-RPC notifications (no matching `id`), enforces a shared deadline across
        process initialization and response reading, and reaps child processes on any error.
    """

    def __init__(
        self,
        widx_bin: str | Path | None = None,
        widx_root: str | Path | None = None,
        widx_index: str | Path | None = None,
        tokenizer_path: str | Path | None = None,
        layer_id: int = 1,
        max_tokens: int = 64,
        gwidx_path: str | Path | None = None,
        rpc_timeout: float = 2.0,
    ) -> None:
        self.widx_bin = Path(widx_bin) if widx_bin else None
        self.widx_root = Path(widx_root) if widx_root else None
        self.widx_index = Path(widx_index) if widx_index else None
        self.tokenizer_path = Path(tokenizer_path) if tokenizer_path else None
        self.layer_id = int(layer_id)
        self.max_tokens = max(4, int(max_tokens))
        self.rpc_timeout = max(0.05, float(rpc_timeout))
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._rx_buf = bytearray()
        self._rpc_id = 0
        self._tokenizer: Any = None
        self._cache: OrderedDict[str, tuple[bytes, frozenset[int]]] = OrderedDict()
        self.disabled_reasons: list[str] = []
        self.failure_count: int = 0
        self.last_error: str | None = None

        self._direct_widx: Any = None
        if self.widx_index:
            if not self.widx_index.is_file():
                self._record_disable(f"direct_widx: index missing ({self.widx_index})")
            elif not (self.tokenizer_path and self.tokenizer_path.is_file()):
                self._record_disable("direct_widx: tokenizer missing")
            else:
                try:
                    from gguf_widx import WidxDirectEngramHasher
                    self._direct_widx = WidxDirectEngramHasher(
                        self.widx_index, self.tokenizer_path, layer_id=self.layer_id, max_tokens=self.max_tokens
                    )
                except Exception as exc:
                    self._direct_widx = None
                    self._record_disable(f"direct_widx: {type(exc).__name__}: {exc}")

        self._mcp_ready = False
        if self.widx_bin:
            if not self.widx_bin.is_file():
                self._record_disable(f"mcp_widx: binary missing ({self.widx_bin})")
            elif not (self.tokenizer_path and self.tokenizer_path.is_file()):
                self._record_disable("mcp_widx: tokenizer missing (pseudo-ID fallback disabled)")
            else:
                self._mcp_ready = True

        self._gwidx: Any = None
        if gwidx_path:
            gp = Path(gwidx_path)
            if not gp.is_file():
                self._record_disable(f"gwidx: file missing ({gp})")
            else:
                try:
                    from gguf_widx import GgufStaticRouterIndex
                    self._gwidx = GgufStaticRouterIndex(gp)
                except Exception as exc:
                    self._gwidx = None
                    self._record_disable(f"gwidx: {type(exc).__name__}: {exc}")

        self.enabled = bool(self._direct_widx is not None or self._mcp_ready or self._gwidx is not None)
        atexit.register(self.close)

    def _record_disable(self, reason: str) -> None:
        self.disabled_reasons.append(reason)
        print(f"StaticWeightFeeder disabled component: {reason}", file=sys.stderr, flush=True)

    @property
    def status(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "direct_widx_mode": self._direct_widx.MODE if self._direct_widx is not None else "disabled",
            "mcp_widx_mode": "weight_lookup" if self._mcp_ready else "disabled",
            "gwidx_mode": self._gwidx.MODE if self._gwidx is not None else "disabled",
            "disabled_reasons": list(self.disabled_reasons),
            "failure_count": self.failure_count,
            "last_error": self.last_error,
            "cache_size": len(self._cache),
        }

    @classmethod
    def from_env(cls) -> StaticWeightFeeder | None:
        widx_bin = os.environ.get("MIO_WIDX_BIN", "").strip()
        widx_root = os.environ.get("MIO_WIDX_ROOT", "").strip()
        widx_index = os.environ.get("MIO_WIDX_INDEX", "").strip()
        tok_path = os.environ.get("MIO_WIDX_TOKENIZER", "").strip()
        if not widx_bin and widx_root:
            cand = Path(widx_root) / "bin" / "widx"
            if cand.is_file():
                widx_bin = str(cand)
        gwidx_enable = os.environ.get("MIO_GWIDX_ENABLE", "0").strip() == "1"
        gwidx_path = os.environ.get("MIO_GWIDX_PATH", "").strip() if gwidx_enable else ""

        if not widx_index and not widx_bin and not gwidx_path:
            return None
        try:
            layer_id = int(os.environ.get("MIO_WIDX_ENGRAM_LAYER", "1"))
        except ValueError:
            layer_id = -1
        try:
            rpc_timeout = float(os.environ.get("MIO_WIDX_TIMEOUT", "2.0"))
        except ValueError:
            rpc_timeout = 2.0
        return cls(
            widx_bin=widx_bin or None,
            widx_root=(widx_root or (str(Path(widx_bin).resolve().parent.parent) if widx_bin else None)),
            widx_index=widx_index or None,
            tokenizer_path=tok_path or None,
            layer_id=layer_id,
            gwidx_path=gwidx_path or None,
            rpc_timeout=rpc_timeout,
        )

    def _ensure_tokenizer(self) -> Any:
        if self._tokenizer is not None:
            return self._tokenizer
        if self.tokenizer_path and self.tokenizer_path.is_file():
            from tokenizers import Tokenizer
            self._tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        return self._tokenizer

    def _tokenize(self, text: str) -> list[int]:
        tok = self._ensure_tokenizer()
        if tok is None:
            return []
        ids = tok.encode(text, add_special_tokens=False).ids
        return [int(i) for i in ids[: self.max_tokens]]

    def _kill_proc_unlocked(self) -> None:
        proc = self._proc
        self._proc = None
        self._rx_buf.clear()
        if proc is None:
            return
        for stream in (proc.stdin, proc.stdout):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
        else:
            try:
                proc.wait(timeout=0.1)
            except Exception:
                pass

    def _readline_with_timeout(self, proc: subprocess.Popen, deadline: float) -> str:
        assert proc.stdout is not None
        fd = proc.stdout.fileno()
        while True:
            nl = self._rx_buf.find(b"\n")
            if nl != -1:
                line = bytes(self._rx_buf[: nl + 1])
                del self._rx_buf[: nl + 1]
                return line.decode("utf-8", errors="replace")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"widx mcp timed out after {self.rpc_timeout:.2f}s")
            ready, _, _ = select.select([fd], [], [], remaining)
            if not ready:
                raise TimeoutError(f"widx mcp timed out after {self.rpc_timeout:.2f}s")
            chunk = os.read(fd, 4096)
            if not chunk:
                raise EOFError("widx mcp closed")
            self._rx_buf.extend(chunk)

    def _ensure_proc(self, deadline: float) -> subprocess.Popen:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self._kill_proc_unlocked()
        if self.widx_bin is None:
            raise FileNotFoundError("widx_bin is not configured")
        cmd = [str(self.widx_bin)]
        if self.widx_root:
            cmd.extend(["--root", str(self.widx_root)])
        if self.widx_index:
            cmd.extend(["--index", str(self.widx_index)])
        cmd.append("mcp")
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        try:
            self._rpc_unlocked("initialize", {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "amatsukaze-swarm", "version": "1.0"},
            }, deadline)
        except Exception:
            self._kill_proc_unlocked()
            raise
        return self._proc

    def _write_all_with_timeout(self, proc: subprocess.Popen[bytes], payload: bytes, deadline: float) -> None:
        assert proc.stdin is not None
        fd = proc.stdin.fileno()
        try:
            os.set_blocking(fd, False)
        except OSError:
            pass
        view = memoryview(payload)
        sent = 0
        while sent < len(payload):
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("widx mcp write timeout")
            _, wready, _ = select.select([], [fd], [], rem)
            if not wready:
                raise TimeoutError("widx mcp write timeout")
            try:
                n = os.write(fd, view[sent:])
            except BlockingIOError:
                continue
            if n <= 0:
                raise BrokenPipeError("widx mcp stdin closed")
            sent += n

    def _rpc_unlocked(self, method: str, params: dict[str, Any], deadline: float) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdin is not None
        self._rpc_id += 1
        req_id = self._rpc_id
        req = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        payload = (json.dumps(req, separators=(",", ":")) + "\n").encode("utf-8")
        self._write_all_with_timeout(self._proc, payload, deadline)
        while True:
            line = self._readline_with_timeout(self._proc, deadline).strip()
            if not line:
                continue
            resp = json.loads(line)
            if not isinstance(resp, dict):
                continue
            # Skip JSON-RPC notifications (no 'id') or responses for unrelated IDs.
            if "id" not in resp or resp.get("id") != req_id:
                continue
            if "error" in resp:
                raise RuntimeError(str(resp["error"]))
            return resp.get("result", {})

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        deadline = time.monotonic() + self.rpc_timeout
        rem = deadline - time.monotonic()
        if rem <= 0 or not self._lock.acquire(timeout=rem):
            raise TimeoutError("widx mcp lock timeout")
        try:
            try:
                self._ensure_proc(deadline)
                res = self._rpc_unlocked("tools/call", {"name": name, "arguments": arguments}, deadline)
                content = res.get("content", [])
                if content and isinstance(content[0], dict) and "text" in content[0]:
                    return json.loads(content[0]["text"])
                return res
            except Exception:
                self._kill_proc_unlocked()
                raise
        finally:
            self._lock.release()

    def signature_with_status(self, text: str) -> tuple[bytes, frozenset[int], bool]:
        """Return `(compact_signature_bytes, row_id_set, ok)`.

        `ok` is True ONLY when every active component succeeded without error.
        Transient or partial failures return `ok=False` and are NEVER cached.
        """
        if not self.enabled:
            return b"", frozenset(), True
        with self._lock:
            cached = self._cache.get(text)
            if cached is not None:
                self._cache.move_to_end(text)
                return cached[0], cached[1], True

        parts: list[bytes] = []
        all_rows: set[int] = set()
        had_failure = False

        if self._direct_widx is not None:
            try:
                dsig, drows = self._direct_widx.hash_text(text)
                if drows:
                    all_rows.update(drows)
                    parts.append(dsig)
            except Exception as exc:
                had_failure = True
                self.failure_count += 1
                self.last_error = f"direct_widx: {type(exc).__name__}: {exc}"
        elif self._mcp_ready:
            try:
                toks = self._tokenize(text)
            except Exception as exc:
                toks = []
                had_failure = True
                self.failure_count += 1
                self.last_error = f"mcp_tokenize: {type(exc).__name__}: {exc}"
            if toks:
                try:
                    data = self.call_tool("weight_index_engram", {
                        "token_ids": toks,
                        "layer_id": self.layer_id,
                    })
                    rows = data.get("sample_row_ids") or data.get("row_ids") or []
                    row_ids = [int(r) for r in rows]
                    all_rows.update(row_ids)
                    if row_ids:
                        parts.append(("widx:" + " ".join(f"{r:x}" for r in sorted(set(row_ids))[:12])).encode("ascii"))
                except Exception as exc:
                    had_failure = True
                    self.failure_count += 1
                    self.last_error = f"mcp_widx: {type(exc).__name__}: {exc}"

        if self._gwidx is not None:
            try:
                gsig, grows = self._gwidx.scan(text, top_k=12)
                if grows:
                    all_rows.update((1 << 40) | int(r) for r in grows)
                    parts.append(gsig)
            except Exception as exc:
                had_failure = True
                self.failure_count += 1
                self.last_error = f"gwidx: {type(exc).__name__}: {exc}"

        if had_failure:
            # Never leak partial-failure signature/rows into scoring for this request or cache.
            return b"", frozenset(), False
        result = (b" ".join(parts), frozenset(all_rows))
        with self._lock:
            self._cache[text] = result
            if len(self._cache) > 128:
                self._cache.popitem(last=False)
        return result[0], result[1], True

    def signature(self, text: str) -> tuple[bytes, frozenset[int]]:
        """Backward-compatible wrapper returning `(sig_bytes, row_id_set)`."""
        sig, rows, _ok = self.signature_with_status(text)
        return sig, rows

    @staticmethod
    def overlap_score(q_rows: frozenset[int], c_rows: frozenset[int]) -> float:
        if not q_rows or not c_rows:
            return 0.0
        inter = len(q_rows & c_rows)
        union = len(q_rows | c_rows)
        return inter / union if union else 0.0

    def close(self) -> None:
        with self._lock:
            self._kill_proc_unlocked()
