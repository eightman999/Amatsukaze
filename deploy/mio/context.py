"""Rank only texts supplied in this request. Never treat tool output as a user fact."""
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading

from swarm_scale import PrecomputedMiniDora, StaticWeightFeeder


class Swarm:
    def __init__(self, home, lock, n_peers=None, feeder=None):
        import torch
        from encoders import weights
        self.torch = torch
        self.n_peers = max(3, int(n_peers if n_peers is not None else os.environ.get("MIO_SWARM_SIZE", "9")))
        self.widx_weight = float(os.environ.get("MIO_WIDX_WEIGHT", "0.55"))
        self.feeder = feeder if feeder is not None else StaticWeightFeeder.from_env()
        self._lock = threading.Lock()
        self._cache = OrderedDict()
        threads = max(1, int(os.environ.get("MIO_SWARM_THREADS", "2")))
        torch.set_num_threads(threads)
        name = "models/minidora.safetensors"
        path = Path(home) / name
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != json.loads(lock.read_text())[name]:
                raise ValueError("MiniDora checkpoint mismatch")
        self.weights = weights(path, "cpu")
        self._engine = PrecomputedMiniDora(self.weights, torch)
        self.encode = self._encode_compat
        self.rank("warmup", ["warmup"])

    def _encode_compat(self, _w, text):
        """Backward-compatible encoder interface used by shadow.py (Engramer)."""
        vec, _stats, _rows = self._encode_cached(text)
        return vec

    def _query_feeder(self, text):
        """Return `(sig_bytes, widx_rows, cacheable_ok)` distinguishing clean results from transient/partial failures."""
        if not (self.feeder and getattr(self.feeder, "enabled", False)):
            return b"", frozenset(), True
        if hasattr(self.feeder, "signature_with_status"):
            return self.feeder.signature_with_status(text)
        # Compatibility with custom/test feeders implementing only signature(text)
        try:
            sig_bytes, widx_rows = self.feeder.signature(text)
            return sig_bytes, widx_rows, True
        except Exception:
            return b"", frozenset(), False

    def _encode_cached(self, text):
        with self._lock:
            cached = self._cache.get(text)
            if cached is not None:
                self._cache.move_to_end(text)
                return cached
        sig_bytes, widx_rows, feeder_ok = self._query_feeder(text)
        if not feeder_ok:
            sig_bytes = b""
            widx_rows = frozenset()
        with self.torch.inference_mode():
            vec, stats = self._engine.encode_with_stats(
                text,
                n_peers=self.n_peers,
                widx_signature=sig_bytes or None,
            )
        entry = (vec, stats, widx_rows)
        # Never cache entries produced during transient or partial feeder failure.
        if feeder_ok:
            with self._lock:
                self._cache[text] = entry
                if len(self._cache) > 128:
                    self._cache.popitem(last=False)
        return entry

    def rank(self, query, texts):
        with self.torch.inference_mode():
            q_vec, q_stats, q_rows = self._encode_cached(query)
            q_disp = float(q_stats.get("dispersion", 0.0))
            use_widx = bool(q_rows and self.widx_weight > 0.0)
            w_eff = min(0.75, self.widx_weight * (1.0 + 0.15 * max(0.0, q_disp - 1.5))) if use_widx else 0.0
            q_peers, q_cons = q_vec[:-1], q_vec[-1]
            scores = []
            for text in texts:
                c_vec, _c_stats, c_rows = self._encode_cached(text)
                c_peers, c_cons = c_vec[:-1], c_vec[-1]
                cross = (q_peers @ c_peers.T).max(dim=-1).values.mean()
                cons = (q_cons * c_cons).sum()
                sim = float(0.6 * cross + 0.4 * cons)
                if use_widx:
                    # Apply the same blend uniformly even when a candidate has missing rows (ov = 0.0)
                    # so row-missing candidates cannot retain an unscaled raw similarity advantage.
                    ov = StaticWeightFeeder.overlap_score(q_rows, c_rows)
                    sim = (1.0 - w_eff) * sim + w_eff * ov
                scores.append(sim)
            return sorted(range(len(scores)), key=lambda i: (scores[i], i), reverse=True)


def history_order(query, earlier, rank, selector):
    """Use Mugen to shortlist older user turns. Never split message/tool chains."""
    texts = [rows[0]["content"] for rows in earlier]
    if selector is None or len(texts) <= 32:
        return rank(query, texts)
    def page(text):
        if len(text) > 2048:
            text = text[:1024] + text[-1024:]
        return " ".join(str(ord(c)) for c in text) + "\n"

    payload = page(query) + "".join(map(page, texts))
    try:
        result = subprocess.run([selector], input=payload.encode("ascii"), stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, env={}, timeout=1, check=True)
        order = [int(i) for i in result.stdout.split()]
        if sorted(order) != list(range(len(texts))):
            return rank(query, texts)
    except (OSError, ValueError, subprocess.SubprocessError):
        return rank(query, texts)
    pool = sorted(set(order[:16]).union(range(len(texts)-8, len(texts))))
    ranked = rank(query, [texts[i] for i in pool])
    return [pool[i] for i in ranked] + [i for i in order if i not in pool]


def select(messages, rank, selector=None):
    """Keep system instructions, the active turn and tool chains intact."""
    starts = [i for i, m in enumerate(messages) if m["role"] == "user"]
    if not starts:
        raise ValueError("missing user")
    turns = [messages[i:j] for i, j in zip(starts, starts[1:] + [len(messages)])]
    if len(turns) <= 2:
        return messages
    recent = turns[-2:]
    earlier = turns[:-2]
    sizes = [len(json.dumps(row, ensure_ascii=False).encode()) for row in earlier]
    remaining = 16384
    if sum(sizes) <= remaining:
        return messages
    order = history_order(turns[-1][0]["content"], earlier, rank, selector)
    keep = set()
    for i in order:
        if sizes[i] <= remaining:
            remaining -= sizes[i]
            keep.add(i)
    history = [m for i, row in enumerate(earlier) for m in row
               if i in keep or m["role"] == "system"]
    return messages[:starts[0]] + history + [m for row in recent for m in row]
