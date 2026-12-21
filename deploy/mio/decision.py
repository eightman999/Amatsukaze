"""Local JevLite-SWEChat + calibrated Qwen4 Slot-1 hybrid preflight router.

Decisions are hints, never tool arguments.
Modes (via MIO_DECISION_MODE):
  - "hybrid" (default when vote is supplied): run JevLite first with calibrated
    temperature & confidence; escalate uncertain cases (conf < MIO_DECISION_CONF)
    or busy-lock contention to a 1-token Slot-1 vote on the active LLM.
  - "qwen4" (full replacement): skip JevLite weights entirely and run 1-token Slot-1
    typed decision directly on the active LLM (requires >=2 slots when dual_slot=True).
  - "jev" (legacy): JevLite-only with LRU cache and calibrated scoring.
"""
from collections import OrderedDict
import hashlib
import json
import math
import os
import threading


# Keep the PRE tasks, label order, prompt framing and temperature in sync
# with crates/amatsukaze/src/models.rs (Models::decide).
PRE = (
    ("作業規模をツールの実行回数で見積もってください。",
     ("0: 0回", "1: 1〜3回の軽い作業", "2: 4〜12回の調査や実装", "3: 13回以上の複数工程")),
    ("ユーザーの今回の依頼にツールの実行が必要か？",
     ("false: 文章だけで完結する", "true: 確認、実行、編集等の操作が必要")),
)
FILES = ("converted/jev.json", "converted/jev.safetensors", "models/tokenizer/tokenizer.json")
SCALE_TEMP = 1.4
TOOL_TEMP = 1.4


def prompt(question, encode):
    tail, positions = [], []
    for task, labels in PRE:
        tail.extend([102400, *encode(task), 102401, *encode("-: options")])
        for label in labels:
            positions.append(len(tail))
            tail.extend([102401, *encode(label)])
    ids = [6, *encode("ユーザーの依頼\n" + question[:1600])[:510-len(tail)]]
    return ids + tail + [4], [len(ids) + p for p in positions]


def _softmax(values, temp):
    peak = max(values)
    exps = [math.exp((v - peak) / temp) for v in values]
    total = sum(exps)
    return [e / total for e in exps]


def _safe_positive_float(raw, default):
    if raw is None or isinstance(raw, bool):
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(val) or val <= 0:
        return default
    return val


def _safe_conf_threshold(raw, default=0.75):
    if raw is None or isinstance(raw, bool):
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
        return default
    return val


def assess_scores(scores, scale_temp=SCALE_TEMP, tool_temp=TOOL_TEMP):
    scale_temp = _safe_positive_float(scale_temp, SCALE_TEMP)
    tool_temp = _safe_positive_float(tool_temp, TOOL_TEMP)
    """Return `(is_multi_step, confidence, detail)` from 6 JevLite logits."""
    if len(scores) != 6 or not all(map(math.isfinite, scores)):
        return False, 0.0, {}
    p_scale = _softmax(scores[:4], scale_temp)
    p_tool = _softmax(scores[4:6], tool_temp)
    p_multi = p_scale[2] + p_scale[3]
    p_need_tool = p_tool[1]
    is_multi = (p_need_tool > 0.5) and (p_multi > 0.5)
    conf_scale = abs(2.0 * p_multi - 1.0)
    conf_tool = abs(2.0 * p_need_tool - 1.0)
    confidence = min(conf_scale, conf_tool)
    return is_multi, confidence, {
        "p_scale": p_scale,
        "p_multi": p_multi,
        "p_need_tool": p_need_tool,
        "conf_scale": conf_scale,
        "conf_tool": conf_tool,
    }


def multi_step(scores):
    """Prefer the batch only when both tool use and 4+ calls are more likely."""
    is_multi, _conf, _detail = assess_scores(scores)
    return is_multi


def llm_multi_step_vote(question, vote):
    """1-token typed decision on Slot 1 (zero Slot-0 KV eviction, ~0.35-0.68s on Qwen4-35B-A3B).

    Passes exact `/completion` fields (`prompt`, `n_predict=1`, `grammar="root ::= [01]"`)
    compatible with `gateway.muse_vote(..., dual_slot=True)` which pins `id_slot=1`.
    Returns `True`, `False`, or `None` on failure/timeout/invalid response.
    """
    q = (question or "").strip()[:1200]
    if not q or vote is None:
        return None
    prompt_str = (
        "<|im_start|>system\n"
        "あなたはコーディングエージェントの事前判定器です。"
        "依頼が「ツール実行を必要とし、かつ4回以上の複数ファイル調査・編集・テスト工程が見込まれるか」を判定してください。"
        "該当するなら 1、会話のみ・知識質問のみ・単発のファイル読み取りや1〜3回の軽いコマンド確認のみなら 0 とだけ1文字で答えてください。"
        "<|im_end|>\n"
        f"<|im_start|>user\n依頼:\n{q}\n\n判定(0または1のみ):<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n"
    )
    try:
        raw = vote(dict(
            prompt=prompt_str,
            n_predict=1,
            temperature=0.0,
            seed=7,
            grammar="root ::= [01]",
        ))
    except Exception:
        return None
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        if raw == 1:
            return True
        if raw == 0:
            return False
        return None
    token = str(raw).strip()
    if token == "1":
        return True
    if token == "0":
        return False
    return None


class Jev:
    def __init__(self, root, lock, vote=None, mode=None, conf_threshold=None, available_slots=None):
        self.vote = vote
        default_mode = "hybrid" if vote is not None else "jev"
        requested = (mode or os.environ.get("MIO_DECISION_MODE", default_mode)).strip().lower()
        self.mode = requested if requested in ("jev", "hybrid", "qwen4") else default_mode
        self.required_slots = 2 if (self.mode in ("qwen4", "hybrid") and self.vote is not None) else 1
        if available_slots is None and os.environ.get("MIO_SLOTS"):
            raw_slots = os.environ["MIO_SLOTS"].strip()
            if raw_slots.isascii() and raw_slots.isdigit():
                try:
                    parsed_slots = int(raw_slots)
                    available_slots = parsed_slots if parsed_slots >= 1 else 1
                except ValueError:
                    available_slots = 1
            else:
                available_slots = 1
        elif available_slots is not None:
            if type(available_slots) is not int or available_slots < 1:
                available_slots = 1
        self.available_slots = available_slots
        self.slot_shortage = bool(available_slots is not None and available_slots < self.required_slots)
        raw_conf = conf_threshold if conf_threshold is not None else os.environ.get("MIO_DECISION_CONF")
        self.conf_threshold = _safe_conf_threshold(raw_conf, 0.75)
        self.scale_temp = _safe_positive_float(os.environ.get("MIO_JEV_SCALE_TEMP"), SCALE_TEMP)
        self.tool_temp = _safe_positive_float(os.environ.get("MIO_JEV_TOOL_TEMP"), TOOL_TEMP)
        self._cache = OrderedDict()
        self._cache_lock = threading.Lock()
        self.busy = threading.Lock()
        self.torch = None
        self.model = None
        self.tokenizer = None
        self.last_meta = None

        if self.mode != "qwen4":
            import torch
            from tokenizers import Tokenizer
            from plan import Plan
            expected = json.loads(lock.read_bytes())
            for name in FILES:
                with (root / name).open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != expected[name]:
                        raise ValueError("JevLite checkpoint mismatch")
            self.torch = torch
            self.model = Plan(root / "converted", "jev", "cpu")
            self.tokenizer = Tokenizer.from_file(str(root / FILES[2]))

    def verify_slots(self, available_slots):
        """Return True iff `available_slots` is an integer satisfying `self.required_slots`."""
        return type(available_slots) is int and available_slots >= self.required_slots

    def _cache_get(self, key):
        with self._cache_lock:
            val = self._cache.get(key)
            if val is not None:
                self._cache.move_to_end(key)
            return val

    def _cache_put(self, key, value):
        with self._cache_lock:
            self._cache[key] = value
            if len(self._cache) > 128:
                self._cache.popitem(last=False)

    def _score_jev(self, question):
        torch = self.torch
        ids, positions = prompt(question, lambda s: self.tokenizer.encode(s, add_special_tokens=False).ids)
        with torch.inference_mode():
            x = torch.tensor([ids + [3] * (512 - len(ids))], dtype=torch.int32)
            mask = (torch.arange(512)[None] < len(ids)).int()
            logits = self.model(input_ids=x, attention_mask=mask)["token_logits"]
            return logits.flatten()[positions].float().tolist()

    def decide_with_meta(self, question):
        """Return decision + execution metadata so callers/benchmarks separate vote failures & fallbacks from clean answers."""
        key = (question or "")[:1600]
        cached = self._cache_get(key)
        if cached is not None:
            meta = {"result": cached, "status": "cache_hit", "effective_mode": self.mode, "used_slot1": False}
            self.last_meta = meta
            return meta

        if self.mode == "qwen4":
            if self.slot_shortage:
                meta = {"result": False, "status": "slot_shortage", "effective_mode": "qwen4_slot_shortage", "used_slot1": False, "slot_shortage": True}
                self.last_meta = meta
                return meta
            verdict = llm_multi_step_vote(question, self.vote)
            if verdict is None:
                meta = {"result": False, "status": "vote_failed", "effective_mode": "qwen4", "used_slot1": True}
                self.last_meta = meta
                return meta
            self._cache_put(key, verdict)
            meta = {"result": verdict, "status": "ok", "effective_mode": "qwen4", "used_slot1": True}
            self.last_meta = meta
            return meta

        if not self.busy.acquire(blocking=False):
            if self.mode == "hybrid" and self.vote is not None:
                if self.slot_shortage:
                    meta = {"result": False, "status": "slot_shortage", "effective_mode": "hybrid_busy_slot_shortage", "used_slot1": False, "slot_shortage": True}
                    self.last_meta = meta
                    return meta
                verdict = llm_multi_step_vote(question, self.vote)
                if verdict is not None:
                    self._cache_put(key, verdict)
                    meta = {"result": verdict, "status": "ok", "effective_mode": "hybrid_busy_qwen4", "used_slot1": True}
                    self.last_meta = meta
                    return meta
                meta = {"result": False, "status": "vote_failed", "effective_mode": "hybrid_busy_qwen4", "used_slot1": True}
                self.last_meta = meta
                return meta
            meta = {"result": False, "status": "busy_fallback", "effective_mode": self.mode, "used_slot1": False}
            self.last_meta = meta
            return meta

        try:
            scores = self._score_jev(question)
            is_multi, conf, _detail = assess_scores(scores, self.scale_temp, self.tool_temp)
            if self.mode == "hybrid" and self.vote is not None and conf < self.conf_threshold:
                if self.slot_shortage:
                    meta = {"result": is_multi, "status": "slot_shortage_fallback", "effective_mode": "hybrid_jev_slot_shortage", "used_slot1": False, "slot_shortage": True}
                    self.last_meta = meta
                    return meta
                verdict = llm_multi_step_vote(question, self.vote)
                if verdict is None:
                    # Escalation failed/timed out: do not poison LRU cache and mark status as fallback.
                    meta = {"result": is_multi, "status": "fallback", "effective_mode": "hybrid_jev_fallback", "used_slot1": True}
                    self.last_meta = meta
                    return meta
                self._cache_put(key, verdict)
                meta = {"result": verdict, "status": "ok", "effective_mode": "hybrid_qwen4", "used_slot1": True}
                self.last_meta = meta
                return meta
            self._cache_put(key, is_multi)
            meta = {"result": is_multi, "status": "ok", "effective_mode": "hybrid_jev" if self.mode == "hybrid" else "jev", "used_slot1": False}
            self.last_meta = meta
            return meta
        except (RuntimeError, ValueError, IndexError, KeyError, TypeError, OSError):
            if self.mode == "hybrid" and self.vote is not None:
                if self.slot_shortage:
                    meta = {"result": False, "status": "slot_shortage", "effective_mode": "hybrid_err_slot_shortage", "used_slot1": False, "slot_shortage": True}
                    self.last_meta = meta
                    return meta
                verdict = llm_multi_step_vote(question, self.vote)
                if verdict is not None:
                    self._cache_put(key, verdict)
                    meta = {"result": verdict, "status": "ok", "effective_mode": "hybrid_err_qwen4", "used_slot1": True}
                    self.last_meta = meta
                    return meta
                meta = {"result": False, "status": "vote_failed", "effective_mode": "hybrid_err_qwen4", "used_slot1": True}
                self.last_meta = meta
                return meta
            meta = {"result": False, "status": "fallback", "effective_mode": self.mode, "used_slot1": False}
            self.last_meta = meta
            return meta
        finally:
            self.busy.release()

    def __call__(self, question):
        return self.decide_with_meta(question)["result"]
