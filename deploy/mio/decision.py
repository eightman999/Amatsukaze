"""Local JevLite-SWEChat preflight. Decisions are hints, never tool arguments."""
import hashlib
import json
import math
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


def prompt(question, encode):
    tail, positions = [], []
    for task, labels in PRE:
        tail.extend([102400, *encode(task), 102401, *encode("-: options")])
        for label in labels:
            positions.append(len(tail))
            tail.extend([102401, *encode(label)])
    ids = [6, *encode("ユーザーの依頼\n" + question[:1600])[:510-len(tail)]]
    return ids + tail + [4], [len(ids) + p for p in positions]


def multi_step(scores):
    """Prefer the batch only when both tool use and 4+ calls are more likely."""
    if len(scores) != 6 or not all(map(math.isfinite, scores)):
        return False
    peak = max(scores[:4])
    weights = [math.exp((v - peak) / 1.4) for v in scores[:4]]
    return scores[5] > scores[4] and sum(weights[2:]) > sum(weights[:2])


class Jev:
    def __init__(self, root, lock):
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
        self.busy = threading.Lock()

    def __call__(self, question):
        # No queue, request cache or GPU allocation. A busy scorer defers to Muse.
        if not self.busy.acquire(blocking=False):
            return False
        try:
            torch = self.torch
            ids, positions = prompt(question, lambda s: self.tokenizer.encode(s, add_special_tokens=False).ids)
            with torch.inference_mode():
                x = torch.tensor([ids + [3] * (512 - len(ids))], dtype=torch.int32)
                mask = (torch.arange(512)[None] < len(ids)).int()
                logits = self.model(input_ids=x, attention_mask=mask)["token_logits"]
                return multi_step(logits.flatten()[positions].float().tolist())
        except (RuntimeError, ValueError, IndexError, KeyError):
            return False
        finally:
            self.busy.release()
