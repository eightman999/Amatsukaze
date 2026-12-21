"""Rank only texts supplied in this request. Never treat tool output as a user fact."""
import hashlib
import json
from pathlib import Path
import subprocess


class Swarm:
    def __init__(self, home, lock):
        import torch
        from encoders import weights, swarm
        self.torch = torch
        self.encode = swarm
        torch.set_num_threads(1)
        name = "models/minidora.safetensors"
        path = Path(home) / name
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != json.loads(lock.read_text())[name]:
                raise ValueError("MiniDora checkpoint mismatch")
        self.weights = weights(path, "cpu")
        self.rank("warmup", ["warmup"])

    def rank(self, query, texts):
        with self.torch.inference_mode():
            # Three peer views (local, sequence, structure) plus their consensus.
            q = self.encode(self.weights, query)
            scores = []
            for text in texts:
                matrix = self.encode(self.weights, text)
                scores.append(float((q * matrix).sum(-1).mean()))
            return sorted(range(len(scores)), key=lambda i: (scores[i], i), reverse=True)


def history_order(query, earlier, rank, selector):
    """Use Mugen to shortlist older user turns. Never split message/tool chains."""
    texts = [rows[0]["content"] for rows in earlier]
    if selector is None or len(texts) <= 32:
        return rank(query, texts)
    # Local, disposable pages. Never pass assistant, tool or system messages.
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
    # Include recent alternatives even when the user changes terminology.
    pool = sorted(set(order[:16]).union(range(len(texts)-8, len(texts))))
    ranked = rank(query, [texts[i] for i in pool])
    return [pool[i] for i in ranked] + [i for i in order if i not in pool]


def select(messages, rank, selector=None):
    """Keep system instructions, the active turn and tool chains intact.

    Reserve recent exchanges, then fill the remaining history budget with
    MiniDora's nearest complete turns, in their original order.
    """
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
    # Client instructions can also be interleaved with older turns.
    history = [m for i, row in enumerate(earlier) for m in row
               if i in keep or m["role"] == "system"]
    return messages[:starts[0]] + history + [m for row in recent for m in row]
