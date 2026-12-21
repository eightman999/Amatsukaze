"""One local CPU or CUDA worker, one local JSONL pipe. No network or persistent chat state."""
import base64
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from encoders import Miidu, reference, swarm, verify, weights
from plan import Plan
from protocol import clean, select_device


def gate(policy, ranks, erase):
    if not 1 <= len(ranks) <= 8 or sorted(ranks) != list(range(len(ranks))):
        raise ValueError("bad rank")
    mem, read = [None] * 4, [None] * 4
    writes, present, recalled = 0, False, False
    for t in range(28):
        if erase and t == 24:
            mem, read = [None] * 4, [None] * 4
        x = [0.] * 283

        def event(offset, k, v):
            x[offset + 1] = x[offset + 4 + k] = x[offset + 20 + v] = 1.
        if t < len(ranks):
            event(0, t, ranks[t])
        elif t == 24:
            x[3] = x[4] = 1.
        else:
            x[0] = 1.
        if t > 24:
            x[36] = x[37] = 1.
            x[53] = (27 - t) / 4
        for i in range(4):
            if mem[i]:
                k, _, clock = mem[i]
                b = 54 + 18 * i
                x[b] = x[b + 1 + k] = 1.
                x[b + 17] = (t - clock) / 128
            if read[i]:
                k, v, _ = read[i]
                event(126 + 36 * i, k, v)
                if t > 24 and k == 0:
                    x[274 + v] = x[270 + i] = 1.
        x[282] = t / 128
        out = policy(obs=torch.tensor([x], dtype=policy.half_dtype, device=policy.device))
        action = out["act_logits"].argmax().item()
        if t == 24:
            read = [None] * 4
            present = any(row and row[0] == 0 for row in mem)
        if action == 1 and t < len(ranks):
            mem[writes % 4] = t, ranks[t], writes + 1
            writes += 1
        elif action == 2:
            read = mem.copy()
            recalled |= t >= 24
        elif action == 3 and t >= 24:
            value = out["ans_logits"].argmax().item()
            return value if present and recalled and value == ranks[0] else -1
    return -1


def encode(x):
    return base64.b64encode(x.float().cpu().contiguous().numpy().tobytes()).decode("ascii")


class Worker:
    def __init__(self, home, checkpoint, device):
        self.device = device
        folder = home / "models"
        self.jev, self.r0, self.chat = (Plan(home / "converted", name, device)
                                        for name in ("jev", "r0", "chat"))
        self.miidu = Miidu(folder / "miidu", device)
        self.mini = weights(checkpoint, device)
        self.akebono = weights(folder / "akebono/model.safetensors", device)
        self.rerank = weights(folder / "reranker/model.safetensors", device)

    def handle(self, q):
        op = q["op"]
        if op == "gate":
            return {"slot": gate(self.r0, q["rank"], q["erase"])}
        if op == "clean":
            return {"text": clean(q["text"])}
        if op == "embed":
            text = q["text"]
            focus = q["focus"]
            m = self.miidu.encode(text, q["role"])
            a = swarm(self.mini, text)
            return {"miidu": encode(m), "swarm": encode(a),
                    "focused": encode(m if text == focus else self.miidu.encode(focus, q["role"])),
                    "consensus": encode(a if text == focus else swarm(self.mini, focus)),
                    "symmetric": encode(self.miidu.encode(q["sym"], "sym"))}
        ids = q["ids"]
        n = len(ids)
        vocab = {"decide": 102402, "chat": 8192, "verify": 102400}[op]
        if not 0 < n <= 512 or min(ids) < 0 or max(ids) >= vocab:
            raise ValueError("invalid token")
        if op == "decide":
            pos = q["positions"]
            if not all(0 <= i < n and ids[i] == 102401 for i in pos):
                raise ValueError("label")
            x = torch.tensor([ids + [3] * (512 - n)], dtype=torch.int32, device=self.device)
            mask = (torch.arange(512, device=self.device)[None] < n).int()
            logits = self.jev(input_ids=x, attention_mask=mask)["token_logits"]
            return {"logits": logits.flatten()[pos].float().tolist()}
        if op == "verify":
            return {"logit": verify(self.rerank, torch.tensor(ids, device=self.device))}
        if op == "chat":
            converted = n <= 128 and not q["cpu"]
            if converted:
                x = torch.tensor([ids + [0] * (128 - n)], dtype=torch.int32, device=self.device)
                sel = torch.zeros(1, 128, 1, device=self.device)
                sel[0, n - 1] = 1.
                logits = self.chat(ids=x, select=sel)["logits"]
            else:
                logits = reference(self.akebono, torch.tensor(ids, device=self.device))
            return {"scores": encode(logits), "converted": converted}
        raise ValueError("unknown op")


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    home, checkpoint, requested = sys.argv[1:]
    device = select_device(requested, requested != "cpu" and torch.cuda.is_available())
    worker = Worker(Path(home), Path(checkpoint), device)
    cuda = device == "cuda"
    if cuda:
        torch.cuda.synchronize()
    print(json.dumps({"ready": True, "reranker": True, "backend": device,
                      "device": torch.cuda.get_device_name() if cuda else "CPU",
                      "allocated": torch.cuda.memory_allocated() if cuda else 0}), flush=True)
    while line := sys.stdin.buffer.readline(65537):
        if len(line) > 65536 or not line.endswith(b"\n"):
            raise ValueError("invalid frame")
        try:
            reply = worker.handle(json.loads(line))
            print(json.dumps(reply, allow_nan=False), flush=True)
        except Exception as exc:
            print("model request failed", type(exc).__name__, file=sys.stderr)
            print('{"error":"inference"}', flush=True)


if __name__ == "__main__":
    main()
