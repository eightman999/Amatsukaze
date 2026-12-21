"""Replay non-private Mac worker JSONL control pairs against the portable worker."""
import base64
import json
from pathlib import Path
import sys
import numpy as np
import torch
from worker import Worker
from protocol import select_device
from reference import controls


def vector(r, key):
    return np.frombuffer(base64.b64decode(r[key]), dtype="<f4")


@torch.inference_mode()
def run(folder, checkpoint, file, requested):
    torch.set_num_threads(1)
    pairs = json.loads(file.read_text(encoding="utf-8"))
    if [row[0] for row in pairs] != list(controls()):
        raise ValueError("expected the complete pinned ten-case control set")
    device = select_device(requested, requested != "cpu" and torch.cuda.is_available())
    worker = Worker(folder, checkpoint, device)
    for req, expected in pairs:
        result = worker.handle(req)
        op = req["op"]
        if op == "clean":
            assert expected == result == {"text": "ABC 123 カタカナ"}
        elif op == "chat":
            x, y = [vector(r, "scores") for r in (expected, result)]
            print(op, "top1", x.argmax(), y.argmax(), "max_abs", abs(x - y).max())
            assert x.argmax() == y.argmax()
        elif op == "decide":
            diff = abs(np.array(expected["logits"]) - np.array(result["logits"])).max()
            print(op, len(req["ids"]), "max_abs", diff)
            assert diff < .05
        elif op == "embed":
            for key in expected:
                x, y = [vector(r, key) for r in (expected, result)]
                score = x @ y / (np.linalg.norm(x) * np.linalg.norm(y))
                print(op, key, "cosine", score)
                assert score > .999
        elif op == "verify":
            diff = abs(expected["logit"] - result["logit"])
            print(op, "max_abs", diff)
            assert diff < .01
        elif op == "gate":
            print(op, req["erase"], result["slot"])
            assert expected == result
    if device == "cuda":
        print("peak allocated", torch.cuda.max_memory_allocated())
    print("PASS", device, len(pairs))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("control checks require Python assertions")
    run(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
