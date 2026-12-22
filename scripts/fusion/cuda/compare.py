"""Replay non-private Mac worker JSONL control pairs against the CUDA worker."""
import base64
import json
from pathlib import Path
import sys
import numpy as np
import torch
from worker import Worker


def vector(r, key):
    return np.frombuffer(base64.b64decode(r[key]), dtype="<f4")


@torch.inference_mode()
def run(folder, file):
    torch.set_num_threads(1)
    worker = Worker(folder)
    for req, expected in json.loads(file.read_text()):
        result = worker.handle(req)
        op = req["op"]
        if op == "chat":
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
    print("peak allocated", torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
