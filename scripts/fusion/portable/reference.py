"""Record synthetic, non-personal control pairs from the pinned Mac worker."""
import json
import subprocess
import sys
from pathlib import Path


def controls():
    yield dict(op="clean", text="　ＡＢＣ  １２３\tｶﾀｶﾅ\n")
    for ids in ([1, 8, 99, 256], [1, 10, 25, 18, 781, 4200]):
        yield dict(op="chat", ids=ids, cpu=False)
    for length in (16, 180, 512):
        ids = [6] + [32 + i % 100 for i in range(length - 1)]
        positions = [4, length // 2, length - 1]
        for i in positions:
            ids[i] = 102401
        yield dict(op="decide", ids=ids, positions=positions)
    yield dict(op="embed", text="本棚のラベルは薄明色です。", role="query",
               focus="本棚", sym="本棚のラベル")
    yield dict(op="verify", ids=[1, 211, 82, 3, 8, 22, 2])
    for erase in (False, True):
        yield dict(op="gate", rank=[2, 0, 1], erase=erase)


def record(executable, home, checkpoint, compiled, destination):
    cmd = [executable, home, checkpoint, "ml", compiled]
    pairs = []
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            ready = json.loads(proc.stdout.readline())
            if not ready["ready"] or not ready["coreml"]:
                raise RuntimeError("Core ML required")
            for request in controls():
                print(json.dumps(request), file=proc.stdin, flush=True)
                answer = json.loads(proc.stdout.readline())
                if "error" in answer:
                    raise RuntimeError("reference failed")
                pairs.append([request, answer])
        finally:
            proc.terminate()
    with destination.open("x") as file:
        json.dump(pairs, file, allow_nan=False)


if __name__ == "__main__":
    record(*(Path(p).resolve() for p in sys.argv[1:]))
