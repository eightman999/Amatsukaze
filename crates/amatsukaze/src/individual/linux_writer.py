"""Private JSONL bridge to one pinned CPU llama.cpp worker, never a TCP service."""
import ctypes
import hashlib
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time


class Local(http.client.HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def request(path, endpoint, payload=None):
    client = Local("localhost", timeout=65)
    client.path = str(path)
    try:
        if payload is None:
            client.request("GET", endpoint)
        else:
            client.request("POST", endpoint, json.dumps(payload), {"Content-Type": "application/json"})
        result = client.getresponse()
        if result.status != 200:
            raise OSError("worker unavailable")
        return json.loads(result.read(262144))
    finally:
        client.close()


def checked(file, digest):
    with file.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError("unrecognized local writer")


def reply(path, row):
    limit = min(row["limit"], 480)
    start = time.monotonic()
    result = request(path, "/completion", {
        "prompt": row["prompt"], "n_predict": limit, "stream": False,
        "temperature": 0, "seed": 7, "cache_prompt": False,
    })
    if result.get("truncated") or result["stop_type"] not in ("eos", "limit"):
        raise ValueError("incomplete draft")
    timing = result["timings"]
    return dict(answer=result["content"], stop="length" if result["stop_type"] == "limit" else "eos",
                tokens=result["tokens_predicted"], prompt_tokens=result["tokens_evaluated"],
                elapsed_ms=int(1000 * (time.monotonic() - start)),
                ttft_ms=int(timing["prompt_ms"] + timing["predicted_per_token_ms"]))


def main(model, binary):
    checked(model, "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5")
    checked(binary, "d45a47b24d10ce26808e3251bb7cff0b6dae4270e5c47ec885e6fca09f715010")
    os.umask(0o077)
    parent = os.getpid()

    def on_death():
        if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != parent:
            os._exit(1)

    with tempfile.TemporaryDirectory(prefix="mio-draft-") as tmp:
        path = Path(tmp) / "llama.sock"
        cmd = [str(binary), "-m", str(model), "--host", str(path), "--offline", "--no-webui",
               "--no-slots", "--no-cache-prompt", "--no-warmup", "-ngl", "0", "-c", "8192",
               "-t", "4", "-np", "1", "--cache-ram", "0"]
        with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, preexec_fn=on_death,
                              env={"PATH": "/usr/bin:/bin", "HOME": tmp,
                                   "CUDA_VISIBLE_DEVICES": ""}) as child:
            try:
                for _ in range(300):
                    if child.poll() is not None:
                        raise RuntimeError("worker exited")
                    try:
                        if request(path, "/health").get("status") == "ok":
                            break
                    except OSError:
                        time.sleep(.1)
                else:
                    raise RuntimeError("worker not ready")
                print(json.dumps(dict(ready=True, backend="llama-cxx")), flush=True)
                for line in sys.stdin.buffer:
                    try:
                        value = reply(path, json.loads(line))
                    except Exception:
                        value = {"error": "draft failed"}
                    print(json.dumps(value), flush=True)
            finally:
                child.terminate()
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    child.kill()


if __name__ == "__main__":
    main(*(Path(p).resolve(strict=True) for p in sys.argv[1:]))
