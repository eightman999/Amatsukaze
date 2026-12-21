"""Isolated CPU checks for the pinned Mugen and FLEx builds. No resident API."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gateway


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def request(sock, body=None):
    conn = gateway.Local("localhost", timeout=60)
    conn.path = str(sock)
    try:
        conn.request("GET" if body is None else "POST", "/health" if body is None else gateway.CHAT,
                     None if body is None else gateway.dump(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"isolated server HTTP {response.status}")
        return json.loads(response.read(2 * 1024 * 1024))
    finally:
        conn.close()


@contextmanager
def isolated_server(binary, model, folder, log):
    # No shared weights, slots, history, client options or TCP listener.
    sock = folder / "flex.sock"
    cmd = [str(binary), "-m", str(model), "--host", str(sock), "--offline", "--no-webui",
           "--no-warmup", "--no-slots", "--load-mode", "none", "--jinja", "--cache-ram", "0",
           "-ngl", "0", "-np", "1", "-t", "4", "-c", "2048", "--no-context-shift"]
    env = {"HOME": str(folder), "PATH": os.defpath, "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1"}
    process = subprocess.Popen(cmd, cwd=folder, stdin=subprocess.DEVNULL, stdout=log, stderr=log, env=env)
    try:
        deadline = time.monotonic() + 120
        while process.poll() is None and time.monotonic() < deadline:
            try:
                if request(sock).get("status") == "ok":
                    break
            except (OSError, RuntimeError):
                pass
            time.sleep(0.1)
        else:
            raise RuntimeError("isolated server did not become ready")
        yield sock
    finally:
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def attempts():
    """Controlled failure fixture. The gateway never imports these options."""
    messages = [dict(role="user", content="Complete def twice(x): in Python. Output a single return statement.")]
    base = dict(model="fixture", messages=messages, temperature=0, max_tokens=12, cache_prompt=False,
                logprobs=True, top_logprobs=3, chat_template_kwargs={"enable_thinking": False})
    wss = dict(wss_scale=0.04, wss_seed=241)
    # The negative history is local to this one retry. No tool outputs are replayed.
    negative = messages + [dict(role="assistant", content="return x + 1"),
                           dict(role="user", content="Test failed for twice(3). Fix it.")]
    flex = dict(flex_lambda=0.4, flex_alpha=0.01, flex_neg_messages=negative)
    for opts in ({}, wss, {}, flex, {**wss, **flex}, {}):
        yield dict(base, **opts)


def signature(response):
    choice = response["choices"][0]
    if choice["message"].get("tool_calls") or choice["finish_reason"] not in ("stop", "length"):
        raise ValueError("unexpected tool call or finish reason")
    trace = choice["logprobs"]["content"]
    if not trace or not all(math.isfinite(row["logprob"]) for row in trace):
        raise ValueError("missing or invalid token probabilities")
    return tuple((row["token"], round(row["logprob"], 5)) for row in trace)


def verify(signatures, log):
    base, wss, reset, flex, both, restored = signatures
    if not base or reset != base or restored != base:
        raise ValueError("clean request changed after reset")
    if len({base, wss, flex, both}) != 4:
        raise ValueError("expected four distinguishable decoding traces")
    updates = re.findall(rb"norm-wss: updated ([1-9]\d*) norm tensors \(scale=(\d+\.\d+)", log)
    if (len(updates) != 4 or len({n for n, _ in updates}) != 1
            or [float(s) for _, s in updates] != [0.04, 0, 0.04, 0]
            or len(re.findall(rb"flex: prefilled [1-9]\d* neg tokens", log)) != 2
            or b"disabling flex" in log or b"flex: failed" in log):
        raise ValueError("missing WSS activation/reset or FLEx companion sequence")
    return int(updates[0][0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lab", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--mode", choices=("kv", "flex", "both"), default="both")
    parser.add_argument("--cpu-backend", type=Path, help="Explicit CPU backend for a dynamic llama.cpp KV probe")
    args = parser.parse_args()
    lab, model = args.lab.resolve(strict=True), args.model.resolve(strict=True)
    os.umask(0o077)
    before = digest(model)
    # A short pathname also fits macOS sockaddr_un.
    with tempfile.TemporaryDirectory(prefix="mio-native-", dir="/tmp") as name:
        folder = Path(name)
        if args.mode != "flex":
            cmd = [lab / "kv-roundtrip", model, folder / "page", before]
            if args.cpu_backend:
                cmd.append(args.cpu_backend.resolve(strict=True))
            subprocess.run(cmd, check=True, cwd=folder, timeout=600)
        if args.mode != "kv":
            with tempfile.TemporaryFile(dir=folder) as log:
                with isolated_server(lab / "build/bin/llama-server", model, folder, log) as sock:
                    traces = [signature(request(sock, body)) for body in attempts()]
                log.seek(0)
                norms = verify(traces, log.read())
            if digest(model) != before:
                raise ValueError("model file changed")
            print(f"PASS WSS/FLEx distinct traces, norms={norms}, two clean resets, GGUF unchanged")


if __name__ == "__main__":
    main()
