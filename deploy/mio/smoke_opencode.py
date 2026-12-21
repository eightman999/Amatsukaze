"""Explicit live smoke check with a throwaway fixture, using the configured Mac client."""
import json
import os
from pathlib import Path
import secrets
import subprocess
import tempfile
import time


def run(directory, prompt):
    # Leave permission decisions to the client's normal policy.
    started = time.monotonic()
    process = subprocess.run(
        ["opencode", "run", "--archived", "--format", "json", "-m", "amatsukaze/mio",
         "--title", "Mio local tool check", prompt],
        cwd=directory, stdin=subprocess.DEVNULL, capture_output=True, timeout=1200,
    )
    events = [json.loads(line) for line in process.stdout.splitlines() if line.startswith(b"{")]
    if process.returncode or any(e["type"] == "error" for e in events):
        raise RuntimeError("OpenCode failed. Check the tunnel, model and tool permissions.")
    calls = [e["part"] for e in events if e["type"] == "tool_use"]
    answers = [e["part"]["text"].strip() for e in events if e["type"] == "text"]
    if not calls or not answers or any(c["state"]["status"] != "completed" for c in calls):
        raise RuntimeError("Expected completed tools and a final answer")
    return calls, answers[-1], time.monotonic() - started


def test_read(directory):
    marker = "MIO-" + secrets.token_hex(5).upper()
    fixture = directory / "check-mio.txt"
    fixture.write_text(marker + "\n", encoding="utf-8")
    calls, answer, seconds = run(directory, "必ずreadツールを呼び出して、作業ディレクトリの check-mio.txt の内容を読んでください。"
                                           "回答はファイルの中の識別子だけにしてください。")
    if not any(c["tool"] == "read" and marker in c["state"]["output"] for c in calls) or answer != marker:
        raise RuntimeError("Missing read result or incorrect random identifier")
    print(f"PASS read ({seconds:.1f}s)", flush=True)


def test_swarm(directory):
    calls, answer, seconds = run(directory, "必ずmio-swarmのminidora_rankツールを呼んでください。queryは「記憶の検索」、"
                                           "candidatesは「土曜日の予定」「記憶の検索」「箱の色」の3件をこの順番で渡し、"
                                           "返されたindicesの先頭番号だけ答えてください。")
    for call in calls:
        state = call["state"]
        # OpenCode 2 may discover and invoke the MCP tool through execute.
        target = call["tool"] + state["input"].get("code", "")
        if "minidora_rank" not in target:
            continue
        result = json.loads(state["output"])
        indices = result.get("indices", [])
        if sorted(indices) == [0, 1, 2] and indices[0] == 1 and answer == "1":
            print(f"PASS minidora_rank ({seconds:.1f}s)", flush=True)
            return
    raise RuntimeError("Missing MiniDora result or incorrect top index")


if __name__ == "__main__":
    os.umask(0o077)
    with tempfile.TemporaryDirectory() as folder:
        test_read(Path(folder))
        test_swarm(Path(folder))
