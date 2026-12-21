"""Exercise a rejected numeric answer in an isolated OpenCode 2.6.4 profile."""
import json
import os
from pathlib import Path
import secrets
import subprocess
import tempfile
import time


def probe(root):
    work = root / "work"
    work.mkdir()
    env = dict(os.environ, XDG_DATA_HOME=str(root / "data"), XDG_STATE_HOME=str(root / "state"))

    def cli(*args):
        p = subprocess.run(["opencode", *args], cwd=work, env=env, capture_output=True,
                           stdin=subprocess.DEVNULL, timeout=600)
        if p.returncode:
            raise RuntimeError("OpenCode failed")
        return p.stdout

    def answer(*args):
        start = time.monotonic()
        raw = cli("run", "--standalone", "--archived", "--thinking", "--format", "json",
                  "-m", "amatsukaze/mio", *args)
        events = [json.loads(line) for line in raw.splitlines() if line.startswith(b"{")]
        text = "".join(e["part"]["text"] for e in events if e["type"] == "text").strip()
        status = " ".join(e["part"]["text"] for e in events if e["type"] == "reasoning")
        if (not text or "回答審査" not in status
                or any(e["type"] in ("error", "tool_use") for e in events)):
            raise RuntimeError("expected reviewed plain text")
        print(f"reviewed in {time.monotonic()-start:.2f}s", flush=True)
        return events[0]["sessionID"], text, status

    # Only export the new synthetic session in this temporary data directory.
    sid, _, _ = answer("--title", "Mio retry fixture", "9と6を足した答えを半角数字だけで答えて。")
    sample = json.loads(cli("session", "export", "--standalone", sid))
    messages = sample["messages"]
    if [m["type"] for m in messages] != ["user", "assistant", "idle"]:
        raise RuntimeError("unexpected session format")
    for obj in [sample["info"], *messages]:
        obj["id"] = obj["id"][:-14] + secrets.token_hex(7)
    messages[1]["content"] = [{"type": "text", "text": "14"}]
    fixture = root / "correction.json"
    fixture.write_text(json.dumps(sample), encoding="utf-8")
    cli("session", "import", "--standalone", str(fixture))
    _, result, status = answer("-s", sample["info"]["id"], "前の回答を見直して。")
    if result != "15" or "FLEx" not in status:
        raise RuntimeError("expected a corrected result and explicit FLEx progress")
    print("PASS corrected 14 to 15 without tools")


if __name__ == "__main__":
    os.umask(0o077)
    with tempfile.TemporaryDirectory(prefix="mio-retry-") as directory:
        probe(Path(directory))
