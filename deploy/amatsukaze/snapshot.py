"""Export only the continuity and delivery state. Pipe stdout to a private tar receiver."""
import hashlib
import io
import json
import os
import sqlite3
import sys
import tarfile
import tempfile
from pathlib import Path


BASE = Path("/srv/kamimusuhi")
CONFIG = BASE / "config"
SETTINGS = json.loads((CONFIG / "resident.json").read_text())
ROOT = Path(SETTINGS["dialogue"]["dir"])
STATE = BASE / "current_state"


def put(name, data):
    row = tarfile.TarInfo(name)
    row.size = len(data)
    row.mode = 0o600
    tar.addfile(row, io.BytesIO(data))


def regular(file):
    if file.is_symlink() or not file.is_file():
        raise RuntimeError("snapshot input is not a regular file")
    return file.read_bytes()


def archive_db(source, target):
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "snapshot.sqlite"
        src = sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)
        db = sqlite3.connect(file)
        src.backup(db)
        src.close()
        if db.execute("pragma integrity_check").fetchall() != [("ok",)]:
            raise RuntimeError("integrity check")
        if db.execute("pragma foreign_key_check").fetchone():
            raise RuntimeError("foreign key check")
        audit = {}
        if target.startswith("individual/"):
            for table in ("individuals", "continuity_heads", "canonical_commits", "evidence_records",
                          "state_records", "sessions", "turns"):
                audit[table] = db.execute("select count(*) from " + table).fetchone()[0]
            if audit["individuals"] != 1:
                raise RuntimeError("not a single individual")
            mid, root = db.execute("select individual_id,root_commit_id from individuals").fetchone()
            binding = json.loads(regular(ROOT / "identity-manifest.json"))["binding"]
            if (mid, root) != (binding["individual_id"], binding["root_commit_id"]):
                raise RuntimeError("lineage mismatch")
        db.close()
        contents = regular(file)
        audit["sha256"] = hashlib.sha256(contents).hexdigest()
        put(target, contents)
        return audit


def snapshot():
    audit = archive_db(ROOT / "kamimusuhi.sqlite", "individual/kamimusuhi.sqlite")
    put("individual/source-node.json", json.dumps(json.loads(regular(ROOT / "runtime.json"))["node_id"]).encode())
    for name in ("genome.json", "identity-manifest.json", "self_notes.jsonl", "idle-cognition.json"):
        if (ROOT / name).exists():
            data = regular(ROOT / name)
            put("individual/" + name, data)
            if name == "self_notes.jsonl":
                audit["notes"] = len(data.splitlines())
                audit["notes_sha256"] = hashlib.sha256(data).hexdigest()
    for folder in ("memory-writeback", "social-proposals"):
        for path in sorted((ROOT / folder).glob("*.json")):
            put("individual/" + folder + "/" + path.name, regular(path))
    for name in ("social.json", "routing-cost-ledger.json"):
        put("resident/current_state/" + name, regular(STATE / name))
    for name in ("provider-capacity.sqlite", "usage.sqlite"):
        archive_db(STATE / name, "resident/current_state/" + name)
    delivery = Path.home() / ".local/state/kamimusuhi-discord"
    for name in ("notices.json", "social_gateway.json"):
        data = regular(delivery / name)
        if name == "social_gateway.json":
            state = json.loads(data)
            audit["pending"] = sum(len(state[k]) for k in ("pending_inbound", "pending_verifications"))
        put("discord/" + name, data)
    put("audit.json", json.dumps(audit, sort_keys=True).encode())


def config(dest):
    if not dest.is_absolute():
        raise ValueError("absolute destination required")
    cfg = {k: SETTINGS[k] for k in ("node", "routing", "tiers", "social", "dialogue")}
    cfg["node"]["listen"] = "127.0.0.1:17860"
    cfg["paths"] = {"root": str(dest / "resident")}
    cfg["dialogue"].update(dir=str(dest / "individual"),
                           runtime_binary=str(dest / "bin/amatsukaze-api"), privacy="local-only")
    cfg["routing"]["log_conversations"] = False
    put("config/resident.json", json.dumps(cfg).encode())
    keys = {row["auth_env"] for row in cfg["tiers"]}
    selected = {line.split(b"=", 1)[0].decode(): line for line in regular(CONFIG / "secrets.env").splitlines()
                if line.split(b"=", 1)[0].decode() in keys}
    if set(selected) != keys:
        raise RuntimeError("missing provider references")
    put("config/providers.env", b"\n".join(selected.values()) + b"\n")
    for name in ("slack.env", "discord.env", "cf_tunnel.env"):
        put("config/" + name, regular(CONFIG / name))


if __name__ == "__main__":
    os.umask(0o077)
    if sys.stdout.isatty():
        raise SystemExit("private pipe required")
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz") as tar:
        if sys.argv[1] == "snapshot":
            snapshot()
        elif sys.argv[1] == "config":
            config(Path(sys.argv[2]))
        else:
            raise ValueError("unknown action")
