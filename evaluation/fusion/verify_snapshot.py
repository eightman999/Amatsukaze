"""Offline verification of the archived Mac evaluation and an optional fresh run."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FROZEN = "7d860012a396d9a308e06486a24a323a5e8ef627"


def blob(path):
    return subprocess.check_output(
        ["git", "show", f"{FROZEN}:{path}"], cwd=ROOT
    )


def check_snapshot():
    manifest = (HERE / "freeze.sha256").read_bytes()
    if manifest != blob("evaluation/fusion/freeze.sha256"):
        raise SystemExit("freeze.sha256 differs from the archived manifest")
    entries = [line.split(maxsplit=1) for line in manifest.decode().splitlines()]
    for expected, path in entries:
        if hashlib.sha256(blob(path)).hexdigest() != expected:
            raise SystemExit(f"Archived checksum mismatch: {path}")
    print(f"Archived sources at {FROZEN}: {len(entries)} verified")

    saved = (HERE / "native-results.json").read_bytes()
    if saved != blob("evaluation/fusion/native-results.json"):
        raise SystemExit("Saved results differ from the archived run")
    return saved


def compare(saved, replay):
    if replay != saved:
        raise SystemExit("Replay differs from native-results.json (byte comparison)")
    results = json.loads(saved)
    head = hashlib.sha256((ROOT / "scripts/fusion/head.json").read_bytes()).hexdigest()
    for split in ("audit", "heldout", "blind", "external"):
        case = results[split]
        inputs = hashlib.sha256((HERE / f"{split}.tsv").read_bytes()).hexdigest()
        if inputs != case["set_sha256"] or head != case["head_sha256"]:
            raise SystemExit(f"Current input or head differs: {split}")
        before = case["arms"]["fusion"]["rows"]
        after = case["verified"]["rows"]
        fixed = lost = 0
        for x, y in zip(before, after, strict=True):
            if x["gold"] != y["gold"] or x["prediction"] != y["base"]:
                raise SystemExit(f"Misaligned predictions: {split}")
            was = x["prediction"] == x["gold"]
            now = y["prediction"] == y["gold"]
            fixed += int(now and not was)
            lost += int(was and not now)
        use = "method selection" if split == "audit" else "development"
        print(f"{split} ({use}): n={len(before)}, fixed={fixed}, lost={lost}")
    print("Replay matches the archived JSON byte for byte")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, help="stdout from a fresh --evaluate run")
    args = parser.parse_args()
    archived = check_snapshot()
    if args.replay:
        compare(archived, args.replay.read_bytes())
    else:
        print("Archive only. No fresh run checked.")
