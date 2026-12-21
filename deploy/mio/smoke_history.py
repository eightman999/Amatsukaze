"""Time optional Mugen + MiniDora ranking on synthetic turns. No server or user data."""
import argparse
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selector", type=Path, help="Absolute path to the local mugen-select binary")
    args = parser.parse_args()
    root = Path.home() / ".local/share/amatsukaze"
    sys.path.insert(0, str(root / "gateway"))
    import context
    import evidence
    selector = evidence.check_binary(args.selector)
    swarm = context.Swarm(root, root / "gateway/lock.json")
    texts = [f"module_{i}.py の計算ロジック {i} の関数名を修正して。" for i in range(96)]
    texts[4] = "labels.py と catalog.py のラベル整理機能を実装して。正規化した要素を使って。"
    texts[5] = "labels.py と catalog.py の呼び出し元を変更して。"
    users = [dict(role="user", content=s) for s in texts]
    rows = []
    for user in users:
        rows.extend([user, dict(role="assistant", content="fixture output " * 120)])
    recent = [dict(role="user", content="recent"), dict(role="assistant", content="recent"),
              dict(role="user", content="labels.py と catalog.py にまたがるラベル整理機能を実装して。")]
    rows.extend(recent)

    for binary in (None, selector):
        sizes = []

        def rank(query, candidates):
            sizes.append(len(candidates))
            return swarm.rank(query, candidates)

        start = time.monotonic()
        picked = context.select(rows, rank, binary)
        elapsed = time.monotonic() - start
        if (len(sizes) != 1 or not (16 <= sizes[0] <= 24 if binary else sizes[0] == len(users))
                or not all(u in picked for u in users[4:6]) or picked[-3:] != recent):
            raise RuntimeError("History selection, target recall or turn retention failed")
        print(f"PASS mugen={bool(binary)} swarm={sizes[0]} targets=2/2 elapsed={elapsed:.3f}s")


if __name__ == "__main__":
    main()
