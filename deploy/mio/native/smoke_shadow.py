"""Verify the installed semantic router using synthetic candidates. No resident DB."""
import os
from pathlib import Path
import sys


def main(root):
    sys.path.insert(0, str(root / "gateway"))
    from context import Swarm
    from shadow import Shadow

    observer = Shadow(root, Swarm(root, root / "gateway/lock.json"))
    choices = ("好きな色は青", "好きな動物は猫")
    trials = [
        (choices[0], choices[0], "same"),
        (choices[1], choices[0], "different"),
        (choices[0], None, "shadow-only"),
        ("好きな色12は青", choices[0], "shadow-abstain"),
        ("好きな色12は青", None, "both-abstain"),
    ]
    for text, selected, expected in trials:
        if observer.compare(text, choices, selected) != expected:
            raise RuntimeError(f"failed synthetic comparison: {expected}")
    print("PASS Engramer / MiniDora shadow comparisons", len(trials))


if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1")
    main(Path.home() / ".local/share/amatsukaze")
