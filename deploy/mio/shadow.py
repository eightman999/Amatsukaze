"""Offline Engramer evaluation. Only aggregate comparisons leave this worker."""
import hashlib
import json
from pathlib import Path
import queue
import threading
import time


class LocalTokenizer:
    def __init__(self, root):
        from tokenizers import Tokenizer
        name = "models/tokenizer/tokenizer.json"
        lock = json.loads(Path(__file__).with_name("lock.json").read_bytes())
        data = (root / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != lock[name]:
            raise ValueError("unexpected tokenizer")
        self.tokenizer = Tokenizer.from_str(data.decode())

    def __call__(self, texts, *, add_special_tokens):
        return {"input_ids": [self.tokenizer.encode(t, add_special_tokens=add_special_tokens).ids
                              for t in texts]}

    def get_vocab(self):
        return self.tokenizer.get_vocab()


class Shadow:
    def __init__(self, root, swarm):
        from engramer import SemanticIndex
        self.index = SemanticIndex
        self.tokenizer = LocalTokenizer(root)
        self.swarm = swarm
        self.jobs = queue.Queue(maxsize=1)
        threading.Thread(target=self._worker, daemon=True, name="engramer-shadow").start()

    def encode(self, texts):
        with self.swarm.torch.inference_mode():
            return self.swarm.torch.stack([
                self.swarm.encode(self.swarm.weights, s).reshape(-1) for s in texts
            ]).cpu().numpy()

    def compare(self, question, candidates, selected):
        if not candidates:
            return "no-candidates"
        # This instance is discarded each time. Corrections and withdrawals
        # must never resurrect an index constructed on an earlier request.
        idx = self.index.fit(list(candidates), self.tokenizer, encoder=self.encode, project=False)
        decision = idx.match_many([question])[0]
        if decision is None:
            return "both-abstain" if selected is None else "shadow-abstain"
        if selected is None:
            return "shadow-only"
        return "same" if candidates[decision] == selected else "different"

    def _worker(self):
        while True:
            job = self.jobs.get()
            start = time.monotonic()
            try:
                outcome = self.compare(*job)
            except Exception:
                outcome = "error"
            finally:
                del job
                self.jobs.task_done()
            print("engramer shadow=%s ms=%d" % (outcome, 1000*(time.monotonic()-start)), flush=True)

    def submit(self, question, candidates, selected):
        try:
            self.jobs.put_nowait((question, candidates, selected))
        except queue.Full:
            print("engramer shadow=busy", flush=True)
