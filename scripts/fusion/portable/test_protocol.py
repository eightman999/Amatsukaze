"""Only standard-library helpers are imported. No model or process is started."""
from collections import Counter
import json
from pathlib import Path
import unittest

from protocol import clean, select_device
from reference import controls


class PortableTests(unittest.TestCase):
    def test_backend_policy(self):
        for available in (False, True):
            self.assertEqual(select_device("auto", available), "cuda" if available else "cpu")
            self.assertEqual(select_device("cpu", available), "cpu")
        self.assertEqual(select_device("cuda", True), "cuda")
        with self.assertRaises(RuntimeError):
            select_device("cuda", False)
        with self.assertRaises(ValueError):
            select_device("remote", True)

    def test_controls_include_unicode_and_erasure(self):
        rows = list(controls())
        self.assertEqual(Counter(q["op"] for q in rows),
                         dict(clean=1, chat=2, decide=3, embed=1, verify=1, gate=2))
        self.assertEqual(clean(rows[0]["text"]), "ABC 123 カタカナ")
        self.assertEqual([q["erase"] for q in rows if q["op"] == "gate"], [False, True])

    def test_portable_manifest(self):
        here = Path(__file__).resolve().parent
        def read(p):
            return json.loads(p.read_text(encoding="utf-8"))

        lock = read(here / "lock.json")
        sources = read(here.parent / "sources.lock.json")
        native = read(here.parent / "models.lock.json")
        self.assertEqual(lock["models/minidora.safetensors"], sources["minidora"]["sha256"])
        self.assertEqual({k for k in lock if k.startswith("converted/")},
                         {f"converted/{m}.{fmt}" for m in ("chat", "jev", "r0")
                          for fmt in ("json", "safetensors")})
        self.assertEqual(len(lock), 14)
        for name, digest in lock.items():
            self.assertRegex(digest, r"^[0-9a-f]{64}$")
            if name.startswith("models/") and name.count("/") == 2:
                _, model, filename = name.split("/")
                expected = native[model]["files"][filename][1]
                if len(expected) == 64:  # tokenizer.json has a Git object ID
                    self.assertEqual(expected, digest)
