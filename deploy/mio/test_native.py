"""Native experiment guardrails. No models, builds or resident services needed."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import gateway
from native import port_flex, smoke_native as lab


UPDATE = b"norm-wss: updated 113 norm tensors (scale=0.04000, seed=241)\n"
RESET = b"norm-wss: updated 113 norm tensors (scale=0.00000, seed=0)\n"
PREFILL = b"flex: prefilled 51 neg tokens\n"
LOG = UPDATE + RESET + PREFILL + UPDATE + PREFILL + RESET
TRACES = ("base", "wss", "base", "flex", "both", "base")


class NativeIsolation(unittest.TestCase):
    def test_client_cannot_enable_experimental_options(self):
        combined = list(lab.attempts())[4]
        for prefix in ("", "mio: "):
            messages = [dict(role="user", content=prefix + "hello")]
            clean = dict(model="mio", messages=messages)
            injected = dict(combined, **clean)
            self.assertEqual(gateway.prepare(injected, None),
                             gateway.prepare(dict(clean, max_tokens=combined["max_tokens"]), None))

    def test_only_the_two_negative_requests_include_the_failure(self):
        base, wss, reset, flex, both, restored = lab.attempts()
        self.assertEqual(base, reset)
        self.assertEqual(base, restored)
        self.assertEqual(set(wss) - set(base), {"wss_scale", "wss_seed"})
        self.assertEqual(set(flex) - set(base), {"flex_neg_messages", "flex_alpha", "flex_lambda"})
        self.assertEqual(both, {**wss, **flex})
        self.assertNotIn("Test failed", str(base))
        self.assertIn("Test failed", str(flex["flex_neg_messages"]))
        self.assertFalse(base["cache_prompt"])

    def test_evidence_requires_both_prefills_and_both_resets(self):
        self.assertEqual(lab.verify(TRACES, LOG), 113)
        for log in (LOG.replace(PREFILL, b"", 1), LOG[:-len(RESET)], LOG + UPDATE,
                    LOG.replace(b"113", b"112", 1), LOG + b"disabling flex", LOG + b"flex: failed"):
            with self.assertRaises(ValueError):
                lab.verify(TRACES, log)

    def test_decoding_must_change_and_then_recover(self):
        for index in (1, 2, 3, 4, 5):
            traces = list(TRACES)
            traces[index] = "base" if index in (1, 3, 4) else "changed"
            with self.assertRaises(ValueError):
                lab.verify(traces, LOG)

    def test_reject_tool_calls_invalid_probs_and_unexpected_stop(self):
        row = dict(token="a", logprob=-0.125)
        valid = dict(message={}, finish_reason="length", logprobs=dict(content=[row]))
        self.assertEqual(lab.signature(dict(choices=[valid])), (("a", -0.125),))
        for invalid in (dict(message=dict(tool_calls=[{}])), dict(finish_reason="error"),
                        dict(logprobs=dict(content=[])),
                        dict(logprobs=dict(content=[dict(row, logprob=float("nan"))]))):
            with self.assertRaises(ValueError):
                lab.signature(dict(choices=[{**valid, **invalid}]))

    def test_reject_unpinned_patch_and_server_before_git_apply(self):
        with self.assertRaisesRegex(ValueError, "patch"):
            port_flex.adapt(b"not the expected patch")
        with tempfile.TemporaryDirectory() as folder, patch("subprocess.run") as run:
            root = Path(folder)
            server = root / "tools/server/server-context.cpp"
            server.parent.mkdir(parents=True)
            server.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "b13171"):
                port_flex.apply(root, root / "unused.patch")
            run.assert_not_called()
