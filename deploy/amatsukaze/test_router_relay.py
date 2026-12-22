"""Exercise the same Python transport embedded in the individual API."""
from pathlib import Path
from unittest.mock import patch
import runpy
import unittest


RELAY = runpy.run_path(str(Path(__file__).resolve().parents[2] /
                           "crates/amatsukaze/src/individual/router/relay.py"))


class Relay(unittest.TestCase):
    def test_only_attempts_for_same_tier_and_model_count(self):
        tiers = [dict(name="go", completion="unmeasured")]
        models = [dict(id="go", model="backend")]
        ok = dict(kind="attempt", tier="go", model="backend", ok=True, outcome="success",
                  latency_ms=500, cost_usd=0)
        events = [dict(ok, kind="request"), dict(ok, model="old"), dict(ok, tier="another"),
                  dict(ok, outcome="error", ok=False, latency_ms=10000), ok,
                  dict(ok, latency_ms=800, cost_usd=0.1)]
        RELAY["observe"](tiers, models, events)
        self.assertEqual(tiers[0], dict(name="go", historical=True, completion="failed",
                                        attempts=3, successes=2, median_ms=650, charge_seen=True))
        tiers = [dict(name="go", completion="answered")]
        RELAY["observe"](tiers, models, [ok]*32 + [dict(ok, cost_usd=1)])
        self.assertEqual(tiers[0]["successes"], 32)
        self.assertFalse(tiers[0]["charge_seen"])

    def test_pinned_direct_text_only_on_opted_in_go_call(self):
        for tier, flag in [("opencode_go", True), ("opencode_go", False), ("other", True)]:
            response = dict(kamimusuhi_route=dict(tier=tier, model="model", billing="subscription"),
                            choices=[dict(message=dict(role="assistant", content="ok"), finish_reason="stop")])
            with patch.dict(RELAY["complete"].__globals__, {"request": lambda path, body, pin:
                            (self.verify(body, pin, flag and tier == "opencode_go"), response)[1]}):
                self.assertEqual(RELAY["complete"](dict(tier=tier, text="public", limit=2048,
                                 pin="id", direct_text=flag))["answer"], "ok")

    def verify(self, body, pin, opted_in):
        self.assertEqual(body.get("thinking"), {"type": "disabled"} if opted_in else None)
        self.assertEqual(pin, "id")
        self.assertTrue(body["kamimusuhi_private"] and body["kamimusuhi_zdr_required"])
        self.assertEqual(body["messages"], [dict(role="user", content="public")])
