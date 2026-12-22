use super::*;

pub(crate) fn sample() -> Value {
    let group = hash("group");
    let spec = |name: &str, billing: &str| {
        json!({
            "id":hash(name),"billing_class":billing,"model":hash(&format!("{name}-backend")),
            "privacy":true,"peer_local_only":false,"capacity_group":group,
            "condition":"always","prefer_lanes":[],
        })
    };
    let mut identity = json!({"version":1,"node_hash":hash("test"),
        "components":{"routing":{"fast_chat_max_input_chars":200,"small_request_chars":1200,
            "provider_capacity":{(group.clone()):{"max_concurrent":1}}},
            "tiers":[spec("bad","subscription"), spec("paid","metered"), spec("ok","subscription")] }});
    identity["digest"] = json!(json_digest(&identity));
    let names = ["bad", "paid", "ok"];
    json!({"identity":identity,"node":"test","primary":"bad","at":"2026-12-19T16:30:00Z",
        "tiers":names.map(|name|json!({"name":name,"healthy":true,
            "completion":if name=="bad" {"failed"} else {"answered"}})),
        "models":names.map(|name|json!({"id":name,"model":format!("{name}-backend")})),
        "capacity":{"group":{"in_flight":0,"waiting":0,"cooldown_remaining_ms":null,"window_exhausted":false}}})
}

#[test]
fn probe_does_not_override_generation_billing_or_capacity() -> Result<()> {
    let v = sample();
    let s = Snapshot::read(v.clone())?;
    assert_eq!(s.select("question")?.name, "ok");
    assert_eq!(s.tiers[0].excluded, Some("generation_failed"));
    assert_eq!(s.tiers[1].excluded, Some("billing"));
    let public = serde_json::to_string(&s)?;
    assert!(!public.contains("sha256:"));
    for (key, value) in [
        ("in_flight", json!(1)),
        ("waiting", json!(1)),
        ("cooldown_remaining_ms", json!(5000)),
        ("window_exhausted", json!(true)),
    ] {
        let mut blocked = v.clone();
        blocked["capacity"]["group"][key] = value;
        assert!(Snapshot::read(blocked)?.select("question").is_err());
    }
    let mut unlisted = v;
    unlisted["models"].as_array_mut().unwrap().pop();
    assert!(Snapshot::read(unlisted)?.select("question").is_err());
    Ok(())
}

#[test]
fn tier_and_model_must_match_the_declaration() {
    for path in [
        "/node",
        "/identity/digest",
        "/identity/components/tiers/1/billing_class",
        "/tiers/1/name",
        "/models/2/model",
    ] {
        let mut v = sample();
        *v.pointer_mut(path).unwrap() = json!("different");
        assert!(Snapshot::read(v).is_err(), "{path}");
    }
}

#[test]
fn lazy_capacity_still_requires_declared_limits_and_obeys_failures() -> Result<()> {
    let mut v = sample();
    v["capacity"] = json!({});
    v["tiers"][0]["historical"] = json!(true);
    let snap = Snapshot::read(v.clone())?;
    assert_eq!(snap.tiers[0].excluded, Some("generation_failed"));
    assert!(snap.tiers[0].historical);
    assert!(snap.select("hello")?.capacity_on_dispatch);
    assert_eq!(snap.select("hello")?.in_flight, None);
    v["identity"]["components"]["routing"]["provider_capacity"] = json!({});
    v["identity"].as_object_mut().unwrap().remove("digest");
    v["identity"]["digest"] = json!(json_digest(&v["identity"]));
    assert!(Snapshot::read(v)?.select("hello").is_err());
    let mut v = sample();
    v["capacity"]["group"] = json!({});
    assert!(Snapshot::read(v)?.select("hello").is_err());
    Ok(())
}

#[test]
fn comparable_routes_prefer_reliable_fast_then_inexpensive() -> Result<()> {
    let mut view = sample();
    view["tiers"][0]["completion"] = json!("answered");
    let mut snap = Snapshot::read(view)?;
    for tier in &mut snap.tiers {
        tier.attempts = 24;
        tier.successes = 22;
        tier.median_ms = Some(2500);
        tier.reference_microusd = Some(900);
    }
    snap.tiers[0].reference_microusd = Some(3333);
    assert_eq!(snap.select("hi")?.name, "ok");
    snap.tiers[2].successes = 5;
    assert_eq!(snap.select("hi")?.name, "bad");
    snap.tiers[2].successes = 22;
    snap.tiers[2].median_ms = Some(19000);
    assert_eq!(snap.select("hi")?.name, "bad");
    snap.tiers[2].median_ms = Some(1000);
    snap.tiers[2].reference_microusd = None;
    assert_eq!(snap.select("hi")?.name, "bad");
    assert_eq!(
        reference_cost("opencode_go", "deepseek-v4.1-flash", "subscription"),
        Some(900)
    );
    assert_eq!(reference_cost("unknown", "x", "free_tier"), Some(0));
    assert_eq!(reference_cost("unknown", "x", "subscription"), None);
    Ok(())
}

#[test]
fn usage_cannot_override_privacy_billing_or_failure() -> Result<()> {
    let mut v = sample();
    v["tiers"][2]["charge_seen"] = json!(true);
    let snap = Snapshot::read(v.clone())?;
    assert_eq!(snap.tiers[2].excluded, Some("billing"));
    assert!(snap.select("hi").is_err());
    v["tiers"][2]["successes"] = json!(33);
    assert!(Snapshot::read(v).is_err());
    Ok(())
}

#[test]
fn direct_text_hint_only_for_the_verified_go_backend() -> Result<()> {
    let mut v = sample();
    let model = "deepseek-v4.1-flash";
    let name = "opencode_go";
    v["tiers"][2]["name"] = json!(name);
    v["models"][2] = json!({"id":name,"model":model});
    let id = &mut v["identity"];
    id.as_object_mut().unwrap().remove("digest");
    id["components"]["tiers"][2]["id"] = json!(hash(name));
    id["components"]["tiers"][2]["model"] = json!(hash(model));
    id["digest"] = json!(json_digest(id));
    let router = Router {
        tokenizer: crate::tokens::Jev::fixture().into(),
        exchange: Box::new(move |q| {
            if q["op"] == "snapshot" {
                return Ok(v.clone());
            }
            assert_eq!(q["direct_text"], true);
            assert_eq!(q["tier"], name);
            Ok(
                json!({"answer":"ok","tier":name,"model":model,"billing":"subscription","finish":"stop"}),
            )
        }),
    };
    router.reply("Hello", 2048, true)?;
    Ok(())
}
