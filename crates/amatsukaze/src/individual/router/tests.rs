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
