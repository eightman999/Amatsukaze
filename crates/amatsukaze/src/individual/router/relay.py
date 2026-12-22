"""Fixed loopback transport for a single Amatsukaze decision. No files, proxies or redirects."""
import http.client
import json
import sys


def unique(items):
    mapping = dict(items)
    if len(mapping) != len(items):
        raise ValueError("duplicate field")
    return mapping


def request(path, body=None, pin=None):
    conn = http.client.HTTPConnection("127.0.0.1", 17860, timeout=185 if body else 4)
    try:
        if body is None:
            conn.request("GET", path)
        else:
            conn.request("POST", path, json.dumps(body, ensure_ascii=False).encode("utf8"),
                         {"Content-Type": "application/json",
                          "X-Kamimusuhi-Identity-Expected": pin})
        response = conn.getresponse()
        if path == "/v1/models" and response.status == 503:
            return {"data": []}
        raw = response.read(2097153)
        if response.status != 200 or len(raw) > 2097152:
            raise ValueError("resident unavailable")
        return json.loads(raw, object_pairs_hook=unique)
    finally:
        conn.close()


def observe(tiers, models, records):
    # Newest first. A provider alias can be repointed to a different model.
    by_name = {row["id"]: row["model"] for row in models}
    for tier in tiers:
        name = tier["name"]
        if name not in by_name:
            continue
        attempts = [e for e in records if e["kind"] == "attempt"
                    and e["tier"] == name and e["model"] == by_name[name]][:32]
        if not attempts:
            continue
        ok = [e["ok"] is True and e["outcome"] == "success" for e in attempts]
        latency = sorted(e["latency_ms"] for e, success in zip(attempts, ok)
                         if success and type(e.get("latency_ms")) is int and e["latency_ms"] >= 0)
        if tier["completion"] == "unmeasured":
            tier.update(completion="answered" if ok[0] else "failed", historical=True)
        tier.update(attempts=len(ok), successes=sum(ok),
                    median_ms=(latency[(len(latency)-1)//2]+latency[len(latency)//2])//2
                    if latency else None,
                    charge_seen=any((e.get("cost_usd") or 0) > 0 for e in attempts))


def snapshot():
    status = request("/status")
    node = status["node"]
    if node["service"] != "kamimusuhi-resident" or node["role"] != "continuity":
        raise ValueError("unexpected node")
    routing = status["routing"]
    # Exclude goals, logs, health error messages, provider URLs and task data.
    tiers = []
    for name in routing["order"]:
        probe = routing["tiers"].get(name, {})
        recent = routing["completions"].get(name, {})
        tiers.append({"name": name, "healthy": probe.get("healthy"),
                      "completion": recent.get("status", "unmeasured")})
    groups = {}
    for key, group in routing["provider_capacity"].items():
        groups[key] = {field: group.get(field) for field in
                       ("in_flight", "waiting", "cooldown_remaining_ms", "window_exhausted")}
    models = [{"id": row["id"], "model": row["backend_model"]}
              for row in request("/v1/models")["data"] if "backend_model" in row]
    # Never rank a working catalog as a successful generation. Read only
    # attempt metadata, even when all tiers already have in-memory results.
    history = request("/v1/usage/history?limit=1000")
    if history["source"] != "sqlite" or not history["persistence_healthy"]:
        raise ValueError("usage history unavailable")
    observe(tiers, models, history["records"])
    return {"at": status["generated_at"], "node": node["node"], "tiers": tiers,
            "primary": routing.get("active_primary"), "capacity": groups,
            "models": models, "identity": request("/v1/identity")}


def complete(query):
    # An empty peer map disallows delegation to any unpinned peer.
    body = {"model": query["tier"], "stream": False, "max_tokens": query["limit"],
            "messages": [{"role": "user", "content": query["text"]}],
            "kamimusuhi_identity_pins": {}, "kamimusuhi_private": True,
            "kamimusuhi_zdr_required": True}
    # This hint is internal, set only after the exact backend has been
    # checked against the pinned identity. Never forward arbitrary options.
    if query.get("direct_text") is True and query["tier"] == "opencode_go":
        body["thinking"] = {"type": "disabled"}
    result = request("/v1/chat/completions", body, query["pin"])
    route = result["kamimusuhi_route"]
    choice, = result["choices"]
    message = choice["message"]
    if (message["role"] != "assistant" or message.get("tool_calls")
            or message.get("function_call") or message.get("refusal")):
        raise ValueError("not text")
    return {"tier": route["tier"], "model": route["model"], "billing": route["billing"],
            "answer": message["content"], "finish": choice["finish_reason"]}


def main():
    query = json.loads(sys.stdin.buffer.read(16385), object_pairs_hook=unique)
    if query == {"op": "snapshot"}:
        result = snapshot()
    elif query["op"] == "complete":
        result = complete(query)
    else:
        raise ValueError("unknown operation")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
