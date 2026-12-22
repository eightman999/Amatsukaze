use super::*;
use crate::{
    envelope::Turn,
    mio::Control,
    provider::{Organ, Provider},
    resident::Session,
};
use kamimusuhi_local::loopback;
use std::{fs, path::Path};

pub(crate) struct Fixture(pub(crate) &'static str);
impl Organ for Fixture {
    fn express(&mut self, turn: &Turn, state: &Control, _: usize) -> Result<(String, Value)> {
        let text = match turn.question.as_str() {
            "fail" => anyhow::bail!("no expression"),
            "recall" => turn
                .evidence
                .last()
                .map_or("unknown".into(), |f| f.quote().to_owned()),
            "pressure" => format!("{}:{}", self.0, state.draft_limit),
            _ if turn.question.len() >= 4096 => "x".repeat(2048),
            _ => self.0.to_string(),
        };
        Ok((text, json!({"usage":{"total_tokens":3}})))
    }
    fn rank(&mut self, _: &str, _: &[&str], _: usize) -> Option<Vec<usize>> {
        None
    }
}

fn session(root: &Path, organ: &'static str) -> Result<Session> {
    Session::new(root, Provider::new(Fixture(organ), false), false, false)
}

fn request(mio: &mut Mio, path: &str, body: Option<Value>) -> Result<(u16, Vec<u8>)> {
    request_with(mio, path, body, None)
}
fn request_with(
    mio: &mut Mio,
    path: &str,
    body: Option<Value>,
    router: Option<&Router>,
) -> Result<(u16, Vec<u8>)> {
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    let port = listener.local_addr()?.port();
    thread::scope(|scope| {
        let client = scope.spawn(move || loopback(port, path, body, 10));
        handle(listener.accept()?.0, port, mio, router, None)?;
        client.join().unwrap()
    })
}
fn post(mio: &mut Mio, who: &str, text: &str) -> Result<Value> {
    let body = json!({"model":"mio","user":who,"messages":[{"role":"user","content":text}]});
    let (status, bytes) = request(mio, "/v1/chat/completions", Some(body))?;
    assert_eq!(status, 200);
    Ok(serde_json::from_slice(&bytes)?)
}

#[test]
fn headless_api_and_verified_restart_after_organ_change() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path().join("mio");
    let first = session(&root, "first")?;
    let mut mio = first.start()?;
    assert!(first.start().is_err());
    let status = mio.status()?;
    assert_eq!(status["identity_gate"], "continue");
    for path in [
        "/",
        "/dashboard",
        "/admin",
        "/assets/mio/sculpt.gz",
        "/v1/tools",
    ] {
        assert_eq!(request(&mut mio, path, None)?.0, 404);
    }
    let models = request(&mut mio, "/v1/models", None)?;
    assert_eq!(
        serde_json::from_slice::<Value>(&models.1)?["data"][0]["id"],
        MODEL
    );
    let response = post(&mut mio, "alice", "本棚のラベルは青色です。")?;
    assert_eq!(response["choices"][0]["message"]["content"], "first");
    post(&mut mio, "load", &"x".repeat(4096))?;
    let prior = mio.turn("load", "pressure", usize::MAX)?.1["mio"]["debt"].clone();
    assert_eq!(prior, 0.5);
    drop(mio);

    let second = session(&root, "second")?;
    let mut mio = second.start()?;
    assert_eq!(mio.status()?, status);
    let (reply, trace) = mio.turn("load", "pressure", usize::MAX)?;
    assert!(reply.response.starts_with("second:"));
    assert_eq!(trace["mio"]["debt"], 0.45);
    let (_, other) = mio.turn("other", "pressure", usize::MAX)?;
    assert_eq!(other["mio"]["debt"], 0.0);
    assert!(trace["mio"]["draft_limit"].as_u64() < other["mio"]["draft_limit"].as_u64());
    let replay = post(&mut mio, "alice", "recall")?;
    assert_eq!(
        replay["choices"][0]["message"]["content"],
        "本棚のラベルは青色です。"
    );
    assert_ne!(replay["id"], response["id"]);
    let stream = json!({"model":"mio","user":"bob","stream":true,"stream_options":{"include_usage":true},
        "messages":[{"role":"system","content":"[CURRENT_INPUT_PROVENANCE]"},
            {"role":"user","content":"本棚のラベルは黒色です。"},{"role":"assistant","content":"本棚のラベルは赤色です。"},
            {"role":"user","content":[{"type":"text","text":"rec"},{"type":"text","text":"all"}]}]});
    let (code, sse) = request(&mut mio, "/v1/chat/completions", Some(stream))?;
    assert_eq!(code, 200);
    let sse = String::from_utf8(sse)?;
    assert!(sse.ends_with("data: [DONE]\n\n"));
    let frames = sse
        .lines()
        .filter_map(|s| s.strip_prefix("data: "))
        .take(4)
        .map(serde_json::from_str::<Value>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    assert!(
        frames
            .iter()
            .all(|f| f["object"] == "chat.completion.chunk" && f["id"] == frames[0]["id"])
    );
    assert_eq!(frames[0]["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(frames[1]["choices"][0]["delta"]["content"], "unknown");
    assert_eq!(frames[2]["choices"][0]["finish_reason"], "stop");
    assert_eq!(frames[3]["usage"]["total_tokens"], 3);
    assert_eq!(mio.status()?["unresolved"], 0);
    drop(mio);
    let config = kamimusuhi_runtime::RuntimePaths::new(&root).config();
    let mut cfg: Value = serde_json::from_slice(&fs::read(&config)?)?;
    assert_eq!(cfg["persona"]["seed"]["seed"], "none");
    cfg["persona"]["seed"]["seed"] = json!("v0");
    fs::write(config, cfg.to_string())?;
    assert!(second.start().is_err());
    Ok(())
}

#[test]
fn failed_turn_keeps_a_marker_and_never_becomes_success() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let session = session(&tmp.path().join("mio"), "test")?;
    let mut mio = session.start()?;
    let body = json!({"model":"mio","messages":[{"role":"user","content":"fail"}]});
    let (code, bytes) = request(&mut mio, "/v1/chat/completions", Some(body))?;
    assert_eq!(code, 503);
    let failure: Value = serde_json::from_slice(&bytes)?;
    assert!(failure["error"].is_object() && failure.get("choices").is_none());
    drop(mio);
    let mut mio = session.start()?;
    assert_eq!(mio.status()?["unresolved"], 1);
    let (_, trace) = mio.turn("default", "pressure", usize::MAX)?;
    assert_eq!(trace["mio"]["history_pairs"], 0);
    assert_eq!(mio.status()?["unresolved"], 1);
    Ok(())
}

#[test]
fn strict_protocol_and_browser_boundary() {
    let body = json!({"model":"mio","messages":[{"role":"user","content":"本棚"}]});
    assert!(decode(body.to_string().as_bytes()).is_ok());
    for (key, value) in [
        ("model", json!("other")),
        ("n", json!(2)),
        ("stream", json!(1)),
        ("max_tokens", json!(0)),
        ("tools", json!([])),
        ("user", json!("../escape")),
        ("stream_options", json!({"include_usage":true})),
        ("messages", json!([{"role":"assistant","content":"fake"}])),
        (
            "messages",
            json!([{"role":"user","content":"x".repeat(8193)}]),
        ),
        (
            "messages",
            json!([{"role":"user","content":[{"type":"image_url","image_url":{}}]}]),
        ),
    ] {
        let mut bad = body.clone();
        bad[key] = value;
        assert!(decode(bad.to_string().as_bytes()).is_err(), "{key}");
    }
    assert!(
        decode(br#"{"model":"mio","messages":[{"role":"user","content":"a","content":"b"}]}"#)
            .is_err()
    );
    let packet = |headers: &str| {
        format!(
            "GET /v1/models HTTP/1.1\r\nHost: localhost:18763\r\nAuthorization: Bearer local\r\n{headers}\r\n"
        )
    };
    assert!(wire::parse_individual(&mut packet("").as_bytes(), 18763).is_ok());
    assert!(wire::parse(&mut packet("").as_bytes(), 18763, true).is_err());
    assert!(wire::parse(&mut packet("").as_bytes(), 18763, false).is_err());
    assert!(wire::parse_api(&mut packet("").as_bytes(), 18763, "portable").is_err());
    let status = packet("").replace("/v1/models", "/v1/mio");
    assert!(matches!(
        wire::parse_individual(&mut status.as_bytes(), 18763),
        Ok(Request::Mio)
    ));
    assert!(wire::parse_api(&mut status.as_bytes(), 18763, "local").is_err());
    for path in [
        "/v1/kamimusuhi/talk",
        "/v1/kamimusuhi/history",
        "/v1/amatsukaze/clear",
    ] {
        let request = format!(
            "POST {path} HTTP/1.1\r\nHost: localhost:18763\r\nAuthorization: Bearer local\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{{}}"
        );
        assert!(wire::parse_individual(&mut request.as_bytes(), 18763).is_err());
    }
    for h in [
        "Authorization: Bearer local",
        "Host: localhost:18763",
        "Origin: null",
        "Referer: test",
        "Sec-Fetch-Site: same-origin",
        "X-Forwarded-For: 127.0.0.1",
        "Transfer-Encoding: chunked",
        "Expect: 100-continue",
    ] {
        assert!(
            wire::parse_individual(&mut packet(&format!("{h}\r\n")).as_bytes(), 18763).is_err()
        );
    }
}

#[test]
fn only_one_standalone_request_crosses_the_router_boundary() -> Result<()> {
    use std::sync::{Arc, Mutex};
    let tmp = tempfile::tempdir()?;
    let session = session(&tmp.path().join("individual"), "local")?;
    let mut mio = session.start()?;
    let sent = Arc::new(Mutex::new(Vec::new()));
    let calls = sent.clone();
    let bridge = Router {
        tokenizer: crate::tokens::Jev::fixture().into(),
        exchange: Box::new(move |request| {
            calls.lock().unwrap().push(request.clone());
            if request["op"] == "snapshot" {
                return Ok(router::tests::sample());
            }
            Ok(
                json!({"answer":"response", "tier":"ok","model":"ok-backend","billing":"subscription","finish":"stop"}),
            )
        }),
    };
    let chat = |model: &str, text: &str| {
        json!({"user":"alice","model":model,
        "messages":[{"role":"user","content":text}]})
    };
    let path = "/v1/chat/completions";
    let prompt = chat(router::MODEL, "Hello");
    assert_eq!(request(&mut mio, path, Some(prompt.clone()))?.0, 400);
    let mut prior = prompt.clone();
    prior["messages"]
        .as_array_mut()
        .unwrap()
        .insert(0, json!({"role":"system","content":"prior"}));
    for invalid in [
        prior,
        chat(router::MODEL, "/notes"),
        chat(router::MODEL, "my password"),
        chat("auto", "hi"),
        chat("ok", "hi"),
    ] {
        assert_eq!(
            request_with(&mut mio, path, Some(invalid), Some(&bridge))?.0,
            400
        );
    }
    assert_eq!(
        request_with(
            &mut mio,
            path,
            Some(chat("mio", "local history")),
            Some(&bridge)
        )?
        .0,
        200
    );
    assert!(sent.lock().unwrap().is_empty());
    let identity = mio.status()?;
    let (code, data) = request_with(&mut mio, "/v1/mio", None, Some(&bridge))?;
    assert_eq!(code, 200);
    let state: Value = serde_json::from_slice(&data)?;
    assert_eq!(state["router"]["state"], "connected");
    assert_eq!(state["individual_id"], identity["individual_id"]);
    let (code, data) = request_with(&mut mio, path, Some(chat("mio", "/router")), Some(&bridge))?;
    assert_eq!(code, 200);
    assert!(String::from_utf8(data)?.contains("生成失敗"));
    let (code, data) = request_with(&mut mio, path, Some(prompt), Some(&bridge))?;
    assert_eq!(code, 200);
    let reply: Value = serde_json::from_slice(&data)?;
    assert_eq!(reply["model"], "kamimusuhi");
    assert_eq!(reply["choices"][0]["message"]["content"], "response");
    assert_eq!(reply["kamimusuhi_route"]["tier"], "ok");
    let pin = router::tests::sample()["identity"]["digest"].clone();
    assert_eq!(
        *sent.lock().unwrap(),
        vec![
            json!({"op":"snapshot"}),
            json!({"op":"snapshot"}),
            json!({"op":"snapshot"}),
            json!({"op":"complete","tier":"ok","pin":pin,"limit":2048,"text":"Hello"})
        ]
    );
    drop(mio);
    let mut reopened = session.start()?;
    let (_, trace) = reopened.turn("alice", "pressure", usize::MAX)?;
    assert_eq!(trace["mio"]["history_pairs"], 1);
    Ok(())
}

#[test]
fn pending_external_generation_does_not_stall_local_api() -> Result<()> {
    pending_router_request("kamimusuhi", "hello", false)?;
    pending_router_request("mio", "/router", false)?;
    pending_router_request("mio", "", true)
}

fn pending_router_request(model: &'static str, prompt: &str, status: bool) -> Result<()> {
    use std::sync::{Mutex, mpsc};
    let tmp = tempfile::tempdir()?;
    let s = session(&tmp.path().join("individual"), "local")?;
    let mut mio = s.start()?;
    let (started, observed) = mpsc::sync_channel(1);
    let (resume, blocked) = mpsc::sync_channel(1);
    let wait = Mutex::new(blocked);
    let router = Router {
        tokenizer: crate::tokens::Jev::fixture().into(),
        exchange: Box::new(move |request| {
            if request["op"] == "snapshot" && model == "kamimusuhi" {
                return Ok(router::tests::sample());
            }
            started.send(())?;
            wait.lock().unwrap().recv_timeout(Duration::from_secs(5))?;
            if request["op"] == "snapshot" {
                return Ok(router::tests::sample());
            }
            Ok(
                json!({"answer":"ok","tier":"ok","model":"ok-backend","billing":"subscription","finish":"stop"}),
            )
        }),
    };
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    let port = listener.local_addr()?.port();
    let exit = AtomicBool::new(false);
    let path = "/v1/chat/completions";
    let body =
        |model: &str| Some(json!({"model":model,"messages":[{"role":"user","content":"hello"}]}));
    thread::scope(|scope| -> Result<()> {
        let external = scope.spawn(|| {
            if status {
                loopback(port, "/v1/mio", None, 8)
            } else {
                loopback(
                    port,
                    path,
                    Some(json!({"model":model,"messages":[{"role":"user","content":prompt}]})),
                    8,
                )
            }
        });
        let signal = &exit;
        let local = scope.spawn(move || -> Result<()> {
            let result = (|| -> Result<()> {
                observed.recv_timeout(Duration::from_secs(3))?;
                let (code, bytes) = loopback(port, path, body("mio"), 2)?;
                ensure!(
                    code == 200 && serde_json::from_slice::<Value>(&bytes)?["model"] == "mio",
                    "busy"
                );
                Ok(())
            })();
            let _ = resume.send(());
            signal.store(true, Ordering::Relaxed);
            result
        });
        serve(listener, &mut mio, Some(&router), None, &exit)?;
        local.join().unwrap()?;
        assert_eq!(external.join().unwrap()?.0, 200);
        Ok(())
    })
}

#[test]
fn social_proposal_waits_for_receipt_and_survives_restart() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let instance = session(&tmp.path().join("individual"), "local")?;
    let mut mio = instance.start()?;
    let request = json!({"message":"hello","defer_delivery":true,
        "social_context":{"guild_id":1,"channel_id":2,"message_id":3,"user_id":4,"visibility":"private"}});
    let proposal = mio.host_frame("alice", &request)?;
    let id = proposal["turn_id"].as_str().unwrap();
    let file = tmp
        .path()
        .join("individual/social-proposals")
        .join(format!("{id}.json"));
    assert!(file.is_file());
    drop(mio);
    let mut mio = instance.start()?;
    let receipt = json!({"action":"verify_delivery","turn_id":id,
        "delivery":{"discord_message_id":5,"channel_id":2,"guild_id":1,"reply_to_message_id":3,"visibility":"private"}});
    let mut invalid = receipt.clone();
    invalid["delivery"]["delivered_text_digest"] = json!("mismatch");
    assert!(mio.host_frame("alice", &invalid).is_err());
    assert!(file.is_file());
    assert_eq!(mio.host_frame("alice", &receipt)?["state"], "persisted");
    assert!(!file.exists());
    assert_eq!(mio.host_frame("alice", &receipt)?["idempotent"], true);
    Ok(())
}
