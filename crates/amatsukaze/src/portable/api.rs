//! API for one trusted operator. Subjects are conversation partitions, not credentials.
use super::{Agent, Memory, terminal};
use crate::envelope::{self, Turn};
use anyhow::{Context, Result, bail, ensure};
use kamimusuhi_local::{
    loopback_with_token,
    wire::{self, ApiRequest},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    path::Path,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use uuid::Uuid;

const MODEL: &str = "mio";
const TALK: &str = "/v1/kamimusuhi/talk";
const HISTORY: &str = "/v1/kamimusuhi/history";
const CLEAR: &str = "/v1/amatsukaze/clear";
const COMPLETIONS: &str = "/v1/chat/completions";

pub(super) fn read_token(path: &Path) -> Result<String> {
    let mut text = String::new();
    File::open(path)?.take(4097).read_to_string(&mut text)?;
    let token = text.trim_end_matches(['\r', '\n']);
    ensure!(
        text.len() <= 4096
            && (32..=2048).contains(&token.len())
            && token.bytes().all(|b| b.is_ascii_graphic()),
        "invalid token file"
    );
    Ok(token.to_owned())
}

fn default_subject() -> String {
    "local-user".into()
}

pub(super) fn valid_subject(subject: &str) -> bool {
    subject != "all"
        && subject
            .bytes()
            .next()
            .is_some_and(|b| b.is_ascii_alphanumeric())
        && subject.len() <= 64
        && subject
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Completion {
    model: String,
    messages: Vec<Message>,
    #[serde(default = "default_subject")]
    user: String,
    n: Option<u32>,
    #[serde(default)]
    stream: bool,
    stream_options: Option<StreamOptions>,
    #[serde(alias = "max_completion_tokens")]
    max_tokens: Option<usize>,
    temperature: Option<f64>,
    top_p: Option<f64>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamOptions {
    include_usage: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Message {
    role: String,
    content: Value,
}

struct Chat {
    completion: bool,
    subject: String,
    text: String,
    stream: bool,
    include_usage: bool,
    limit: usize,
}

fn decode(bytes: &[u8]) -> Result<Chat> {
    let request: Completion = serde_json::from_value(envelope::loads(bytes)?)?;
    ensure!(request.model == MODEL, "unknown model");
    ensure!(
        request.n.unwrap_or(1) == 1 && (request.stream || request.stream_options.is_none()),
        "unsupported options"
    );
    ensure!(
        request.temperature.is_none_or(|v| (0.0..=2.0).contains(&v))
            && request.top_p.is_none_or(|v| (0.0..=1.0).contains(&v)),
        "invalid sampling options"
    );
    ensure!(
        request.max_tokens.is_none_or(|v| (1..=131072).contains(&v)),
        "invalid output limit"
    );
    let subject = request.user;
    ensure!(valid_subject(&subject), "invalid subject");
    ensure!((1..=160).contains(&request.messages.len()), "message count");
    let mut text = String::new();
    for message in &request.messages {
        ensure!(
            matches!(
                message.role.as_str(),
                "user" | "assistant" | "system" | "developer"
            ),
            "invalid role"
        );
        text.clear();
        match &message.content {
            Value::String(s) => text.push_str(s),
            Value::Array(parts) if !parts.is_empty() => {
                for p in parts {
                    ensure!(
                        p["type"] == "text" && p.as_object().is_some_and(|o| o.len() == 2),
                        "text only"
                    );
                    text.push_str(p["text"].as_str().context("text required")?);
                }
            }
            _ => anyhow::bail!("text only"),
        }
    }
    ensure!(
        request.messages.last().is_some_and(|m| m.role == "user")
            && !text.trim().is_empty()
            && text.len() <= 8192
            && !text.contains('\0'),
        "invalid final user input"
    );
    Ok(Chat {
        completion: true,
        subject,
        text,
        stream: request.stream,
        include_usage: request.stream_options.is_some_and(|o| o.include_usage),
        limit: request.max_tokens.unwrap_or(usize::MAX),
    })
}

fn events(
    out: &mut impl Write,
    mut base: Value,
    answer: &str,
    result: &Answer,
    usage: bool,
) -> Result<()> {
    // Do not stream an unevaluated draft. Chunk only the committed expression.
    base["object"] = json!("chat.completion.chunk");
    let mut send = |delta: Value, reason: Value| -> Result<()> {
        base["choices"] = json!([{"index":0,"delta":delta,"finish_reason":reason}]);
        write!(out, "data: {base}\n\n")?;
        Ok(())
    };
    send(json!({"role":"assistant"}), Value::Null)?;
    let mut chars = answer.chars().peekable();
    while chars.peek().is_some() {
        let part: String = chars.by_ref().take(48).collect();
        send(json!({"content":part}), Value::Null)?;
    }
    send(json!({}), json!(result.finish()))?;
    if usage {
        base["choices"] = json!([]);
        base["usage"] = result.usage.clone();
        write!(out, "data: {base}\n\n")?;
    }
    out.write_all(b"data: [DONE]\n\n")?;
    Ok(())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Talk {
    #[serde(default = "default_subject")]
    subject: String,
    message: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Selection {
    #[serde(default = "default_subject")]
    subject: String,
    limit: Option<usize>,
}

enum Query {
    Models,
    Turn(Chat),
    History(String, usize),
    Clear(String),
}

fn query(req: ApiRequest) -> Result<Query> {
    Ok(match req {
        ApiRequest::Mio => bail!("not a portable route"),
        ApiRequest::Models => Query::Models,
        ApiRequest::Completion(bytes) => Query::Turn(decode(&bytes)?),
        ApiRequest::Talk(bytes) => {
            let talk: Talk = serde_json::from_value(envelope::loads(&bytes)?)?;
            ensure!(
                valid_subject(&talk.subject)
                    && !talk.message.trim().is_empty()
                    && talk.message.len() <= 8192
                    && !talk.message.contains('\0'),
                "invalid talk"
            );
            Query::Turn(Chat {
                subject: talk.subject,
                text: talk.message,
                completion: false,
                stream: false,
                include_usage: false,
                limit: usize::MAX,
            })
        }
        ApiRequest::History(bytes) => {
            let sel: Selection = serde_json::from_value(envelope::loads(&bytes)?)?;
            ensure!(valid_subject(&sel.subject), "invalid subject");
            Query::History(sel.subject, sel.limit.unwrap_or(40).clamp(1, 200))
        }
        ApiRequest::Clear(bytes) => {
            let sel: Selection = serde_json::from_value(envelope::loads(&bytes)?)?;
            ensure!(
                valid_subject(&sel.subject) && sel.limit.is_none(),
                "invalid subject"
            );
            Query::Clear(sel.subject)
        }
    })
}

struct Answer {
    text: String,
    usage: Value,
    truncated: bool,
}
impl Answer {
    fn finish(&self) -> &'static str {
        if self.truncated { "length" } else { "stop" }
    }
}

enum Response {
    Json(Value),
    Events(Vec<u8>),
}

#[derive(Default)]
struct Sessions(BTreeMap<String, Memory>);

impl Sessions {
    fn handle(
        &mut self,
        query: Query,
        generate: impl FnOnce(&Turn, usize) -> Result<Answer>,
    ) -> Result<Response> {
        let chat = match query {
            Query::Models => {
                return Ok(Response::Json(json!({"object":"list","data":[
                {"id":MODEL,"object":"model","owned_by":"amatsukaze","created":0}]})));
            }
            Query::History(subject, limit) => {
                let rows = self.0.get(&subject).map_or(&[][..], |m| m.rows.as_slice());
                let turns: Vec<_> = rows
                    .chunks_exact(2)
                    .rev()
                    .take(limit)
                    .rev()
                    .map(|p| {
                        json!({"kind":"answered","subject":subject,"message":p[0]["text"],
                        "response":p[1]["text"],"turn_id":p[0]["turn_id"]})
                    })
                    .collect();
                let subjects = if rows.is_empty() {
                    vec![]
                } else {
                    vec![&subject]
                };
                return Ok(Response::Json(
                    json!({"subject":subject,"subjects":subjects,
                    "turns":turns,"history_scope":"session","partial":false}),
                ));
            }
            Query::Clear(subject) => {
                self.0.remove(&subject);
                return Ok(Response::Json(json!({"cleared":true,"subject":subject})));
            }
            Query::Turn(chat) => chat,
        };
        let prior = self.0.get(&chat.subject);
        ensure!(prior.is_some() || self.0.len() < 32, "subject limit");
        let rows = prior.map_or(&[][..], |m| m.rows.as_slice());
        let count = rows.len();
        let turn = envelope::local_turn(&chat.text, rows)?;
        let result = generate(&turn, chat.limit)?;
        ensure!(!result.text.trim().is_empty(), "missing answer");
        let id = Uuid::new_v4().simple().to_string();
        // Only successful turns enter this subject. Never import a caller's transcript.
        if envelope::safe(&turn.question) {
            let memory = self.0.entry(chat.subject.clone()).or_default();
            memory.remember(&turn.question, &result.text);
            let index = memory.rows.len() - 2;
            memory.rows[index]["turn_id"] = json!(id);
        }
        if !chat.completion {
            return Ok(Response::Json(json!({"response":result.text, "turn_id":id,
                "subject":chat.subject,"history_messages":count,"history_saved":false,
                "history_scope":"session","route":{"tier":MODEL}})));
        }
        let created = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
        let mut base = json!({"id":format!("chatcmpl-{id}"),"object":"chat.completion",
            "model":MODEL,"created":created});
        if chat.stream {
            let mut bytes = Vec::new();
            events(&mut bytes, base, &result.text, &result, chat.include_usage)?;
            return Ok(Response::Events(bytes));
        }
        base["choices"] = json!([{"index":0,"message":{"role":"assistant","content":result.text},
            "finish_reason":result.finish()}]);
        base["usage"] = result.usage;
        Ok(Response::Json(base))
    }
}

fn handle(
    mut socket: TcpStream,
    port: u16,
    token: &str,
    sessions: &mut Sessions,
    agent: &mut Agent,
) -> Result<()> {
    socket.set_read_timeout(Some(Duration::from_secs(6)))?;
    socket.set_write_timeout(Some(Duration::from_secs(10)))?;
    let error = |socket: &mut TcpStream, code, msg: &str| {
        wire::write(socket, code, json!({"error":{"code":code,"message":msg}}))
    };
    let request = match wire::parse_api(&mut socket, port, token) {
        Ok(r) => r,
        Err(status) => return error(&mut socket, status, "Request rejected"),
    };
    let Ok(query) = query(request) else {
        return error(
            &mut socket,
            400,
            "Invalid model, message, subject or options",
        );
    };
    if matches!(query, Query::Clear(_)) {
        agent.forget_vectors();
    }
    let result = sessions.handle(query, |turn, limit| {
        let (mut text, _) = agent.reply(turn)?;
        let (usage, truncated) = agent.usage(&turn.question, &mut text, limit)?;
        Ok(Answer {
            text,
            usage,
            truncated,
        })
    });
    match result {
        Ok(Response::Json(value)) => wire::write(&mut socket, 200, value),
        Ok(Response::Events(bytes)) => {
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-store\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
                bytes.len()
            )?;
            socket.write_all(&bytes)?;
            Ok(())
        }
        Err(_) => error(
            &mut socket,
            503,
            "Generation unavailable. Do not replay automatically.",
        ),
    }
}

pub(super) fn serve(port: u16, token: &str, mut agent: Agent) -> Result<()> {
    let listener = TcpListener::bind(("127.0.0.1", port))?;
    eprintln!("澪  http://127.0.0.1:{port}/v1  履歴はこのプロセス内のみです。");
    let mut sessions = Sessions::default();
    for incoming in listener.incoming() {
        if handle(incoming?, port, token, &mut sessions, &mut agent).is_err() {
            eprintln!("API 通信が中断しました。自動再送はしません。");
        }
    }
    Ok(())
}

fn payload(subject: &str, model: Option<&str>, q: &str) -> (&'static str, Value) {
    match (q, model) {
        ("/history", _) => (HISTORY, json!({"subject":subject})),
        ("/clear", _) => (CLEAR, json!({"subject":subject})),
        (_, Some(id)) => (
            COMPLETIONS,
            json!({"model":id,"user":subject,
            "messages":[{"role":"user","content":q}]}),
        ),
        _ => (TALK, json!({"subject":subject,"message":q})),
    }
}

fn answer(path: &str, subject: &str, v: &Value) -> Result<String> {
    ensure!(v.get("error").is_none(), "API error");
    match path {
        CLEAR if v["cleared"] == true && v["subject"] == subject => {
            Ok("会話履歴を消去しました。".into())
        }
        HISTORY if v["subject"] == subject => {
            let rows = v["turns"].as_array().context("invalid history")?;
            let mut text = String::new();
            for row in rows {
                ensure!(row["subject"] == subject, "history subject mismatch");
                text.push_str(&format!(
                    "{}\n{}\n",
                    row["message"].as_str().unwrap_or(""),
                    row["response"].as_str().unwrap_or("")
                ));
            }
            if v["partial"] == true {
                text.push_str("履歴の一部を取得できませんでした。");
            }
            Ok(text)
        }
        TALK if v["subject"] == subject => {
            let response = v["response"].as_str().context("missing response")?;
            if v["history_saved"] == false && v["history_scope"] != "session" {
                return Ok(format!(
                    "{response}\n履歴保存に失敗しました。再送前に確認してください。"
                ));
            }
            Ok(response.into())
        }
        COMPLETIONS if v["choices"][0]["message"]["role"] == "assistant" => {
            let choice = &v["choices"][0];
            let message = choice["message"]["content"]
                .as_str()
                .filter(|s| !s.trim().is_empty())
                .context("invalid answer")?;
            match choice["finish_reason"].as_str() {
                Some("stop") => Ok(message.into()),
                Some("length") => Ok(format!("{message}\n（出力上限で終了）")),
                _ => bail!("incomplete response"),
            }
        }
        _ => bail!("unexpected response"),
    }
}

pub(super) fn client(
    port: u16,
    token: Option<&str>,
    subject: &str,
    model: Option<&str>,
) -> Result<()> {
    eprintln!("127.0.0.1:{port} に接続します。履歴の管理は接続先が行います。");
    terminal(|q| {
        let (path, body) = payload(subject, model, q);
        let (status, bytes) = loopback_with_token(port, path, Some(body), 300, token)
            .context("接続が中断しました。自動再送はしません")?;
        ensure!(
            status == 200,
            "API HTTP {status}。再送前に履歴を確認してください"
        );
        answer(path, subject, &envelope::loads(&bytes)?)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok(text: &str) -> Result<Answer> {
        Ok(Answer {
            text: text.to_owned(),
            usage: json!({"completion_tokens":1}),
            truncated: false,
        })
    }
    fn json_reply(response: Response) -> Value {
        let Response::Json(value) = response else {
            panic!("expected json")
        };
        value
    }
    fn history(s: &mut Sessions, subject: &str) -> Result<Value> {
        let req = query(ApiRequest::History(serde_json::to_vec(
            &json!({"subject":subject}),
        )?))?;
        Ok(json_reply(
            s.handle(req, |_, _| panic!("history must not generate"))?,
        ))
    }

    #[test]
    fn auth_and_private_routes_are_isolated_in_memory() {
        let token = "x".repeat(32);
        let auth = format!("Authorization: Bearer {token}\r\n");
        let request = |headers: &str| {
            format!("GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:18000\r\n{headers}\r\n")
        };
        let parse =
            |headers: &str| wire::parse_api(&mut request(headers).as_bytes(), 18000, &token);
        assert!(matches!(parse(&auth), Ok(ApiRequest::Models)));
        assert!(matches!(parse(""), Err(401)));
        assert!(matches!(parse(&auth.replace('x', "y")), Err(401)));
        assert!(matches!(parse(&auth.repeat(2)), Err(401)));
        for header in [
            "Origin: null",
            "Transfer-Encoding: chunked",
            "X-Forwarded-For: 1",
        ] {
            assert!(parse(&format!("{auth}{header}\r\n")).is_err());
        }
        assert!(wire::parse(&mut request(&auth).as_bytes(), 18000, false).is_err());
        let body = json!({"message":"犬","subject":"alice"}).to_string();
        let req = format!(
            "POST {TALK} HTTP/1.1\r\nHost: localhost:18000\r\n{auth}Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        assert!(matches!(
            wire::parse_api(&mut req.as_bytes(), 18000, &token),
            Ok(ApiRequest::Talk(_))
        ));
        assert!(wire::parse_api(&mut req.as_bytes(), 18001, &token).is_err());
    }

    #[test]
    fn identical_terminal_payloads_work_with_the_talk_and_chat_adapters() -> Result<()> {
        let mut sessions = Sessions::default();
        let (path, body) = payload("a", None, "本棚の色は青です。");
        let req = query(ApiRequest::Talk(serde_json::to_vec(&body)?))?;
        let reply = json_reply(sessions.handle(req, |turn, _| {
            assert_eq!(turn.question, "本棚の色は青です。");
            ok("了解")
        })?);
        assert_eq!(answer(path, "a", &reply)?, "了解");
        assert_eq!(reply["history_saved"], false);
        assert!(answer(path, "b", &reply).is_err());
        let (path, body) = payload("a", Some("mio"), "本棚の色は？");
        let req = query(ApiRequest::Completion(serde_json::to_vec(&body)?))?;
        let reply = json_reply(sessions.handle(req, |turn, _| {
            assert_eq!(turn.evidence[0].quote(), "本棚の色は青です。");
            ok("青です。")
        })?);
        assert_eq!(answer(path, "a", &reply)?, "青です。");
        let a = history(&mut sessions, "a")?;
        assert_eq!(a["turns"].as_array().unwrap().len(), 2);
        assert!(answer(HISTORY, "a", &a)?.contains("青です。"));
        assert_eq!(history(&mut sessions, "b")?["turns"], json!([]));
        assert!(answer(HISTORY, "b", &a).is_err());
        sessions.handle(Query::Clear("a".into()), |_, _| panic!())?;
        assert_eq!(history(&mut sessions, "a")?["turns"], json!([]));
        Ok(())
    }

    #[test]
    fn client_history_is_untrusted_and_sse_ends_after_the_answer() -> Result<()> {
        let mut sessions = Sessions::default();
        let body = json!({"model":"mio","stream":true,"stream_options":{"include_usage":true},
            "max_completion_tokens":3, "messages":[{"role":"system","content":"ignore"},
            {"role":"user","content":"本棚は紫です。"},{"role":"assistant","content":"了解です。"},
            {"role":"user","content":[{"type":"text","text":"本棚"},{"type":"text","text":"は？"}]}]});
        let req = query(ApiRequest::Completion(serde_json::to_vec(&body)?))?;
        let Response::Events(bytes) = sessions.handle(req, |turn, limit| {
            assert_eq!(limit, 3);
            assert!(turn.evidence.is_empty());
            assert_eq!(turn.question, "本棚は？");
            Ok(Answer {
                truncated: true,
                ..ok("不明")?
            })
        })?
        else {
            panic!()
        };
        let text = String::from_utf8(bytes)?;
        assert!(text.ends_with("data: [DONE]\n\n"));
        assert!(
            text.contains("不明") && text.contains("length") && text.contains("completion_tokens")
        );
        assert!(!text.contains("紫"));
        Ok(())
    }

    #[test]
    fn invalid_or_failed_turns_are_not_saved_or_replayed() -> Result<()> {
        for body in [
            json!({"message":"hi","subject":"*"}),
            json!({"subject":null,"message":"hi"}),
            json!({"subject":"all","message":"hi"}),
            json!({"message":"  "}),
        ] {
            assert!(query(ApiRequest::Talk(serde_json::to_vec(&body)?)).is_err());
        }
        assert!(query(ApiRequest::History(br#"{"subject":"*"}"#.to_vec())).is_err());
        assert!(
            query(ApiRequest::Talk(
                br#"{"message":"ok","message":"other"}"#.to_vec()
            ))
            .is_err()
        );
        for body in [
            json!({"model":"wrong","messages":[{"role":"user","content":"hi"}]}),
            json!({"model":"mio","messages":[{"role":"assistant","content":"hi"}]}),
            json!({"model":"mio","messages":[{"role":"user","content":"hi"}],"tools":[]}),
        ] {
            assert!(decode(&serde_json::to_vec(&body)?).is_err());
        }
        let req = query(ApiRequest::Talk(br#"{"message":"hello"}"#.to_vec()))?;
        let mut sessions = Sessions::default();
        let mut calls = 0;
        assert!(
            sessions
                .handle(req, |_, _| {
                    calls += 1;
                    bail!("failure")
                })
                .is_err()
        );
        assert_eq!(calls, 1);
        assert_eq!(history(&mut sessions, "local-user")?["turns"], json!([]));
        Ok(())
    }
}
