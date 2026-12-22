//! The only public listener. A chat completion is one new user utterance,
//! regardless of how often a client echoes its own transcript.
use crate::{
    envelope,
    mio::MODEL,
    resident::Mio,
    router::{self, Router},
};
use anyhow::{Context, Result, ensure};
use kamimusuhi_core::ids::{IdGenerator, RandomIdGenerator};
use kamimusuhi_local::wire::{self, ApiRequest as Request, write};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    io::{ErrorKind, Write},
    net::{TcpListener, TcpStream},
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Completion {
    model: String,
    messages: Vec<Message>,
    user: Option<String>,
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
    route: bool,
    subject: String,
    text: String,
    stream: bool,
    include_usage: bool,
    limit: usize,
}

fn decode(bytes: &[u8]) -> Result<Chat> {
    let request: Completion = serde_json::from_value(envelope::loads(bytes)?)?;
    let route = request.model == router::MODEL;
    ensure!(route || request.model == MODEL, "unknown model");
    ensure!(
        !route || request.messages.len() == 1,
        "standalone requests only"
    );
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
    let subject = request.user.unwrap_or_else(|| "default".into());
    ensure!(
        (1..=80).contains(&subject.len())
            && subject
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c)),
        "invalid user"
    );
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
    if route {
        let normalized = envelope::normalize(text.trim());
        ensure!(
            !normalized.starts_with('/')
                && !envelope::sensitive(&normalized)
                && !envelope::instruction(&normalized)
                && !text
                    .chars()
                    .any(|c| c.is_control() && !matches!(c, '\n' | '\r' | '\t')),
            "unshareable input"
        );
    }
    Ok(Chat {
        route,
        subject,
        text,
        stream: request.stream,
        include_usage: request.stream_options.is_some_and(|o| o.include_usage),
        limit: request.max_tokens.unwrap_or(usize::MAX),
    })
}

fn error(socket: &mut TcpStream, code: u16, message: &str) -> Result<()> {
    let kind = if code >= 500 {
        "server_error"
    } else {
        "invalid_request_error"
    };
    write(
        socket,
        code,
        json!({"error":{"message":message,"type":kind,"code":code,"param":null}}),
    )
}

fn finish(trace: &Value) -> &'static str {
    if trace["truncated"] == true
        || trace["route"] == "local_partial"
        || trace["axiom"]["stop"] == "length"
    {
        "length"
    } else {
        "stop"
    }
}

fn events(
    out: &mut impl Write,
    mut base: Value,
    answer: &str,
    trace: &Value,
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
    send(json!({}), json!(finish(trace)))?;
    if usage {
        base["choices"] = json!([]);
        base["usage"] = trace["usage"].clone();
        write!(out, "data: {base}\n\n")?;
    }
    out.write_all(b"data: [DONE]\n\n")?;
    Ok(())
}

enum Job {
    Chat(Chat),
    Status(Value),
}

type Dispatch = std::sync::mpsc::SyncSender<(TcpStream, Job)>;

fn enqueue(tx: &Dispatch, socket: TcpStream, job: Job) -> Result<()> {
    if let Err(e) = tx.try_send((socket, job)) {
        let (mut socket, _) = match e {
            std::sync::mpsc::TrySendError::Full(job)
            | std::sync::mpsc::TrySendError::Disconnected(job) => job,
        };
        return error(&mut socket, 503, "Router busy. Request was not dispatched.");
    }
    Ok(())
}

fn status(mut socket: TcpStream, mut value: Value, router: Option<&Router>) -> Result<()> {
    value["router"] = match router {
        None => json!({"state":"disabled"}),
        Some(r) => r
            .inspect()
            .map(|s| json!(s))
            .unwrap_or_else(|_| json!({"state":"unavailable","host":"gateway"})),
    };
    write(&mut socket, 200, value)
}

fn handle(
    mut socket: TcpStream,
    port: u16,
    mio: &mut Mio,
    router: Option<&Router>,
    dispatch: Option<&Dispatch>,
) -> Result<()> {
    socket.set_read_timeout(Some(Duration::from_secs(6)))?;
    socket.set_write_timeout(Some(Duration::from_secs(6)))?;
    let bytes = match wire::parse_individual(&mut socket, port) {
        Ok(Request::Models) => {
            let mut data =
                vec![json!({"id":MODEL,"object":"model","created":0,"owned_by":"amatsukaze"})];
            if router.is_some() {
                data.push(
                    json!({"id":router::MODEL,"object":"model","created":0,"owned_by":"gateway"}),
                );
            }
            return write(&mut socket, 200, json!({"object":"list","data":data}));
        }
        Ok(Request::Mio) => {
            return match mio.status() {
                Ok(v) => match dispatch {
                    Some(tx) => enqueue(tx, socket, Job::Status(v)),
                    None => status(socket, v, router),
                },
                Err(_) => error(&mut socket, 503, "Individual state unavailable"),
            };
        }
        Ok(Request::Completion(b)) => b,
        Err(400) => return error(&mut socket, 400, "Invalid HTTP request"),
        _ => return error(&mut socket, 404, "Route unavailable"),
    };
    let Ok(chat) = decode(&bytes) else {
        return error(
            &mut socket,
            400,
            "Use mio with text ending in user, or kamimusuhi with one shareable user message",
        );
    };
    // The external request never borrows Mio. One worker can block on
    // upstream latency without stopping local chat or delivery receipts.
    if chat.route || chat.text.trim() == "/router" {
        let Some(router) = router else {
            return error(&mut socket, 400, "Router disabled. Start with --gateway.");
        };
        if let Some(tx) = dispatch {
            return enqueue(tx, socket, Job::Chat(chat));
        }
        return routed(socket, chat, router);
    }
    let Ok((reply, trace)) = mio.turn(&chat.subject, &chat.text, chat.limit) else {
        return error(
            &mut socket,
            503,
            "Turn failed or writeback unverified. Do not automatically resend.",
        );
    };
    respond(
        socket,
        chat,
        reply.turn_id.to_string(),
        reply.response,
        trace,
    )
}

fn routed(mut socket: TcpStream, chat: Chat, router: &Router) -> Result<()> {
    let Ok((answer, trace)) = router.reply(&chat.text, chat.limit, chat.route) else {
        return error(
            &mut socket,
            503,
            "Router unavailable or response unverified. Do not automatically resend.",
        );
    };
    respond(
        socket,
        chat,
        RandomIdGenerator.next_id().to_string(),
        answer,
        trace,
    )
}

fn respond(
    mut socket: TcpStream,
    chat: Chat,
    id: String,
    answer: String,
    trace: Value,
) -> Result<()> {
    let created = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let model = if chat.route { router::MODEL } else { MODEL };
    let mut base = json!({"id":format!("chatcmpl-{id}"),"model":model,"created":created});
    if chat.route {
        base["kamimusuhi_route"] = trace["kamimusuhi_route"].clone();
    }
    if chat.stream {
        socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n")?;
        events(&mut socket, base, &answer, &trace, chat.include_usage)
    } else {
        base["object"] = json!("chat.completion");
        base["usage"] = trace["usage"].clone();
        base["choices"] = json!([{"index":0,"finish_reason":finish(&trace),
            "message":{"role":"assistant","content":answer}}]);
        write(&mut socket, 200, base)
    }
}

pub fn serve(
    listener: TcpListener,
    mio: &mut Mio,
    router: Option<&Router>,
    host: Option<&crate::host::Host>,
    exit: &AtomicBool,
) -> Result<()> {
    let port = listener.local_addr()?.port();
    listener.set_nonblocking(true)?;
    thread::scope(|scope| {
        let dispatch = router.map(|gateway| {
            let (tx, rx) = std::sync::mpsc::sync_channel(1);
            scope.spawn(move || {
                for (socket, job) in rx {
                    let result = match job {
                        Job::Chat(chat) => routed(socket, chat, gateway),
                        Job::Status(value) => status(socket, value, Some(gateway)),
                    };
                    if result.is_err() {
                        eprintln!("ルーター応答を送信できませんでした。自動再送はしていません。");
                    }
                }
            });
            tx
        });
        while !exit.load(Ordering::Relaxed) {
            if let Some(host) = host {
                host.poll(mio)?;
            }
            match listener.accept() {
                Ok((stream, _)) => {
                    stream.set_nonblocking(false)?;
                    if handle(stream, port, mio, router, dispatch.as_ref()).is_err() {
                        eprintln!("API 応答を送信できませんでした。自動再送はしていません。");
                    }
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(15))
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            }
        }
        Ok(())
    })
}

#[cfg(test)]
pub(crate) mod tests;
