//! Local text completion endpoint. No ambient browser access, proxy hops,
//! arbitrary tool calls, or parallel requests into a recurrent model.
use crate::{
    agent::Agent,
    envelope::{self, Turn},
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    io::Read,
    net::{TcpListener, TcpStream},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

pub const MODEL: &str = "amatsukaze";
use kamimusuhi_local::wire::{self, write};
enum Request {
    Models,
    Completion(Turn),
}
fn decode(body: &[u8]) -> Result<Turn> {
    let v = envelope::loads(body)?;
    ensure!(
        v["model"] == MODEL
            && v.get("stream").is_none_or(|s| s == false)
            && v.get("n").is_none_or(|n| n.as_u64() == Some(1))
            && [
                "tools",
                "functions",
                "tool_choice",
                "function_call",
                "response_format"
            ]
            .iter()
            .all(|k| v[*k].is_null()),
        "unsupported completion"
    );
    envelope::parse(&v["messages"])
}
fn parse(reader: &mut impl Read, port: u16) -> std::result::Result<Request, u16> {
    match wire::parse(reader, port, false)? {
        wire::Request::Models => Ok(Request::Models),
        wire::Request::Completion(body) => {
            Ok(Request::Completion(decode(&body).map_err(|_| 400_u16)?))
        }
        wire::Request::FailedIntake => Err(404),
    }
}
type Trace = Arc<Mutex<Option<Value>>>;
fn finish(record: &Value) -> &'static str {
    if record["route"] == "local_partial" || record["axiom"]["stop"] == "length" {
        "length"
    } else {
        "stop"
    }
}
fn handle(
    mut s: TcpStream,
    port: u16,
    agent: &mut Agent,
    trace: &Trace,
    diagnostics: bool,
) -> Result<()> {
    s.set_read_timeout(Some(Duration::from_secs(6)))?;
    s.set_write_timeout(Some(Duration::from_secs(6)))?;
    match parse(&mut s, port) {
        Err(404) => write(&mut s, 404, json!({"error":"not_found"})),
        Err(_) => write(&mut s, 400, json!({"error":"invalid_text_request"})),
        Ok(Request::Models) => write(
            &mut s,
            200,
            json!({"object":"list","data":[{"id":MODEL,"object":"model"}]}),
        ),
        Ok(Request::Completion(turn)) => {
            let Ok((answer, record)) = agent.reply(&turn) else {
                eprintln!("Fusion 推論失敗。入力や診断の詳細は出力しません。");
                return write(&mut s, 503, json!({"error":"inference_failed"}));
            };
            if diagnostics {
                eprintln!("{record}");
            }
            let reason = finish(&record);
            if let Ok(mut slot) = trace.lock() {
                *slot = Some(record);
            }
            let now = SystemTime::now().duration_since(UNIX_EPOCH)?;
            write(
                &mut s,
                200,
                json!({"id":format!("chatcmpl-{:x}",now.as_nanos()),"object":"chat.completion",
                "created":now.as_secs(),"model":MODEL,"choices":[{"index":0,"finish_reason":reason,
                "message":{"role":"assistant","content":answer}}]}),
            )
        }
    }
}

pub struct Provider {
    pub port: u16,
    #[cfg(unix)]
    selector: Option<crate::shortlist::Local>,
    trace: Trace,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}
impl Provider {
    pub fn selector(&self) -> Option<std::path::PathBuf> {
        #[cfg(unix)]
        return self.selector.as_ref().map(crate::shortlist::Local::path);
        #[cfg(not(unix))]
        None
    }
    pub fn selections(&self) -> usize {
        #[cfg(unix)]
        return self
            .selector
            .as_ref()
            .map_or(0, crate::shortlist::Local::requests);
        #[cfg(not(unix))]
        0
    }
    pub fn start(agent: Agent, port: u16, diagnostics: bool, semantic: bool) -> Result<Self> {
        let server =
            TcpListener::bind(("127.0.0.1", port)).context("Fusion のポートを使用できません")?;
        let port = server.local_addr()?.port();
        let trace = Arc::new(Mutex::new(None));
        let stop = Arc::new(AtomicBool::new(false));
        let (halt, log) = (stop.clone(), trace.clone());
        let agent = Arc::new(Mutex::new(agent));
        #[cfg(unix)]
        let selector = semantic
            .then(|| crate::shortlist::Local::start(agent.clone(), diagnostics))
            .transpose()?;
        #[cfg(not(unix))]
        let _ = semantic;
        let worker = thread::Builder::new()
            .name("mio-local".into())
            .stack_size(8 * 1024 * 1024)
            .spawn(move || {
                while let Ok((stream, _)) = server.accept() {
                    if halt.load(Ordering::Acquire) {
                        break;
                    }
                    let Ok(mut model) = agent.lock() else {
                        break;
                    };
                    let _ = handle(stream, port, &mut model, &log, diagnostics);
                }
            })?;
        Ok(Self {
            port,
            #[cfg(unix)]
            selector,
            trace,
            stop,
            worker: Some(worker),
        })
    }
    pub fn take_trace(&self) -> Option<Value> {
        self.trace.lock().ok()?.take()
    }
    pub fn healthy(&self) -> bool {
        self.worker.as_ref().is_some_and(|w| !w.is_finished())
    }
}
impl Drop for Provider {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let _ = TcpStream::connect(("127.0.0.1", self.port));
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const BODY: &str =
        r#"{"model":"amatsukaze","messages":[{"role":"user","content":"こんにちは"}]}"#;
    fn packet(headers: &str, body: &str) -> String {
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost:18764\r\nContent-Type: application/json\r\n{headers}Content-Length: {}\r\n\r\n{body}",
            body.len()
        )
    }
    #[test]
    fn completion_metadata() {
        assert_eq!(
            finish(&json!({"route":"local_draft","writer":{"stop":"eos"}})),
            "stop"
        );
        assert_eq!(
            finish(&json!({"route":"local_partial","writer":{"stop":"time"}})),
            "length"
        );
        assert_eq!(
            finish(&json!({"route":"axiom","axiom":{"stop":"length"}})),
            "length"
        );
    }
    #[test]
    fn boundary() {
        assert!(matches!(
            parse(&mut packet("", BODY).as_bytes(), 18764),
            Ok(Request::Completion(_))
        ));
        for h in [
            "Host: localhost:18764",
            "Origin: null",
            "Sec-Fetch-Site: same-origin",
            "Authorization: test",
            "Transfer-Encoding: chunked",
            "Content-Length: 2",
            "X-Forwarded-For: 127.0.0.1",
            "Expect: 100-continue",
        ] {
            assert!(
                parse(&mut packet(&format!("{h}\r\n"), BODY).as_bytes(), 18764).is_err(),
                "{h}"
            );
        }
        assert!(parse(&mut packet("", BODY).as_bytes(), 8877).is_err());
        for key in [
            r#""model":"amatsukaze""#,
            r#""stream":true"#,
            r#""n":true"#,
            r#""tools":[] "#,
            r#""n":2"#,
            r#""messages":null"#,
        ] {
            let body = format!("{{{key},{}", &BODY[1..]);
            assert!(decode(body.as_bytes()).is_err(), "{key}");
        }
        assert!(decode(br#"{"model":"amatsukaze","messages":[{"role":"user","content":"a","content":"b"}]}"#).is_err());
    }
}
