//! Stateless loopback model. The second answer needs an exact dialogue pair with evidence.
use super::*;
use kamimusuhi_local::wire::{Request, parse, write};
use std::net::TcpStream;
use std::thread::JoinHandle;
pub const MODEL: &str = "local-fixture";
pub const FIRST: &str = "本棚のラベルは薄明色です。";
pub const ANSWER: &str = "本棚のラベルを確認しました。";
pub const SECOND: &str = "本棚のラベルをもう一度確認してください。";
pub const OTHER: &str = "別の会話を始めます。";
pub const RECALL: &str = "履歴には「薄明色」と書かれています。";
pub const FIXTURE: &str = "これはローカルの動作確認用の固定応答です。";
pub fn rejected() -> Value {
    json!({"error":"intake_unavailable","task_id":"tabc12x","dispatched":false,"detail":"operator-only fixture"})
}
fn answer(v: &Value) -> Result<&'static str> {
    ensure!(v["model"] == MODEL, "wrong model");
    let messages = v["messages"].as_array().context("messages")?;
    let prompt = messages.last().context("empty messages")?["content"]
        .as_str()
        .context("prompt")?;
    let history: Vec<Value> = messages
        .get(1)
        .and_then(|m| m["content"].as_str())
        .and_then(|s| s.split_once("[CONVERSATION_HISTORY]\n"))
        .and_then(|(_, h)| h.lines().next())
        .map(serde_json::from_str)
        .transpose()?
        .unwrap_or_default();
    Ok(if prompt.contains(OTHER) {
        if history.is_empty()
            && messages
                .iter()
                .all(|m| !m["content"].as_str().unwrap_or_default().contains(FIRST))
        {
            "別の会話です。"
        } else {
            "mixed subjects"
        }
    } else if prompt.contains(SECOND) {
        if history
            .iter()
            .map(|h| h["text"].as_str())
            .eq([Some(FIRST), Some(ANSWER)])
            && history
                .iter()
                .all(|h| h["evidence_id"].as_str().is_some_and(|id| !id.is_empty()))
        {
            RECALL
        } else {
            "missing history"
        }
    } else if prompt.contains(FIRST) {
        ANSWER
    } else if prompt == "proxy-check" {
        "proxy-ok"
    } else {
        FIXTURE
    })
}
fn handle(mut stream: TcpStream, port: u16) -> Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(4)))?;
    stream.set_write_timeout(Some(Duration::from_secs(4)))?;
    let bad = json!({"error":"unexpected test request"});
    match parse(&mut stream, port, true) {
        Err(code) => write(&mut stream, code, bad),
        Ok(Request::Models) => write(
            &mut stream,
            200,
            json!({"object":"list","data":[{"object":"model","id":MODEL}]}),
        ),
        Ok(Request::FailedIntake) => write(&mut stream, 503, rejected()),
        Ok(Request::Completion(body)) => {
            let Ok(text) = serde_json::from_slice(&body)
                .map_err(anyhow::Error::from)
                .and_then(|v| answer(&v))
            else {
                return write(&mut stream, 400, bad);
            };
            write(
                &mut stream,
                200,
                json!({"object":"chat.completion","id":"fixture","model":MODEL,
                "choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":text}}],
                "usage":{"prompt_tokens":50,"completion_tokens":12,"total_tokens":62}}),
            )
        }
    }
}
pub struct Provider {
    pub port: u16,
    stop: Arc<AtomicBool>,
    server: Option<JoinHandle<()>>,
}
impl Provider {
    pub fn start() -> Result<Self> {
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let port = listener.local_addr()?.port();
        let stop = Arc::new(AtomicBool::new(false));
        let done = stop.clone();
        let server = thread::spawn(move || {
            for s in listener.incoming() {
                if done.load(Ordering::Acquire) {
                    break;
                }
                if let Ok(stream) = s {
                    let _ = handle(stream, port);
                }
            }
        });
        Ok(Self {
            port,
            stop,
            server: Some(server),
        })
    }
}
impl Drop for Provider {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let _ = TcpStream::connect(("127.0.0.1", self.port));
        if let Some(h) = self.server.take() {
            let _ = h.join();
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn history_is_required() -> Result<()> {
        let pair = json!([{"text":FIRST,"evidence_id":"a"},{"text":ANSWER,"evidence_id":"b"}]);
        let turn = |h: &Value, prompt: &str| json!({"model":MODEL,"messages":[{},{"content":format!("[CONVERSATION_HISTORY]\n{h}\n")},{"content":prompt}]});
        assert_eq!(answer(&turn(&pair, SECOND))?, RECALL);
        assert_eq!(answer(&turn(&pair, OTHER))?, "mixed subjects");
        assert_eq!(answer(&turn(&json!([]), OTHER))?, "別の会話です。");
        assert_ne!(answer(&turn(&json!([]), SECOND))?, RECALL);
        let mut invalid = pair;
        invalid[1]["evidence_id"] = Value::Null;
        assert_ne!(answer(&turn(&invalid, SECOND))?, RECALL);
        Ok(())
    }
}
