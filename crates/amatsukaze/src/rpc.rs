//! Narrow, single-request JSONL transport for local and remote model workers.
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::{
    io::{BufRead, BufReader, Read, Write},
    process::{Child, Command, Stdio},
    sync::mpsc::{self, Receiver, SyncSender},
    thread,
    time::{Duration, Instant},
};

struct Frame {
    body: Vec<u8>,
    done: SyncSender<std::io::Result<()>>,
}

// Never let a worker that stopped reading stdin hold the requesting thread.
// Only one frame can be in flight, and a timeout permanently closes the pipe.
fn send_frame(tx: &SyncSender<Frame>, body: Vec<u8>, deadline: Instant) -> Result<()> {
    let (done, written) = mpsc::sync_channel(1);
    tx.try_send(Frame { body, done })
        .map_err(|_| anyhow::anyhow!("worker input unavailable"))?;
    written
        .recv_timeout(deadline.saturating_duration_since(Instant::now()))
        .context("model write timed out or closed")??;
    Ok(())
}

pub struct Pipe {
    child: Child,
    tx: Option<SyncSender<Frame>>,
    rx: Receiver<Result<Value>>,
    wait: Duration,
    broken: bool,
}

impl Pipe {
    pub fn start(cmd: &mut Command, startup: u64, wait: u64) -> Result<(Self, Value)> {
        let mut child = cmd.stdout(Stdio::piped()).stdin(Stdio::piped()).spawn()?;
        let mut input = child.stdin.take().context("stdin")?;
        let (tx, frames) = mpsc::sync_channel::<Frame>(1);
        thread::spawn(move || {
            while let Ok(frame) = frames.recv() {
                let result = input.write_all(&frame.body).and_then(|_| input.flush());
                let failed = result.is_err();
                if frame.done.send(result).is_err() || failed {
                    break;
                }
            }
        });
        let output = child.stdout.take().context("stdout")?;
        let (sender, rx) = mpsc::sync_channel(1);
        thread::spawn(move || {
            let mut input = BufReader::new(output);
            loop {
                let mut buf = vec![];
                if (&mut input)
                    .take(262145)
                    .read_until(b'\n', &mut buf)
                    .is_err()
                    || buf.len() > 262144
                    || buf.last() != Some(&b'\n')
                {
                    break;
                }
                if sender
                    .send(crate::envelope::loads(&buf).context("invalid worker record"))
                    .is_err()
                {
                    break;
                }
            }
        });
        let mut pipe = Self {
            child,
            tx: Some(tx),
            rx,
            wait: Duration::from_secs(wait),
            broken: true,
        };
        let ready = pipe
            .rx
            .recv_timeout(Duration::from_secs(startup))
            .context("model failed to start")??;
        ensure!(ready["ready"] == true, "worker not ready");
        pipe.broken = false;
        Ok((pipe, ready))
    }
    pub fn request(&mut self, row: &Value) -> Result<Value> {
        ensure!(!self.broken, "channel closed");
        let mut body = serde_json::to_vec(row)?;
        ensure!(body.len() < 65535, "message too large");
        body.push(b'\n');
        self.broken = true;
        let deadline = Instant::now() + self.wait;
        let result = (|| -> Result<Value> {
            send_frame(self.tx.as_ref().context("stdin")?, body, deadline)?;
            let reply = self
                .rx
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .context("no reply from model")??;
            ensure!(reply.is_object(), "invalid reply");
            Ok(reply)
        })();
        let result = match result {
            Ok(reply) => reply,
            Err(error) => {
                self.tx.take();
                let _ = self.child.kill();
                let _ = self.child.wait();
                return Err(error);
            }
        };
        self.broken = false;
        if result.get("error").is_some() {
            bail!("model returned an error");
        }
        Ok(result)
    }
}
impl Drop for Pipe {
    fn drop(&mut self) {
        self.tx.take();
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(6) {
            if matches!(self.child.try_wait(), Ok(Some(_))) {
                return;
            }
            thread::sleep(Duration::from_millis(25));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(test)]
#[test]
fn blocked_write_does_not_consume_a_second_timeout_or_retry() {
    let (tx, frames) = mpsc::sync_channel(1);
    let err = send_frame(&tx, vec![1], Instant::now()).unwrap_err();
    assert!(err.to_string().contains("model write"));
    let frame = frames.try_recv().unwrap();
    assert_eq!(frame.body, vec![1]);
    assert!(frame.done.send(Ok(())).is_err());
    assert!(frames.try_recv().is_err());
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use serde_json::json;

    fn simulated(fixture: &'static str) -> Result<Pipe> {
        let mut command = Command::new("/bin/sh");
        command.env_clear().arg("-c").arg(fixture);
        Ok(Pipe::start(&mut command, 2, 2)?.0)
    }

    #[test]
    fn truncated_output_quarantines_the_worker() -> Result<()> {
        let mut broken =
            simulated(r#"echo '{"ready":true}'; read -r line; printf '{"answer":"断片'; exit 1"#)?;
        assert!(broken.request(&json!({"question":"test"})).is_err());
        assert!(
            broken
                .request(&json!({}))
                .unwrap_err()
                .to_string()
                .contains("channel closed")
        );
        let mut fresh =
            simulated(r#"echo '{"ready":true}'; read -r line; echo '{"answer":"新規"}'"#)?;
        assert_eq!(fresh.request(&json!({}))?, json!({"answer":"新規"}));
        Ok(())
    }
    #[test]
    fn a_worker_must_start_cleanly_and_return_one_unambiguous_object() -> Result<()> {
        assert!(simulated("echo '{}'").is_err());
        assert!(simulated("echo '[]'").is_err());
        let mut dup = simulated(
            r#"echo '{"ready":true}'; read -r line; echo '{"answer":"a","answer":"b"}'"#,
        )?;
        assert!(dup.request(&json!({})).is_err());
        Ok(())
    }
}
