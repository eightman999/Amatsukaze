use anyhow::{Context, Result, bail, ensure};
use std::{
    io::{Read, Seek, Write},
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

/// A bounded local CLI invocation. Use a private file for stdout so a full
/// pipe cannot deadlock the timeout. Only the compiled-in tools call this.
pub fn capture(command: &mut Command, input: &[u8], seconds: u64, limit: u64) -> Result<Vec<u8>> {
    ensure!(input.len() <= 16384, "oversized tool input");
    let mut file = tempfile::tempfile()?;
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(file.try_clone()?)
        .stderr(Stdio::null())
        .spawn()?;
    let mut stdin = child.stdin.take().context("no stdin")?;
    let data = input.to_vec();
    let writer = thread::spawn(move || stdin.write_all(&data));
    let start = Instant::now();
    let result = loop {
        if let Some(s) = child.try_wait()? {
            break s;
        }
        if start.elapsed() > Duration::from_secs(seconds) || file.metadata()?.len() > limit {
            let _ = child.kill();
            let _ = child.wait();
            bail!("local tool limit exceeded");
        }
        thread::sleep(Duration::from_millis(3));
    };
    writer
        .join()
        .map_err(|_| anyhow::anyhow!("writer thread"))??;
    ensure!(
        result.success() && file.metadata()?.len() <= limit,
        "local tool failed"
    );
    file.rewind()?;
    let mut out = vec![];
    file.take(limit).read_to_end(&mut out)?;
    Ok(out)
}
