//! Local-only process and browser support for end-to-end tests and the desktop launcher.
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::{
    io::{Read, Write},
    net::TcpStream,
    process::Child,
    time::Duration,
};
#[cfg(feature = "browser")]
pub mod browser;
pub mod wire;

/// One bounded request. The caller owns the HTTP status policy and JSON decoder.
pub fn loopback(
    port: u16,
    path: &str,
    body: Option<Value>,
    timeout: u64,
) -> Result<(u16, Vec<u8>)> {
    loopback_with_token(port, path, body, timeout, None)
}

pub fn loopback_with_token(
    port: u16,
    path: &str,
    body: Option<Value>,
    timeout: u64,
    token: Option<&str>,
) -> Result<(u16, Vec<u8>)> {
    let mut auth = String::new();
    if let Some(token) = token {
        ensure!(
            !token.is_empty() && token.bytes().all(|b| b.is_ascii_graphic()),
            "invalid credential"
        );
        auth = format!("Authorization: Bearer {token}\r\n");
    }
    ensure!(
        path.starts_with('/') && !path.chars().any(|c| c.is_control() || c.is_whitespace()),
        "invalid path"
    );
    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    stream.set_write_timeout(Some(Duration::from_secs(8)))?;
    stream.set_read_timeout(Some(Duration::from_secs(timeout)))?;
    let method = if body.is_some() { "POST" } else { "GET" };
    let payload = body.map(|v| v.to_string()).unwrap_or_default();
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{auth}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    )?;
    let mut bytes = vec![];
    stream.take(4_194_305).read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= 4_194_304, "unexpectedly large reply");
    let mut slots = [httparse::EMPTY_HEADER; 64];
    let mut response = httparse::Response::new(&mut slots);
    let httparse::Status::Complete(n) = response.parse(&bytes)? else {
        bail!("incomplete http");
    };

    let status = response.code.context("missing HTTP status")?;
    Ok((status, bytes.split_off(n)))
}

/// Give an owned resident time to flush its journal, then always reap it.
pub fn stop(child: &mut Child) {
    if matches!(child.try_wait(), Ok(Some(_))) {
        return;
    }
    #[cfg(unix)]
    {
        let _ = std::process::Command::new("/bin/kill")
            .arg("-TERM")
            .arg(child.id().to_string())
            .status();
        for _ in 0..80 {
            if matches!(child.try_wait(), Ok(Some(_))) {
                return;
            }
            std::thread::sleep(Duration::from_millis(75));
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}
