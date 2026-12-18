//! One HTTP request per connection for the private local provider and its test fixture.
use anyhow::Result;
use serde_json::Value;
use std::{
    io::{Read, Write},
    net::TcpStream,
};
const MAX_HEAD: usize = 16384;
const MAX_BODY: usize = 524288;

pub enum Request {
    Models,
    Completion(Vec<u8>),
    /// Enabled only by the loopback CLI receipt test.
    FailedIntake,
}
pub fn parse(reader: &mut impl Read, port: u16, demo: bool) -> std::result::Result<Request, u16> {
    let mut buffer = [0; MAX_HEAD];
    let mut size = 0;
    let (start, n, intake) = loop {
        let mut slots = [httparse::EMPTY_HEADER; 48];
        let mut head = httparse::Request::new(&mut slots);
        let n = reader.read(&mut buffer[size..]).map_err(|_| 400_u16)?;
        if n == 0 {
            return Err(400);
        }
        size += n;
        let state = head.parse(&buffer[..size]).map_err(|_| 400_u16)?;
        let httparse::Status::Complete(start) = state else {
            continue;
        };
        let mut host = None;
        let mut content_type = None;
        let mut length = None;
        for h in head.headers {
            let val = std::str::from_utf8(h.value).map_err(|_| 400_u16)?.trim();
            match h.name.to_ascii_lowercase().as_str() {
                "host" if host.replace(val).is_some() => return Err(404),
                "content-type" if content_type.replace(val).is_some() => return Err(400),
                "content-length" if length.replace(val).is_some() => return Err(400),
                "authorization"
                | "proxy-authorization"
                | "origin"
                | "sec-fetch-site"
                | "transfer-encoding"
                | "forwarded"
                | "x-forwarded-for"
                | "x-forwarded-host"
                | "upgrade"
                | "expect" => return Err(404),
                _ => {}
            }
        }
        if host != Some(&format!("127.0.0.1:{port}")) && host != Some(&format!("localhost:{port}"))
        {
            return Err(404);
        }
        if head.method == Some("GET")
            && head.path == Some("/v1/models")
            && start == size
            && matches!(length, None | Some("0"))
        {
            return Ok(Request::Models);
        }
        let intake = demo && head.path == Some("/v1/kamimusuhi/talk");
        if head.method != Some("POST") || !(intake || head.path == Some("/v1/chat/completions")) {
            return Err(404);
        }
        if !content_type.is_some_and(|s| {
            s.split(';')
                .next()
                .is_some_and(|x| x.trim().eq_ignore_ascii_case("application/json"))
        }) {
            return Err(400);
        }
        let n = length
            .filter(|s| s.bytes().all(|c| c.is_ascii_digit()))
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0 && n <= MAX_BODY)
            .ok_or(400_u16)?;
        break (start, n, intake);
    };
    if size - start > n {
        return Err(400);
    }
    let mut body = vec![0; n];
    body[..size - start].copy_from_slice(&buffer[start..size]);
    reader
        .read_exact(&mut body[size - start..])
        .map_err(|_| 400_u16)?;
    Ok(if intake {
        Request::FailedIntake
    } else {
        Request::Completion(body)
    })
}
pub fn write(stream: &mut TcpStream, status: u16, response: Value) -> Result<()> {
    let text = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        _ => "Service Unavailable",
    };
    let body = serde_json::to_vec(&response)?;
    write!(
        stream,
        "HTTP/1.1 {status} {text}\r\nContent-Type: application/json\r\nConnection: close\r\nCache-Control: no-store\r\nContent-Length: {}\r\n\r\n",
        body.len()
    )?;
    stream.write_all(&body)?;
    Ok(())
}
