//! One HTTP request per connection for the private local provider and its test fixture.
use anyhow::Result;
use serde_json::Value;
use std::{
    io::{Read, Write},
    net::TcpStream,
};
use subtle::ConstantTimeEq;
const MAX_HEAD: usize = 16384;
const MAX_BODY: usize = 524288;

pub enum Request {
    Models,
    Completion(Vec<u8>),
    /// Enabled only by the loopback CLI receipt test.
    FailedIntake,
}
pub fn parse(reader: &mut impl Read, port: u16, demo: bool) -> std::result::Result<Request, u16> {
    match parse_inner(reader, port, if demo { Mode::Demo } else { Mode::Local })? {
        ApiRequest::Models => Ok(Request::Models),
        ApiRequest::Completion(body) => Ok(Request::Completion(body)),
        ApiRequest::Talk(_) if demo => Ok(Request::FailedIntake),
        _ => Err(404),
    }
}

enum Mode<'a> {
    Demo,
    Local,
    Individual,
    Portable(&'a str),
}

/// For the dedicated loopback-only individual. A dummy client header never
/// authorizes portable history, talk or clear requests.
pub fn parse_individual(reader: &mut impl Read, port: u16) -> std::result::Result<ApiRequest, u16> {
    parse_inner(reader, port, Mode::Individual)
}

pub enum ApiRequest {
    Mio,
    Models,
    Completion(Vec<u8>),
    Talk(Vec<u8>),
    History(Vec<u8>),
    Clear(Vec<u8>),
}

pub fn parse_api(
    reader: &mut impl Read,
    port: u16,
    token: &str,
) -> std::result::Result<ApiRequest, u16> {
    if token.is_empty() {
        return Err(401);
    }
    parse_inner(reader, port, Mode::Portable(token))
}

fn parse_inner(
    reader: &mut impl Read,
    port: u16,
    mode: Mode,
) -> std::result::Result<ApiRequest, u16> {
    let token = match mode {
        Mode::Portable(token) => Some(token),
        _ => None,
    };
    let mut buffer = [0; MAX_HEAD];
    let mut size = 0;
    let (start, n, route) = loop {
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
        let mut authorized = false;
        let mut local_header = false;
        for h in head.headers {
            let val = std::str::from_utf8(h.value).map_err(|_| 400_u16)?.trim();
            match h.name.to_ascii_lowercase().as_str() {
                "host" if host.replace(val).is_some() => return Err(404),
                "content-type" if content_type.replace(val).is_some() => return Err(400),
                "content-length" if length.replace(val).is_some() => return Err(400),
                "authorization"
                    if matches!(mode, Mode::Individual)
                        && !local_header
                        && val == "Bearer local" =>
                {
                    local_header = true
                }
                "authorization" if token.is_some() => {
                    let supplied = val.strip_prefix("Bearer ").ok_or(401u16)?;
                    if authorized
                        || !bool::from(
                            supplied
                                .as_bytes()
                                .ct_eq(token.unwrap_or_default().as_bytes()),
                        )
                    {
                        return Err(401);
                    }
                    authorized = true;
                }
                "authorization"
                | "proxy-authorization"
                | "origin"
                | "referer"
                | "x-real-ip"
                | "cf-connecting-ip"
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
        if token.is_some() && !authorized {
            return Err(401);
        }
        if head.method == Some("GET") && start == size && matches!(length, None | Some("0")) {
            return match head.path {
                Some("/v1/models") => Ok(ApiRequest::Models),
                Some("/v1/mio") if matches!(mode, Mode::Individual) => Ok(ApiRequest::Mio),
                _ => Err(404),
            };
        }
        if head.method != Some("POST") {
            return Err(404);
        }
        let route: fn(Vec<u8>) -> ApiRequest = match head.path {
            Some("/v1/chat/completions") => ApiRequest::Completion,
            Some("/v1/kamimusuhi/talk") if matches!(mode, Mode::Demo) || authorized => {
                ApiRequest::Talk
            }
            Some("/v1/kamimusuhi/history") if authorized => ApiRequest::History,
            Some("/v1/amatsukaze/clear") if authorized => ApiRequest::Clear,
            _ => return Err(404),
        };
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
        break (start, n, route);
    };
    if size - start > n {
        return Err(400);
    }
    let mut body = vec![0; n];
    body[..size - start].copy_from_slice(&buffer[start..size]);
    reader
        .read_exact(&mut body[size - start..])
        .map_err(|_| 400_u16)?;
    Ok(route(body))
}
pub fn write(stream: &mut TcpStream, status: u16, response: Value) -> Result<()> {
    let text = match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        _ => "Service Unavailable",
    };
    let body = serde_json::to_vec(&response)?;
    write!(
        stream,
        "HTTP/1.1 {status} {text}\r\nContent-Type: application/json\r\nConnection: close\r\nCache-Control: no-store\r\nx-should-retry: false\r\nContent-Length: {}\r\n\r\n",
        body.len()
    )?;
    stream.write_all(&body)?;
    Ok(())
}
