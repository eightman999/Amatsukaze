//! Private bridge for resident chat --quiet. All writes terminate at the
//! same process and the socket is inside the individual directory (0700).
use crate::{envelope, resident::Mio};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    io::{BufRead, BufReader, ErrorKind, Read, Write},
    os::unix::{
        fs::FileTypeExt,
        net::{UnixListener, UnixStream},
    },
    path::{Path, PathBuf},
    time::Duration,
};
const SOCKET: &str = "dialogue.sock";
const MAX: u64 = 128 * 1024;
pub struct Host {
    listener: UnixListener,
    path: PathBuf,
}
impl Host {
    pub fn bind(dir: &Path) -> Result<Self> {
        let path = dir.join(SOCKET);
        if path.try_exists()? {
            ensure!(
                path.symlink_metadata()?.file_type().is_socket()
                    && UnixStream::connect(&path).is_err(),
                "occupied socket"
            );
            std::fs::remove_file(&path)?;
        }
        let listener = UnixListener::bind(&path)?;
        listener.set_nonblocking(true)?;
        Ok(Self { listener, path })
    }
    pub fn poll(&self, mio: &mut Mio) -> Result<()> {
        match self.listener.accept() {
            Ok((mut socket, _)) => {
                let result = (|| -> Result<Value> {
                    socket.set_nonblocking(false)?;
                    socket.set_read_timeout(Some(Duration::from_secs(3)))?;
                    socket.set_write_timeout(Some(Duration::from_secs(5)))?;
                    let mut buf = Vec::new();
                    BufReader::new((&socket).take(MAX + 1)).read_until(b'\n', &mut buf)?;
                    ensure!(
                        buf.len() <= MAX as usize && buf.last() == Some(&b'\n'),
                        "frame"
                    );
                    let frame = envelope::loads(&buf)?;
                    let subject = frame["subject"].as_str().context("subject")?;
                    mio.host_frame(subject, &frame["request"])
                })();
                let reply = result.unwrap_or_else(|_| json!({"error":"MIO_HOST_FAILED"}));
                let _ = writeln!(socket, "{reply}");
            }
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => {}
            Err(e) => return Err(e.into()),
        }
        Ok(())
    }
}
impl Drop for Host {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

pub fn client(mut args: impl Iterator<Item = String>) -> Result<()> {
    let mut subject = None;
    let mut path = None;
    while let Some(opt) = args.next() {
        match opt.as_str() {
            "--dir" => path = args.next().map(PathBuf::from),
            "--subject" => subject = args.next(),
            "--privacy" => {
                args.next().context("privacy")?;
            }
            "--quiet" => {}
            _ => anyhow::bail!("unsupported chat option"),
        }
    }
    let path = path.context("dir")?.join(SOCKET);
    let subject = subject.context("subject")?;
    for line in std::io::stdin().lock().lines() {
        let line = line?;
        ensure!(line.len() <= MAX as usize, "frame");
        let mut req = envelope::loads(line.as_bytes())?;
        // The local embedded identity is checked by the owning runtime.
        // Never adopt a caller's provider declaration.
        req.as_object_mut()
            .context("object")?
            .remove("identity_context");
        let mut s = UnixStream::connect(&path)?;
        s.set_read_timeout(Some(Duration::from_secs(900)))?;
        writeln!(s, "{}", json!({"subject":subject,"request":req}))?;
        let mut row = String::new();
        BufReader::new(s.take(4 * 1024 * 1024)).read_line(&mut row)?;
        ensure!(row.ends_with('\n'), "incomplete response");
        print!("{row}");
        std::io::stdout().flush()?;
    }
    Ok(())
}
