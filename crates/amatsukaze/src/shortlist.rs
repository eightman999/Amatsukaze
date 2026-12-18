//! The optional channel is a Unix socket in a private temporary directory.
//! No extra TCP listener. Hold the model lock only after validating a frame.
use crate::{agent::Agent, envelope};
use anyhow::{Context, Result, ensure};
use kamimusuhi_statements::selector;
use std::{
    io::{Read, Write},
    os::unix::{
        fs::PermissionsExt,
        net::{UnixListener, UnixStream},
    },
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread::{self, JoinHandle},
    time::Duration,
};

pub struct Local {
    _dir: tempfile::TempDir,
    path: PathBuf,
    worker: Option<JoinHandle<()>>,
    stop: Arc<AtomicBool>,
    requests: Arc<AtomicUsize>,
}
fn frame(socket: &mut UnixStream, model: &Mutex<Agent>) -> Result<usize> {
    socket.set_read_timeout(Some(Duration::from_secs(2)))?;
    socket.set_write_timeout(Some(Duration::from_secs(2)))?;
    let mut data = vec![];
    (&mut *socket).take(196609).read_to_end(&mut data)?;
    ensure!(data.len() <= 196608, "oversize selector frame");
    let (q, docs, k): (String, Vec<String>, usize) =
        serde_json::from_value(envelope::loads(&data)?)?;
    ensure!(
        selector::eligible(&q)
            && k > 0
            && k <= docs.len()
            && docs.len() <= selector::CAPACITY
            && docs
                .iter()
                .all(|s| kamimusuhi_statements::factual(s) && !envelope::revoked(s)),
        "invalid selector frame"
    );
    let texts: Vec<_> = docs.iter().map(String::as_str).collect();
    let indices = if docs.len() == k {
        (0..k).collect()
    } else {
        model
            .lock()
            .ok()
            .context("ranker unavailable")?
            .shortlist(&q, &texts, k)?
    };
    socket.write_all(&serde_json::to_vec(&indices)?)?;
    Ok(docs.len())
}

impl Local {
    pub fn start(agent: Arc<Mutex<Agent>>, diagnostics: bool) -> Result<Self> {
        let dir = tempfile::Builder::new()
            .prefix("mio-rank-")
            .permissions(std::fs::Permissions::from_mode(0o700))
            .tempdir_in("/tmp")?;
        let path = dir.path().join("ask");
        let listener = UnixListener::bind(&path)?;
        let stop = Arc::new(AtomicBool::new(false));
        let requests = Arc::new(AtomicUsize::new(0));
        let (halt, counter) = (stop.clone(), requests.clone());
        let worker = thread::Builder::new()
            .name("mio-rank".into())
            .spawn(move || {
                while let Ok((mut stream, _)) = listener.accept() {
                    if halt.load(Ordering::Acquire) {
                        break;
                    }
                    match frame(&mut stream, &agent) {
                        Ok(n) => {
                            if diagnostics {
                                eprintln!("検索候補 {n} 件");
                            }
                            counter.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(_) if diagnostics => {
                            eprintln!("候補の絞り込みに失敗したため文字列検索に戻ります。")
                        }
                        Err(_) => {}
                    }
                }
            })?;
        Ok(Self {
            _dir: dir,
            path,
            worker: Some(worker),
            stop,
            requests,
        })
    }
    pub fn path(&self) -> PathBuf {
        self.path.clone()
    }
    pub fn requests(&self) -> usize {
        self.requests.load(Ordering::Relaxed)
    }
}
impl Drop for Local {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let _ = UnixStream::connect(&self.path);
        if let Some(job) = self.worker.take() {
            let _ = job.join();
        }
    }
}
