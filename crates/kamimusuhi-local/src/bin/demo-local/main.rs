//! Offline onboarding with a fresh home, real resident/runtime and a stateless loopback provider.
mod fixture;
mod ui;
use anyhow::{Context, Result, bail, ensure};
use fixture::{ANSWER, FIRST, MODEL, OTHER, RECALL, SECOND};
use kamimusuhi_local::{loopback, stop};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    io::{Read, Seek},
    net::TcpListener,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};
fn request(port: u16, path: &str, body: Option<Value>) -> Result<(u16, Value)> {
    let (status, payload) = loopback(port, path, body, 10)?;
    Ok((status, serde_json::from_slice(&payload)?))
}
fn fingerprint(paths: &[PathBuf]) -> Result<Vec<[u8; 32]>> {
    paths
        .iter()
        .map(|p| Ok(Sha256::digest(fs::read(p)?).into()))
        .collect()
}
// Copy a cold snapshot in the temporary home, retaining any symlinks as links.
fn restore(from: &Path, to: &Path) -> Result<()> {
    fs::create_dir(to)?;
    fs::set_permissions(to, fs::metadata(from)?.permissions())?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let src = entry.path();
        let dest = to.join(entry.file_name());
        let kind = entry.file_type()?;
        if kind.is_dir() {
            restore(&src, &dest)?
        } else if kind.is_file() {
            fs::copy(src, dest)?;
        } else if kind.is_symlink() {
            #[cfg(unix)]
            std::os::unix::fs::symlink(fs::read_link(src)?, dest)?;
            #[cfg(not(unix))]
            bail!("snapshot contains a symlink");
        } else {
            bail!("unexpected snapshot entry")
        }
    }
    Ok(())
}
struct Server(Child);
impl Drop for Server {
    fn drop(&mut self) {
        stop(&mut self.0);
    }
}
struct Demo {
    bin: PathBuf,
    home: PathBuf,
    root: PathBuf,
    port: u16,
    provider: fixture::Provider,
    exit: Arc<AtomicBool>,
}
fn utf(p: &Path) -> Result<&str> {
    p.to_str().context("UTF-8 path required")
}
impl Demo {
    fn command(&self, name: &str) -> Command {
        let mut cmd = Command::new(self.bin.join(name));
        cmd.env_clear()
            .env("HOME", &self.home)
            .env("USER", "demo")
            .env("PATH", "/usr/bin:/bin")
            .env("KAMIMUSUHI_NO_CLIENT_CREDENTIALS", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        cmd
    }
    // Do not forward child stderr, headers, environment or conversation text.
    fn run(&self, name: &str, args: &[&str], code: i32) -> Result<Value> {
        let mut out = tempfile::tempfile_in(&self.home)?;
        let mut child = Server(
            self.command(name)
                .args(args)
                .stdout(out.try_clone()?)
                .spawn()
                .with_context(|| format!("start {name}"))?,
        );
        let began = Instant::now();
        let status = loop {
            if let Some(status) = child.0.try_wait()? {
                break status;
            }
            ensure!(
                began.elapsed().as_secs() < 45 && !self.exit.load(Ordering::Relaxed),
                "command timeout or interrupted"
            );
            thread::sleep(Duration::from_millis(10));
        };
        let verb = args.first().context("command missing")?;
        ensure!(
            status.code() == Some(code),
            "{name} {verb} returned {status}, expected {code}"
        );
        if code == 64 {
            return Ok(Value::Null);
        }
        out.rewind()?;
        let mut bytes = Vec::new();
        out.take(4_194_305).read_to_end(&mut bytes)?;
        ensure!(bytes.len() <= 4_194_304, "oversized demo output");
        serde_json::from_slice(&bytes).with_context(|| format!("invalid {name} {verb} output"))
    }
    fn cli(&self, args: &[&str], code: i32) -> Result<Value> {
        self.run("kamimusuhi", args, code)
    }
    fn rt(&self, args: &[&str]) -> Result<Value> {
        self.run("kamimusuhi-runtime", args, 0)
    }
    fn start(&self, config: &str, epoch: u64) -> Result<Server> {
        let mut p = Server(
            self.command("kamimusuhi")
                .args(["serve", "--config", config])
                .spawn()?,
        );
        let start = Instant::now();
        while start.elapsed().as_secs() < 20 && !self.exit.load(Ordering::Relaxed) {
            ensure!(p.0.try_wait()?.is_none(), "resident exited during startup");
            if let Ok((200, v)) = request(self.port, "/status", None)
                && v["routing"]["active_primary"] == "local"
            {
                ensure!(v["node"]["boot_epoch"] == epoch, "wrong boot epoch");
                return Ok(p);
            }
            thread::sleep(Duration::from_millis(80));
        }
        bail!("resident did not become ready")
    }
    fn continuity(&self) -> Result<()> {
        let path = self.home.join("handoff");
        let dir = utf(&path)?;
        let phase = |phase: &str, resource: &str, seed: &str| {
            self.rt(&[
                "demo-continuity",
                "--dir",
                dir,
                "--phase",
                phase,
                "--resource",
                resource,
                "--seed",
                seed,
            ])
        };
        let initial = self.rt(&["init", "--dir", dir, "--resource", "fake-a", "--seed", "1"])?;
        let a = phase("first", "fake-a", "10")?;
        let b = phase("resume", "fake-b", "20")?;
        ensure!(
            initial["individual_id"].is_string()
                && initial["individual_id"] == a["individual_id"]
                && a["individual_id"] == b["individual_id"]
                && a["boot_id"] != b["boot_id"],
            "continuity demo identity mismatch"
        );
        ensure!(
            a["proposal"]["activated"] == true
                && b["head_before"] == b["head_after"]
                && a["head_after"]["commit_id"] == b["head_before"]["commit_id"]
                && b["writer_epoch"].as_u64().context("resume epoch")?
                    > a["writer_epoch"].as_u64().context("first epoch")?,
            "invalid continuity handoff"
        );
        ensure!(
            a["relationship"] == b["relationship"]
                && b["relationship"][0]["evidence_refs"]
                    .as_array()
                    .is_some_and(|v| !v.is_empty())
                && a["library"]["chunk_id"] == b["library"]["chunk_id"]
                && b["library"]["hit_count"].as_u64().is_some_and(|n| n > 0)
                && b["library"]["imported_now"] == false
                && a["resource"]["implementation"] == "fake-a"
                && b["resource"]["implementation"] == "fake-b",
            "missing durable evidence"
        );
        println!("PASS  New process, same commit, relationship evidence and Library, Fake A → B");
        Ok(())
    }
    fn exercise(&self, ui: bool, interactive: bool) -> Result<()> {
        self.continuity()?;
        let root = utf(&self.root)?;
        let config_file = self.root.join("config/resident.json");
        let config = utf(&config_file)?;
        let individual = self.root.join("runtime/individual");
        let inspect = || self.rt(&["inspect", "--dir", utf(&individual)?]);
        let cli = |name: &str, extra: &[&str], code: i32| {
            self.cli(
                &[&[name, "--config", config, "--json"][..], extra].concat(),
                code,
            )
        };
        let port = self.port;
        let provider = self.provider.port;
        let port_text = port.to_string();
        let provider_text = provider.to_string();
        let create = [
            "setup",
            "--root",
            root,
            "--model",
            MODEL,
            "--port",
            &port_text,
            "--provider-port",
            &provider_text,
            "--json",
        ];
        ensure!(
            cli("doctor", &[], 1)?["ok"] == false,
            "missing config accepted"
        );
        self.cli(&[&create[..], &["--port", "0"]].concat(), 64)?;
        self.cli(
            &["setup", "--root", root, "--model", MODEL, "--port", "11434"],
            64,
        )?;
        self.cli(
            &["talk", "--config", config, "--model", MODEL, "unused"],
            64,
        )?;
        self.cli(&["approve", "--config", config, "unused", "extra"], 64)?;
        let failed = self.cli(
            &[
                "talk",
                "--url",
                &format!("http://127.0.0.1:{provider}"),
                "--json",
                "receipt-check",
            ],
            1,
        )?;
        ensure!(
            failed
                == json!({"error":"intake_unavailable","http_status":503,"task_id":"tabc12x","dispatched":false}),
            "receipt missing or operator-only fields exposed"
        );
        ensure!(!self.root.try_exists()?, "invalid preflight created state");
        let created = self.cli(&create, 0)?;
        let baseline = inspect()?;
        ensure!(
            created["individual_id"].is_string()
                && baseline["individual_id"] == created["individual_id"],
            "new identity mismatch"
        );
        let mut files = vec![config_file.clone()];
        files.extend(
            [
                "kamimusuhi.sqlite",
                "runtime.json",
                "identity-manifest.json",
                "trace.jsonl",
            ]
            .map(|n| individual.join(n)),
        );
        let before = fingerprint(&files)?;
        self.cli(&create, 64)?;
        let report = cli("doctor", &[], 0)?;
        ensure!(
            report["ok"] == true
                && report["checks"]
                    .as_array()
                    .context("doctor checks")?
                    .iter()
                    .all(|c| c["state"] == "pass"),
            "doctor failed"
        );
        let mut alt: Value = serde_json::from_slice(&fs::read(config)?)?;
        alt["tiers"][0]["model"] = json!("unreviewed-model");
        let changed = self.home.join("changed.json");
        let alternative = utf(&changed)?;
        fs::write(alternative, serde_json::to_vec(&alt)?)?;
        let review = self.cli(&["doctor", "--config", alternative, "--json"], 1)?;
        ensure!(
            review["checks"]
                .as_array()
                .context("identity checks")?
                .iter()
                .any(|c| c["name"] == "identity" && c["state"] == "fail"),
            "unreviewed model accepted"
        );
        ensure!(
            before == fingerprint(&files)?,
            "existing data modified during preflight"
        );
        println!(
            "PASS  Fresh setup, overwrite refusal, read-only doctor and identity change detection"
        );
        let history = || {
            request(
                port,
                "/v1/kamimusuhi/history",
                Some(json!({"subject":"reader"})),
            )
        };
        let first;
        {
            let _process = self.start(config, 1)?;
            self.cli(&["serve", "--config", config], 64)?;
            let mut alt: Value = serde_json::from_slice(&fs::read(config)?)?;
            alt["node"]["listen"] = json!("127.0.0.1:0");
            fs::write(alternative, serde_json::to_vec(&alt)?)?;
            self.cli(&["serve", "--config", alternative], 64)?;
            ensure!(
                fs::read_to_string(self.root.join("current_state/boot_epoch"))? == "1",
                "duplicate boot recorded"
            );
            ensure!(
                cli("status", &[], 0)?["routing"]["active_primary"] == "local",
                "local tier missing"
            );
            ensure!(
                cli("approvals", &[], 0)? == json!({"approvals":[]}),
                "approval board was not empty"
            );
            self.cli(
                &["task", "--config", config, "submit", "node.ping", "[]"],
                64,
            )?;
            self.cli(&["talk", "--config", config, "--subject", "all", FIRST], 64)?;
            for bad in [
                json!({"subject":"all","message":FIRST}),
                json!({"message":"あ".repeat(2731)}),
            ] {
                ensure!(
                    request(port, "/v1/kamimusuhi/talk", Some(bad))?.0 == 400,
                    "reserved subject or oversized message accepted"
                );
            }
            for name in ["talk", "history", "memory"] {
                ensure!(
                    request(
                        port,
                        &format!("/v1/kamimusuhi/{name}"),
                        Some(json!({"subject":null,"message":FIRST}))
                    )?
                    .0 == 400,
                    "invalid subject accepted"
                );
            }
            let trace = [individual.join("trace.jsonl")];
            let before = fingerprint(&trace)?;
            let (code, memory) = request(
                port,
                "/v1/kamimusuhi/memory",
                Some(json!({"subject":"reader"})),
            )?;
            ensure!(
                code == 200
                    && memory["individual_id"] == created["individual_id"]
                    && before == fingerprint(&trace)?,
                "memory polling affected state"
            );
            let (code, feed) = request(port, "/v1/feed", None)?;
            ensure!(
                code == 200
                    && feed["manual_only"] == true
                    && feed.get("next_scheduled") == Some(&Value::Null),
                "unexpected scheduled generation"
            );
            ensure!(
                cli("ask", &["proxy-check"], 0)?["choices"][0]["message"]["content"] == "proxy-ok",
                "proxy failed"
            );
            println!("PASS  Resident health and OpenAI-compatible proxy");
            first = cli("talk", &["--subject", "reader", FIRST], 0)?;
            ensure!(
                first["response"] == ANSWER
                    && first["individual_id"] == created["individual_id"]
                    && first["route"]["tier"] == "local",
                "first turn or route attribution failed"
            );
            ensure!(
                first["history_saved"] == true
                    && first["task_id"].as_str().is_some_and(|id| !id.is_empty())
                    && first["history_messages"] == 0,
                "invalid first receipt"
            );
            let (code, h) = history()?;
            ensure!(
                code == 200
                    && h["partial"] == false
                    && h["turns"].as_array().is_some_and(|t| t.len() == 1)
                    && h["turns"][0]["kind"] == "answered"
                    && h["turns"][0]["task_id"] == first["task_id"],
                "intake and answer were not folded"
            );
            println!("PASS  Individual replied and journaled one answer");
        }
        let backup = self.home.join("cold-backup");
        fs::rename(root, &backup)?;
        restore(&backup, &self.root)?;
        ensure!(
            cli("doctor", &[], 0)?["ok"] == true
                && inspect()?["individual_id"] == created["individual_id"],
            "restored snapshot failed offline checks"
        );
        println!("PASS  Stopped-node restore to a fresh directory at the same path");
        let mut process = self.start(config, 2)?;
        ensure!(
            cli("talk", &["--subject", "visitor", OTHER], 0)?["response"] == "別の会話です。",
            "subject history was mixed"
        );
        let second = cli("talk", &["--subject", "reader", SECOND], 0)?;
        ensure!(
            second["response"] == RECALL
                && second["history_messages"] == 2
                && second["history_saved"] == true,
            "evidence missing after restart"
        );
        ensure!(
            first["turn_id"] != second["turn_id"]
                && first["individual_id"] == second["individual_id"],
            "turn identity mismatch"
        );
        let (code, h) = history()?;
        ensure!(
            code == 200
                && h["turns"]
                    .as_array()
                    .context("turns")?
                    .iter()
                    .map(|v| v["message"].as_str())
                    .eq([Some(FIRST), Some(SECOND)]),
            "incorrect history after restart"
        );
        let after = inspect()?;
        ensure!(
            after["root_commit_id"] == baseline["root_commit_id"]
                && after["individual_id"] == baseline["individual_id"]
                && cli("doctor", &[], 0)?["ok"] == true,
            "restart lineage or doctor failed"
        );
        println!(
            "PASS  Restart, same individual and root, evidence-backed history, separate subject"
        );
        if ui {
            ui::check(port)?
        }
        if interactive {
            println!(
                "Local fixture → http://127.0.0.1:{port}/  (Ctrl+C to stop and remove demo data)"
            );
            while !self.exit.load(Ordering::Relaxed) {
                ensure!(
                    process.0.try_wait()?.is_none(),
                    "resident exited unexpectedly"
                );
                thread::sleep(Duration::from_millis(100));
            }
        }
        Ok(())
    }
}
fn main() -> Result<()> {
    let mut bin = env::current_exe()?
        .parent()
        .context("binary directory")?
        .to_owned();
    let (mut ui, mut interactive) = (false, false);
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--bin-dir" => {
                bin =
                    PathBuf::from(args.next().context("missing --bin-dir path")?).canonicalize()?
            }
            "--ui" => ui = true,
            "--interactive" => interactive = true,
            "--help" | "-h" => {
                println!("scripts/demo-local [--interactive] [--ui] [--bin-dir DIR]");
                return Ok(());
            }
            _ => bail!("unexpected option {arg}"),
        }
    }
    let exit = Arc::new(AtomicBool::new(false));
    for sig in [signal_hook::consts::SIGINT, signal_hook::consts::SIGTERM] {
        signal_hook::flag::register(sig, exit.clone())?;
    }
    let dir = tempfile::Builder::new().prefix("kami-demo-").tempdir()?;
    let home = dir.path().canonicalize()?;
    let provider = fixture::Provider::start()?;
    let port = TcpListener::bind(("127.0.0.1", 0))?.local_addr()?.port();
    let demo = Demo {
        bin,
        root: home.join("demo 個体"),
        home,
        port,
        provider,
        exit,
    };
    demo.exercise(ui, interactive)?;
    drop(demo);
    dir.close()?;
    println!("PASS  Temporary local demo complete. No live model was evaluated.");
    Ok(())
}
