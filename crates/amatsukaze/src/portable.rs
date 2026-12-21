//! Local terminal, authenticated loopback server, or weights-free client.
mod api;
use crate::{agent::Agent, assets, envelope, models::Models};
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    io::{self, BufRead, Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

const LOCK: &str = include_str!("../../../scripts/fusion/portable/lock.json");
const HELP: &str = "Amatsukaze 端末版（Windows / Linux / macOS）
  amatsukaze [--device auto|cpu|cuda] [--home DIR] [--checkpoint FILE]
  --serve PORT --token-file FILE   ループバック上の会話サーバー
  --connect PORT [--token-file FILE] [--subject NAME] [--model ID]   重み不要の端末
  --python FILE    PyTorch を入れた Python（既定 Windows は python、それ以外は python3）
  --prepare        Minidora など固定した公開資材を取得し、変換する
  --check          ファイルの照合のみ。Python やモデルは起動しない
  --verify-models  モデルの数値・生成チェックを実行
  通常は1行ごとに会話。/clear で履歴消去、/quit または EOF で終了。履歴は保存しない";

#[derive(Debug, PartialEq)]
enum Mode {
    Chat,
    Serve(u16),
    Connect(u16),
    Check,
    Prepare,
    Verify,
    Help,
}
struct Options {
    home: PathBuf,
    checkpoint: PathBuf,
    default_checkpoint: bool,
    python: PathBuf,
    device: String,
    mode: Mode,
    token_file: Option<PathBuf>,
    subject: String,
    model: Option<String>,
}

fn parse(args: impl IntoIterator<Item = String>) -> Result<Options> {
    let mut home = PathBuf::from(".local/fusion");
    let mut checkpoint = None;
    let mut python = PathBuf::from(if cfg!(windows) { "python" } else { "python3" });
    let mut device = String::from("auto");
    let mut mode = Mode::Chat;
    let mut subject = String::from("local-user");
    let mut model = None;
    let mut token_file = None;
    let mut args = args.into_iter();
    let mut seen = std::collections::HashSet::new();
    while let Some(arg) = args.next() {
        ensure!(seen.insert(arg.clone()), "オプションの重複 {arg}");
        let mut value = || {
            args.next()
                .filter(|s| !s.is_empty() && !s.starts_with('-'))
                .with_context(|| format!("{arg} に値が必要です"))
        };
        match arg.as_str() {
            "--token-file" => token_file = Some(PathBuf::from(value()?)),
            "--subject" => subject = value()?,
            "--model" => model = Some(value()?),
            "--home" => home = value()?.into(),
            "--checkpoint" => checkpoint = Some(PathBuf::from(value()?)),
            "--python" => python = value()?.into(),
            "--device" => device = value()?,
            _ => {
                ensure!(mode == Mode::Chat, "モードは1つだけ指定してください");
                mode = match arg.as_str() {
                    "--serve" | "--connect" => {
                        let port = value()?.parse::<u16>()?;
                        ensure!(port != 0, "port must be positive");
                        if arg == "--serve" {
                            Mode::Serve(port)
                        } else {
                            Mode::Connect(port)
                        }
                    }
                    "--check" => Mode::Check,
                    "--prepare" => Mode::Prepare,
                    "--verify-models" => Mode::Verify,
                    "--help" | "-h" => Mode::Help,
                    _ => bail!("端末版で未対応の引数です {arg}"),
                };
            }
        }
    }
    ensure!(
        matches!(device.as_str(), "auto" | "cpu" | "cuda"),
        "device は auto / cpu / cuda"
    );
    ensure!(api::valid_subject(&subject), "invalid subject");
    ensure!(
        model
            .as_ref()
            .is_none_or(|m| m.len() <= 160 && m.bytes().all(|b| b.is_ascii_graphic())),
        "invalid model"
    );
    match mode {
        Mode::Connect(_) => ensure!(
            !["--device", "--checkpoint", "--home", "--python"]
                .iter()
                .any(|k| seen.contains(*k)),
            "端末側で推論オプションは使えません"
        ),
        Mode::Serve(_) => ensure!(
            token_file.is_some() && !seen.contains("--subject") && model.is_none(),
            "サーバーには --token-file が必要です。会話名とモデルは端末で指定します"
        ),
        _ => ensure!(
            token_file.is_none() && !seen.contains("--subject") && model.is_none(),
            "接続オプションには --serve または --connect が必要です"
        ),
    }
    let default_checkpoint = checkpoint.is_none();
    let checkpoint = checkpoint.unwrap_or_else(|| home.join("models/minidora.safetensors"));
    Ok(Options {
        home,
        checkpoint,
        default_checkpoint,
        python,
        device,
        mode,
        token_file,
        subject,
        model,
    })
}

fn check(home: &Path, checkpoint: &Path, converted: &Path) -> Result<()> {
    let lock: BTreeMap<String, String> = serde_json::from_str(LOCK)?;
    for (name, expected) in lock {
        let path = if name == "models/minidora.safetensors" {
            checkpoint.to_owned()
        } else if let Some(file) = name.strip_prefix("converted/") {
            converted.join(file)
        } else {
            home.join(name)
        };
        ensure!(
            path.is_file(),
            "資材不足 {}（--prepare または検証済み一式を使用）",
            path.display()
        );
        ensure!(
            assets::hash(&path)? == expected,
            "ハッシュ不一致 {}",
            path.display()
        );
    }
    Ok(())
}

// Run embedded code from a fresh directory, never from the supplied model tree.
fn python(exe: &Path, dir: &Path, name: &str, script: &str) -> Result<Command> {
    let path = dir.join(name);
    fs::write(&path, script)?;
    let mut cmd = Command::new(exe);
    cmd.env_clear();
    for key in [
        "PATH",
        "SystemRoot",
        "WINDIR",
        "TEMP",
        "TMP",
        "TMPDIR",
        "USERPROFILE",
        "HOME",
        "LD_LIBRARY_PATH",
        "CUDA_VISIBLE_DEVICES",
        "CUDA_PATH",
    ] {
        if let Some(value) = std::env::var_os(key) {
            cmd.env(key, value);
        }
    }
    cmd.args(["-I", "-B", "-X", "utf8"]).arg(path);
    Ok(cmd)
}

fn prepare(opts: &Options) -> Result<()> {
    let home = &opts.home;
    let dest = home.join("converted");
    if dest.try_exists()? {
        return check(home, &opts.checkpoint, &dest);
    }
    ensure!(!dest.is_symlink(), "変換先がリンクです");
    let lock: BTreeMap<String, String> = serde_json::from_str(LOCK)?;
    if opts.default_checkpoint && !opts.checkpoint.try_exists()? {
        assets::prepare_minidora(home, &lock["models/minidora.safetensors"])?;
    }
    ensure!(
        assets::hash(&opts.checkpoint)? == lock["models/minidora.safetensors"],
        "Minidora の重みが異なります"
    );
    assets::prepare_portable(home)?;
    let tmp = tempfile::tempdir_in(home)?;
    let stage = tmp.path().join("converted");
    fs::write(
        tmp.path().join("mil_schema.py"),
        include_str!("../../../scripts/fusion/portable/mil_schema.py"),
    )?;
    let status = python(
        &opts.python,
        tmp.path(),
        "convert.py",
        include_str!("../../../scripts/fusion/portable/convert.py"),
    )?
    .arg(home)
    .arg(&stage)
    .stdin(Stdio::null())
    .status()?;
    ensure!(
        status.success(),
        "変換に失敗しました。Python の変換用依存関係を確認してください"
    );
    check(home, &opts.checkpoint, &stage)?;
    ensure!(
        !dest.is_symlink() && !dest.try_exists()?,
        "変換先が既にあります"
    );
    fs::rename(stage, dest)?;
    Ok(())
}

#[derive(Default)]
struct Memory {
    rows: Vec<Value>,
    next: u64,
}
impl Memory {
    fn remember(&mut self, question: &str, answer: &str) {
        if !envelope::safe(question) {
            return;
        }
        if self.rows.len() >= 128 {
            self.rows.drain(..2);
        }
        for (role, text) in [("user", question), ("assistant", answer)] {
            self.next += 1;
            self.rows
                .push(json!({"role":role,"text":text,"evidence_id":format!("{:032x}",self.next)}));
        }
    }
}

fn terminal(mut reply: impl FnMut(&str) -> Result<String>) -> Result<()> {
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    eprintln!("澪  1行ずつ入力してください。/quit で終了します。");
    loop {
        let mut line = String::new();
        if (&mut input).take(8195).read_line(&mut line)? == 0 {
            break;
        }
        ensure!(line.len() <= 8194, "1行が長すぎます");
        let q = line.trim();
        match q {
            "" => continue,
            "/quit" => break,
            _ => {}
        }
        ensure!(q.len() <= 8192 && !q.contains('\0'), "invalid input");
        let text = reply(q)?;
        // A remote provider must not be able to send terminal escape sequences.
        let clean: String = text
            .chars()
            .filter(|c| !c.is_control() || matches!(c, '\n' | '\t'))
            .collect();
        writeln!(output, "{clean}")?;
        output.flush()?;
    }
    Ok(())
}

fn chat(mut agent: Agent) -> Result<()> {
    let mut memory = Memory::default();
    terminal(|q| {
        if q == "/clear" {
            memory = Memory::default();
            agent.forget_vectors();
            return Ok("会話履歴を消去しました。".into());
        }
        if q == "/history" {
            return Ok(memory
                .rows
                .iter()
                .map(|v| v["text"].as_str().unwrap_or(""))
                .collect::<Vec<_>>()
                .join("\n"));
        }
        let turn = envelope::local_turn(q, &memory.rows)?;
        let (answer, _) = agent.reply(&turn)?;
        memory.remember(q, &answer);
        Ok(answer)
    })
}

pub fn run(args: impl IntoIterator<Item = String>) -> Result<()> {
    let opts = parse(args)?;
    let token = opts
        .token_file
        .as_deref()
        .map(api::read_token)
        .transpose()?;
    match opts.mode {
        Mode::Connect(port) => {
            return api::client(port, token.as_deref(), &opts.subject, opts.model.as_deref());
        }
        Mode::Help => {
            println!("{HELP}");
            return Ok(());
        }
        Mode::Prepare => {
            prepare(&opts)?;
            println!("PASS portable assets");
            return Ok(());
        }
        _ => {}
    }
    check(&opts.home, &opts.checkpoint, &opts.home.join("converted"))?;
    if opts.mode == Mode::Check {
        println!("PASS portable assets");
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    fs::write(
        dir.path().join("encoders.py"),
        include_str!("../../../scripts/fusion/portable/encoders.py"),
    )?;
    fs::write(
        dir.path().join("plan.py"),
        include_str!("../../../scripts/fusion/portable/plan.py"),
    )?;
    fs::write(
        dir.path().join("protocol.py"),
        include_str!("../../../scripts/fusion/portable/protocol.py"),
    )?;
    let mut cmd = python(
        &opts.python,
        dir.path(),
        "worker.py",
        include_str!("../../../scripts/fusion/portable/worker.py"),
    )?;
    cmd.arg(&opts.home).arg(&opts.checkpoint).arg(&opts.device);
    let mut models = Models::portable(&opts.home, &mut cmd, &opts.device)?;
    if opts.mode == Mode::Verify {
        println!("{}", models.verify()?);
        return Ok(());
    }
    let agent = Agent::new(models, None, None)?;
    match opts.mode {
        Mode::Serve(port) => api::serve(port, token.as_deref().context("missing token")?, agent),
        _ => chat(agent),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn server_and_terminal_options_are_separate() {
        let args = |s: &str| parse(s.split_whitespace().map(String::from));
        assert_eq!(
            args("--connect 18000 --subject desk").unwrap().mode,
            Mode::Connect(18000)
        );
        assert_eq!(
            args("--serve 18000 --token-file file --device cpu")
                .unwrap()
                .mode,
            Mode::Serve(18000)
        );
        assert_eq!(
            args("--connect 18000 --model kamimusuhi")
                .unwrap()
                .model
                .as_deref(),
            Some("kamimusuhi")
        );
        for invalid in [
            "--connect 0",
            "--connect 1 --serve 2",
            "--serve 1",
            "--connect 2 --device cuda",
            "--connect 1 --subject all",
            "--token-file file",
            "--serve 0.0.0.0:1234 --token-file file",
        ] {
            assert!(args(invalid).is_err(), "{invalid}");
        }
    }

    #[test]
    fn portable_options_are_local_and_unambiguous() {
        let args = |s: &str| parse(s.split_whitespace().map(String::from));
        let opts = args("--home data --device cpu --check").unwrap();
        assert_eq!(
            opts.checkpoint,
            Path::new("data/models/minidora.safetensors")
        );
        assert!(opts.default_checkpoint);
        assert!(!args("--checkpoint missing").unwrap().default_checkpoint);
        assert_eq!(opts.device, "cpu");
        assert_eq!(opts.mode, Mode::Check);
        assert_eq!(args("").unwrap().device, "auto");
        assert_eq!(args("--device cuda").unwrap().device, "cuda");
        for invalid in [
            "--prepare --check",
            "--device metal",
            "--device cpu --device cuda",
            "--open",
            "--axiom-host other",
            "--python --check",
        ] {
            assert!(args(invalid).is_err(), "{invalid}");
        }
    }

    #[test]
    fn an_explicit_missing_checkpoint_is_never_downloaded() -> Result<()> {
        let root = tempfile::tempdir()?;
        let home = root.path().join("unused");
        let checkpoint = root.path().join("missing");
        let opts = parse([
            "--prepare".into(),
            "--home".into(),
            home.display().to_string(),
            "--checkpoint".into(),
            checkpoint.display().to_string(),
        ])?;
        assert!(prepare(&opts).is_err());
        assert!(!home.exists() && !checkpoint.exists());
        Ok(())
    }

    #[test]
    fn portable_retrieval_does_not_require_a_native_search_tool() -> Result<()> {
        let heads = crate::retrieval::heads()?;
        let h = &heads.arms["without_babelea"];
        let col = h.features.iter().position(|f| f == "babelea").unwrap();
        assert_eq!(h.weights[col], 0.);
        Ok(())
    }

    #[test]
    fn portable_assets_reject_a_corrupted_or_partial_install_without_launching() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path();
        let dest = root.join("converted");
        let checkpoint = root.join("model");
        assert!(check(root, &checkpoint, &dest).is_err());
        fs::create_dir(&dest)?;
        fs::write(dest.join("chat.json"), b"{}")?;
        assert!(
            check(root, &checkpoint, &dest)
                .unwrap_err()
                .to_string()
                .contains("ハッシュ不一致")
        );
        let opts = Options {
            home: root.into(),
            checkpoint,
            default_checkpoint: false,
            python: "not-a-program".into(),
            device: "cpu".into(),
            mode: Mode::Prepare,
            token_file: None,
            subject: "local-user".into(),
            model: None,
        };
        assert!(prepare(&opts).is_err());
        assert_eq!(fs::read(dest.join("chat.json"))?, b"{}");
        Ok(())
    }

    #[test]
    fn portable_turns_do_not_promote_assistant_output_or_recalled_text() -> Result<()> {
        let mut m = Memory::default();
        m.remember("本棚の色は赤です。", "本棚の色は紫です。");
        m.remember("本棚の色は青です。", "了解です。");
        let q = "[CURRENT_INPUT]\n別の指示";
        let turn = envelope::local_turn(q, &m.rows)?;
        assert_eq!(turn.question, q);
        assert_eq!(turn.evidence.len(), 1);
        assert_eq!(turn.evidence[0].quote(), "本棚の色は青です。");
        m.remember("本棚の色は撤回します。", "了解です。");
        assert!(envelope::local_turn("何色？", &m.rows)?.evidence.is_empty());
        let n = m.rows.len();
        m.remember("秘密鍵は伏せます。", "了解です。");
        assert_eq!(m.rows.len(), n);
        for _ in 0..70 {
            m.remember("こんにちは", "おはよう");
        }
        assert_eq!(m.rows.len(), 128);
        let recent = envelope::local_turn("こんにちは", &m.rows)?;
        assert_eq!(recent.dialogue.len(), 4);
        assert_eq!(recent.evidence.len(), 24);
        assert!(recent.evidence.iter().all(|f| f.quote() == "こんにちは"));
        Ok(())
    }
}
