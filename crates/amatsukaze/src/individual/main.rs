macro_rules! re {
    ($pattern:literal) => {{
        static CELL: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
        CELL.get_or_init(|| regex::Regex::new($pattern).expect("valid built-in pattern"))
    }};
}
fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(&mut out, "{byte:02x}").expect("string");
    }
    out
}
fn digest(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    hex(&Sha256::digest(bytes))
}
mod agent;
#[path = "../assets.rs"]
mod assets;
#[path = "../ci.rs"]
mod ci;
#[path = "../coreml.rs"]
mod coreml;
mod envelope;
#[path = "../evaluation.rs"]
mod evaluation;
#[path = "../examples.rs"]
mod examples;
mod host;
#[path = "../language.rs"]
mod language;
#[path = "../models.rs"]
mod models;
#[path = "../numbers.rs"]
mod numbers;
#[path = "../process.rs"]
mod process;
mod provider;
#[path = "../remote.rs"]
mod remote;
#[path = "../retrieval.rs"]
mod retrieval;
#[path = "../review.rs"]
mod review;
mod router;
#[path = "../rpc.rs"]
mod rpc;
#[path = "../sakiyomi.rs"]
mod sakiyomi;
#[path = "../support.rs"]
mod support;
#[path = "../tokens.rs"]
mod tokens;
#[path = "../train.rs"]
mod train;

mod api;
mod conversation;
mod mio;
mod resident;
mod smoke;
mod writer;

use anyhow::{Context, Result, bail, ensure};
use std::{
    net::TcpListener,
    path::{Path, PathBuf},
    sync::{Arc, atomic::AtomicBool},
};

const HELP: &str = "Amatsukaze  （ループバック専用）
  引数なし                    澪の OpenAI 互換 API を起動（モデル mio）
  --temporary                 一時個体で起動し、終了時に片付ける
  --prepare                   Mac用モデルと2つのCLIの不足分だけを取得
  --check / --check-export    ローカルのハッシュ照合 / Core ML 再構成を照合
  --test / --smoke            Rust単体テスト / 一時個体で会話・再起動試験
  --verify-models             モデル別の動作と数値の比較
  --conversation-check        実際の会話履歴を使う96ターンの検索評価
  --sakiyomi                 最終検索で sakiyomi を併用（要 --prepare --sakiyomi）
  --lexical-prefilter         候補選択だけ従来の文字列検索を使用
  --fit / --evaluate          学習の再現 / 凍結した検索器の比較評価
  --calibrate / --study       独立の関連度モデルの測定 / 再判定の比較
  --ci                        変更に応じてテスト候補を表示
  --home PATH                 モデルと専用個体の格納先
  --checkpoint PATH           Minidora の固定した重み
  --port N                    ループバックの API ポート（標準は18763、一時起動は自動選択）
  --state-dir DIR             個体の保存先（標準は --home 内の individual）
  --no-writer                 追加のローカル作文モデルを使わない
  --writer FILE               指定した既存の Qwen3.5-4B GGUF を検証して利用
  --verify-writer             ローカル作文と会話状態の消去を検証
  --cpu-chat                  Akebono のCPU経路
  --diagnostics               本文を出さずにルートと推論時間を表示
  --cuda                      ローカルの変換済みモデルを CUDA で実行
  --gateway                   状態を統合し model=kamimusuhi の単発依頼のみ送信
  --router-status             gateway のモデルと生成実績を表示（推論なし）
  --axiom-host NAME           SSHで一時推論を有効化。/deep の本文だけを送信
  --stage-axiom DIR           指定したディレクトリにAXIOM一式を取得（約75 GB）
  --check-axiom DIR           上記ファイルの照合のみ";

struct Opt {
    mode: String,
    home: PathBuf,
    checkpoint: PathBuf,
    target: PathBuf,
    state_dir: Option<PathBuf>,
    port: Option<u16>,
    writer_path: Option<PathBuf>,
    no_writer: bool,
    lexical: bool,
    sakiyomi: bool,
    cpu: bool,
    diagnostics: bool,
    remote: Option<remote::Host>,
    gateway: bool,
    cuda: bool,
}
impl Opt {
    fn writer_file(&self) -> PathBuf {
        if self.cuda {
            self.home.join("models/draft.gguf")
        } else {
            self.writer_path
                .clone()
                .unwrap_or_else(|| writer::DEFAULT.into())
        }
    }
}
fn parse(args: impl IntoIterator<Item = String>) -> Result<Opt> {
    let mut opt = Opt {
        mode: String::new(),
        home: ".local/fusion".into(),
        checkpoint: "../../minidora/2026-12-14/work/master/hf/model.safetensors".into(),
        writer_path: None,
        no_writer: false,
        lexical: false,
        sakiyomi: false,
        target: PathBuf::new(),
        state_dir: None,
        port: None,
        cpu: false,
        diagnostics: false,
        remote: None,
        gateway: false,
        cuda: false,
    };
    let mut requested = None;
    let mut values = args.into_iter();
    while let Some(arg) = values.next() {
        let (key, mut extra) = arg
            .split_once('=')
            .map_or((arg.as_str(), None), |(a, b)| (a, Some(b)));
        let mut next = || {
            extra
                .take()
                .map(String::from)
                .or_else(|| values.next())
                .filter(|s| !s.is_empty() && !s.starts_with("--"))
                .context("引数に値が必要です")
        };
        match key {
            "--state-dir" => opt.state_dir = Some(next()?.into()),
            "--home" => opt.home = next()?.into(),
            "--checkpoint" => opt.checkpoint = next()?.into(),
            "--port" => opt.port = Some(next()?.parse()?),
            "--writer" => opt.writer_path = Some(next()?.into()),
            "--no-writer" => opt.no_writer = true,
            "--lexical-prefilter" => opt.lexical = true,
            "--sakiyomi" => opt.sakiyomi = true,
            "--cpu-chat" => opt.cpu = true,
            "--diagnostics" => opt.diagnostics = true,
            "--gateway" => opt.gateway = true,
            "--cuda" => opt.cuda = true,
            "--axiom-host" => {
                ensure!(requested.is_none(), "接続先の重複指定です");
                requested = Some(next()?);
            }
            "--verify-writer"
            | "--router-status"
            | "--conversation-check"
            | "--temporary"
            | "--smoke"
            | "--prepare"
            | "--check"
            | "--verify-models"
            | "--fit"
            | "--evaluate"
            | "--ci"
            | "--calibrate"
            | "--study"
            | "--check-export"
            | "--check-axiom"
            | "--stage-axiom"
            | "--help"
            | "-h" => {
                ensure!(opt.mode.is_empty(), "モードは1つだけ指定してください");
                opt.mode = key.into();
                if matches!(key, "--stage-axiom" | "--check-axiom") {
                    opt.target = next()?.into();
                }
            }
            _ => bail!("不明な引数です。--help を参照してください"),
        }
        ensure!(extra.is_none(), "値を取らないオプションです");
    }
    ensure!(
        !opt.no_writer || (opt.writer_path.is_none() && opt.mode != "--verify-writer"),
        "作文モデルの指定が矛盾しています"
    );
    ensure!(
        opt.state_dir.is_none() || opt.mode.is_empty(),
        "--state-dir は永続起動専用です"
    );
    ensure!(
        requested.is_none() || matches!(opt.mode.as_str(), "" | "--temporary" | "--smoke"),
        "このモードで --axiom-host は使えません"
    );
    ensure!(
        opt.port.is_none_or(|port| port >= 1024),
        "ポートは1024以上を指定してください"
    );
    ensure!(
        !opt.gateway || matches!(opt.mode.as_str(), "" | "--temporary"),
        "--gateway は API 起動専用です"
    );
    opt.remote = requested
        .map(|name| remote::Host::approved(&opt.home, name))
        .transpose()?;
    ensure!(
        !opt.sakiyomi
            || matches!(
                opt.mode.as_str(),
                "" | "--prepare"
                    | "--check"
                    | "--evaluate"
                    | "--temporary"
                    | "--smoke"
                    | "--conversation-check"
                    | "--help"
                    | "-h"
            ),
        "このモードで --sakiyomi は使えません"
    );
    Ok(opt)
}

fn serve(opt: &Opt, models: models::Models) -> Result<()> {
    let exit = Arc::new(AtomicBool::new(false));
    for sig in [signal_hook::consts::SIGTERM, signal_hook::consts::SIGINT] {
        signal_hook::flag::register(sig, exit.clone())?;
    }
    let temporary = !opt.mode.is_empty();
    if opt.remote.is_some() {
        eprintln!("設定したAXIOMを起動しています。/deep の後の質問だけをSSH経由で渡します。");
    }
    let path = opt.writer_file();
    let writing = !opt.no_writer && writer::Writer::available(&path);
    ensure!(
        opt.writer_path.is_none() || writing,
        "指定したGGUFか対応するC++ライブラリがありません"
    );
    if writing {
        eprintln!(
            "ローカルの作文モデルを一般質問の初回に読み込みます。無効にするには --no-writer を指定してください。"
        );
    }
    let writer = writing.then(|| writer::Writer::new(path));
    let router = opt.gateway.then(|| {
        eprintln!("gateway 連携中。model=kamimusuhi の単発依頼は外部推論と先方のログの対象です。");
        router::Router::new(models.jev.clone())
    });
    let agent = agent::Agent::new(models, opt.remote.as_ref(), writer)?;
    let provider = provider::Provider::new(agent, !opt.lexical);
    let state = opt
        .state_dir
        .clone()
        .unwrap_or_else(|| opt.home.join("individual"));
    let session = resident::Session::new(&state, provider, temporary, opt.diagnostics)?;
    if opt.mode == "--conversation-check" {
        let mut report = conversation::run(&session, writing)?;
        if opt.sakiyomi {
            report["sakiyomi"] = serde_json::json!(true);
        }
        println!("{report}");
        return Ok(());
    }
    if opt.mode == "--smoke" {
        println!("{}", smoke::smoke(&session, opt.remote.is_some(), writing)?);
        return Ok(());
    }
    let port = opt.port.unwrap_or(if temporary { 0 } else { 18763 });
    let listener = TcpListener::bind(("127.0.0.1", port)).context("API ポートを使用できません")?;
    let mut mio = session.start()?;
    println!(
        "澪  http://{}/v1  model={}  （Ctrl+C で終了）",
        listener.local_addr()?,
        mio::MODEL
    );
    let host = if opt.cuda && !temporary {
        Some(host::Host::bind(&state)?)
    } else {
        None
    };
    api::serve(listener, &mut mio, router.as_ref(), host.as_ref(), &exit)
}
fn main() -> Result<()> {
    let mut args = std::env::args().skip(1).peekable();
    if args.peek().map(String::as_str) == Some("chat") {
        return host::client(args.skip(1));
    }
    if args.peek().map(String::as_str) == Some("--import-snapshot") {
        return resident::import(args.skip(1));
    }
    if args.peek().map(String::as_str) == Some("--inspect-stdin") {
        return review::stdin_main();
    }
    let opt = parse(args)?;
    let mode = opt.mode.as_str();
    match mode {
        "--help" | "-h" => {
            println!("{HELP}");
            return Ok(());
        }
        "--router-status" => {
            println!("{}", serde_json::to_string_pretty(&router::check()?)?);
            return Ok(());
        }
        "--verify-writer" => {
            let file = opt.writer_file();
            println!("{}", writer::Writer::new(file).verify()?);
            return Ok(());
        }
        "--ci" => {
            println!("{}", ci::plan(&opt.home)?);
            return Ok(());
        }
        "--stage-axiom" | "--check-axiom" => {
            assets::stage_axiom(&opt.target, mode == "--stage-axiom")?;
            println!("PASS AXIOM files");
            return Ok(());
        }
        _ => {}
    }
    eprintln!("Amatsukaze のローカル資産を照合しています。");
    if opt.cuda {
        ensure!(
            matches!(
                mode,
                "" | "--check"
                    | "--temporary"
                    | "--verify-models"
                    | "--smoke"
                    | "--conversation-check"
            ) && opt.remote.is_none()
                && !opt.cpu
                && opt.writer_path.is_none(),
            "unsupported CUDA options"
        );
        assets::cuda(&opt.home)?;
    } else {
        assets::local(&opt.home, &opt.checkpoint, mode == "--prepare")?;
    }
    let sakiyomi = if opt.sakiyomi {
        let cli = assets::sakiyomi(&opt.home, mode == "--prepare")?;
        eprintln!("sakiyomi v0.4.1 を併用します。");
        Some(sakiyomi::Engine {
            cli,
            required: !matches!(mode, "" | "--temporary"),
        })
    } else {
        None
    };
    if mode == "--check-export" {
        coreml::provision(&opt.home, true)?;
        println!("PASS Core ML graph + weights");
        return Ok(());
    }
    if matches!(mode, "--check" | "--prepare") {
        if opt.cuda {
            println!("PASS pinned CUDA assets");
        } else {
            println!("PASS Minidora, JevLite, R0, Akebono, Miidu, reranker, Babelea, lci");
        }
        return Ok(());
    }
    eprintln!("モデルを読み込んでいます。");
    let mut m = if opt.cuda {
        models::Models::cuda(&opt.home.canonicalize()?)?
    } else {
        models::Models::start(
            &opt.home.canonicalize()?,
            &opt.checkpoint.canonicalize()?,
            opt.cpu,
        )?
    };
    m.sakiyomi = sakiyomi;
    let root = Path::new("evaluation/fusion");
    let report = match mode {
        "--study" => support::study(&mut m, root)?,
        "--fit" => train::reproduce(&mut m, root)?,
        "--calibrate" => support::calibrate(&mut m, root)?,
        "--evaluate" => evaluation::run(&mut m, root)?,
        "--verify-models" => m.verify()?,
        _ => return serve(&opt, m),
    };
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn deployed_cuda_scripts_match_pins() {
        let pins: std::collections::BTreeMap<String, String> =
            serde_json::from_str(include_str!("../../../../scripts/fusion/cuda/lock.json"))
                .unwrap();
        for name in ["worker.py", "encoders.py", "plan.py"] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../scripts/fusion/cuda")
                .join(name);
            assert_eq!(
                digest(&std::fs::read(path).unwrap()),
                pins[&format!("gpu/{name}")],
                "{name}"
            );
        }
    }

    #[test]
    fn local_by_default() {
        let root = tempfile::tempdir().unwrap();
        let opts = |args: &str| {
            parse(
                ["--home".to_string(), root.path().display().to_string()]
                    .into_iter()
                    .chain(args.split_ascii_whitespace().map(String::from)),
            )
        };
        assert!(opts("").unwrap().remote.is_none());
        assert!(!opts("").unwrap().gateway);
        assert!(!opts("").unwrap().sakiyomi);
        assert!(opts("--sakiyomi --evaluate").unwrap().sakiyomi);
        assert!(opts("--sakiyomi --fit").is_err());
        assert!(opts("--temporary --gateway").unwrap().gateway);
        assert_eq!(opts("--temporary --port 19763").unwrap().port, Some(19763));
        assert!(
            opts("--smoke --axiom-host mio-axiom")
                .unwrap()
                .remote
                .is_some()
        );
        for s in [
            "--open --smoke",
            "--prepare --axiom-host mio-axiom",
            "--axiom-host mio-axiom --axiom-host mio-axiom",
            "--axiom-host=other",
            "--open=true",
            "--temporary --smoke",
            "--provider-port 18764",
            "--open",
            "--ui-check",
            "--avatar-viewer",
            "--temporary --state-dir a",
            "--port 0",
            "--gateway --smoke",
            "--gateway=elsewhere",
        ] {
            assert!(opts(s).is_err());
        }
    }
}
