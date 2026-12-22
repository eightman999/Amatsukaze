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
mod assets;
mod ci;
mod coreml;
mod envelope;
mod evaluation;
mod examples;
mod language;
mod models;
mod numbers;
mod portable;
mod process;
mod provider;
mod remote;
mod retrieval;
mod review;
mod rpc;
mod sakiyomi;
mod support;
mod tokens;
mod train;

mod avatar;
use kamimusuhi_local::browser;
mod conversation;
mod resident;
#[cfg(unix)]
mod shortlist;
mod ui;
mod writer;

use anyhow::{Context, Result, bail, ensure};
use std::{
    path::{Path, PathBuf},
    process::Command,
    sync::{Arc, atomic::AtomicBool},
};

const HELP: &str = "Amatsukaze  （通常起動はこのMac内のみ）
  --portable [--help]         全 OS 共通の端末会話（先頭に指定）
  --open                      起動後に澪の画面を開く
  --temporary                 一時個体で起動し、終了時に片付ける
  --prepare                   Mac用モデルと2つのCLIの不足分だけを取得
  --check / --check-export    ローカルのハッシュ照合 / Core ML 再構成を照合
  --test / --smoke            Rust単体テスト / 一時個体で会話・再起動試験
  --verify-models             モデル別の動作と数値の比較
  --conversation-check        実際の会話履歴を使う96ターンの検索評価
  --lexical-prefilter         候補選択だけ従来の文字列検索を使用
  --fit / --evaluate          学習の再現 / 凍結した検索器の比較評価
  --calibrate / --study       独立の関連度モデルの測定 / 再判定の比較
  --avatar-parts              指定原型を左右の手首・掌・10本の指に分割
  --avatar-assemble           2段階の密度に同じ表情・動作を付けてGLBを作成
  --avatar-check              全頂点を使って指の関節と隣接部の移動を測定
  --ui-check                  一時個体とChromeで会話・3D・WAV・復帰を確認
  --viewer-check              Chromeでオフライン表示と手指を確認
  --avatar-viewer             オフラインビューアを組み立てる
  --avatar-motion             HumanoitとThree.jsで両方のGLBを読み直す
  --avatar-runtime            表示用に圧縮した原型の検証と不足時の復元
  --avatar-masters            制作元の3つのGLBと照合表を別に保管
  --avatar-zip                検証済みの成果物一式をまとめる
  --avatar-source FILE        元のローカルGLBを指定
  --avatar-out DIR            既存ファイルを保持し別の場所で組み立てる
  --ci                        変更に応じてテスト候補を表示
  --home PATH                 モデルと専用個体の格納先
  --checkpoint PATH           Minidora の固定した重み
  --port N --provider-port N  ポート（標準は18763と18764）
  --no-writer                 追加のローカル作文モデルを使わない
  --writer FILE               指定した既存の Qwen3.5-4B GGUF を検証して利用
  --verify-writer             ローカル作文と会話状態の消去を検証
  --cpu-chat                  Akebono のCPU経路
  --diagnostics               本文を出さずにルートと推論時間を表示
  --axiom-host NAME           SSHで一時推論を有効化。/deep の本文だけを送信
  --stage-axiom DIR           指定したディレクトリにAXIOM一式を取得（約75 GB）
  --check-axiom DIR           上記ファイルの照合のみ";

struct Opt {
    mode: String,
    home: PathBuf,
    checkpoint: PathBuf,
    target: PathBuf,
    out: PathBuf,
    port: u16,
    provider_port: u16,
    writer_path: Option<PathBuf>,
    no_writer: bool,
    lexical: bool,
    cpu: bool,
    diagnostics: bool,
    open: bool,
    remote: Option<remote::Host>,
}
fn parse(args: impl IntoIterator<Item = String>) -> Result<Opt> {
    let mut opt = Opt {
        mode: String::new(),
        home: ".local/fusion".into(),
        checkpoint: "../../minidora/2026-12-14/work/master/hf/model.safetensors".into(),
        writer_path: None,
        no_writer: false,
        lexical: false,
        target: PathBuf::new(),
        out: "artifacts/mio-humanoit".into(),
        port: 18763,
        provider_port: 18764,
        cpu: false,
        diagnostics: false,
        open: false,
        remote: None,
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
            "--avatar-source" => opt.target = next()?.into(),
            "--avatar-out" => opt.out = next()?.into(),
            "--home" => opt.home = next()?.into(),
            "--checkpoint" => opt.checkpoint = next()?.into(),
            "--port" => opt.port = next()?.parse()?,
            "--provider-port" => opt.provider_port = next()?.parse()?,
            "--writer" => opt.writer_path = Some(next()?.into()),
            "--no-writer" => opt.no_writer = true,
            "--lexical-prefilter" => opt.lexical = true,
            "--cpu-chat" => opt.cpu = true,
            "--diagnostics" => opt.diagnostics = true,
            "--open" => opt.open = true,
            "--axiom-host" => {
                ensure!(requested.is_none(), "接続先の重複指定です");
                requested = Some(next()?);
            }
            "--verify-writer"
            | "--conversation-check"
            | "--ui-check"
            | "--viewer-check"
            | "--avatar-parts"
            | "--avatar-assemble"
            | "--avatar-check"
            | "--avatar-motion"
            | "--avatar-runtime"
            | "--avatar-viewer"
            | "--avatar-masters"
            | "--avatar-zip"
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
        !opt.open || matches!(opt.mode.as_str(), "" | "--temporary"),
        "このモードで --open は使えません"
    );
    ensure!(
        requested.is_none() || matches!(opt.mode.as_str(), "" | "--temporary" | "--smoke"),
        "このモードで --axiom-host は使えません"
    );
    ensure!(
        opt.port >= 1024 && opt.provider_port >= 1024 && opt.port != opt.provider_port,
        "ポートは1024以上の異なる2つを指定してください"
    );
    opt.remote = requested
        .map(|name| remote::Host::approved(&opt.home, name))
        .transpose()?;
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
    let path = opt
        .writer_path
        .as_deref()
        .unwrap_or_else(|| Path::new(writer::DEFAULT));
    let writing = !opt.no_writer && writer::Writer::available(path);
    ensure!(
        opt.writer_path.is_none() || writing,
        "指定したGGUFか対応するC++ライブラリがありません"
    );
    if writing {
        eprintln!(
            "このMacのQwen3.5-4Bを一般質問の初回に読み込みます。無効にするには --no-writer を指定してください。"
        );
    }
    let writer = writing.then(|| writer::Writer::new(path.into()));
    let agent = agent::Agent::new(models, opt.remote.as_ref(), writer)?;
    let provider = provider::Provider::start(
        agent,
        if temporary { 0 } else { opt.provider_port },
        opt.diagnostics,
        !opt.lexical,
    )?;
    let session = resident::Session::new(&opt.home, opt.port, &provider, temporary)?;
    if opt.mode == "--conversation-check" {
        println!("{}", conversation::run(&session, &provider, writing)?);
        return Ok(());
    }
    if opt.mode == "--smoke" {
        println!(
            "{}",
            resident::smoke(&session, &provider, opt.remote.is_some(), writing)?
        );
        return Ok(());
    }
    let mut process = session.start()?;
    let url = session.url();
    if opt.mode == "--ui-check" {
        println!("{}", ui::resident(&url)?);
        return Ok(());
    }
    println!("澪に話しかける  {url}  （Ctrl+C で終了）");
    if opt.open
        && !Command::new("/usr/bin/open")
            .arg(&url)
            .status()
            .is_ok_and(|s| s.success())
    {
        eprintln!("ブラウザに上のアドレスを入力してください。");
    }
    process.wait(&provider, &exit)
}
fn main() -> Result<()> {
    let mut args = std::env::args().skip(1).peekable();
    if args.peek().map(String::as_str) == Some("--inspect-stdin") {
        return review::stdin_main();
    }
    // The CLI is identical on all hosts. The existing Mac launcher opts
    // into the native resident explicitly, including for --prepare/--check.
    match args.peek().map(String::as_str) {
        Some("--mac-native") if cfg!(all(target_os = "macos", feature = "mac-native")) => {
            args.next();
        }
        Some("--portable") => return portable::run(args.skip(1)),
        _ => return portable::run(args),
    }
    let opt = parse(args)?;
    let mode = opt.mode.as_str();
    match mode {
        "--help" | "-h" => {
            println!("{HELP}");
            return Ok(());
        }
        "--verify-writer" => {
            let file = opt
                .writer_path
                .clone()
                .unwrap_or_else(|| writer::DEFAULT.into());
            println!("{}", writer::Writer::new(file).verify()?);
            return Ok(());
        }
        "--viewer-check" => {
            println!("{}", ui::viewer(&opt.out)?);
            return Ok(());
        }
        s if s.starts_with("--avatar-") => {
            println!("{}", avatar::run(&opt)?);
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
    assets::local(&opt.home, &opt.checkpoint, mode == "--prepare")?;
    if mode == "--check-export" {
        coreml::provision(&opt.home, true)?;
        println!("PASS Core ML graph + weights");
        return Ok(());
    }
    if matches!(mode, "--check" | "--prepare") {
        println!("PASS Minidora, JevLite, R0, Akebono, Miidu, reranker, Babelea, lci");
        return Ok(());
    }
    eprintln!("モデルを読み込んでいます。");
    let mut m = models::Models::start(
        &opt.home.canonicalize()?,
        &opt.checkpoint.canonicalize()?,
        opt.cpu,
    )?;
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
            "--port 18764",
            "--port 0",
        ] {
            assert!(opts(s).is_err());
        }
    }
}
