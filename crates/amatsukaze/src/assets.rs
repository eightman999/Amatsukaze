//! Model locks are compiled into the binary. Network access is confined to
//! --prepare and --stage-axiom. Reuse only byte-identical local files.
use crate::{coreml, hex, process::capture};
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, io::Read, path::Path, process::Command};
use tempfile::NamedTempFile;

const SOURCES: &str = include_str!("../../../scripts/fusion/sources.lock.json");
const LOCK: &str = include_str!("../../../scripts/fusion/models.lock.json");
#[derive(Deserialize)]
struct Model {
    repo: String,
    revision: String,
    files: BTreeMap<String, (u64, String)>,
}
pub fn hash(file: &Path) -> Result<String> {
    // The system C implementation uses the native SHA extensions, even
    // when this controller was built in the debug profile.
    #[cfg(target_os = "macos")]
    if fs::metadata(file).is_ok_and(|m| m.is_file() && m.len() > 8 * 1024 * 1024) {
        let bytes = capture(
            Command::new("/usr/bin/openssl")
                .env_clear()
                .args(["dgst", "-sha256", "-binary"])
                .arg(file.canonicalize()?),
            &[],
            180,
            128,
        )?;
        ensure!(bytes.len() == 32, "digest size");
        return Ok(hex(&bytes));
    }
    let mut reader =
        fs::File::open(file).with_context(|| format!("開けません {}", file.display()))?;
    let mut h = Sha256::new();
    let mut buffer = vec![0_u8; 512 * 1024];
    loop {
        let n = reader.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        h.update(&buffer[..n]);
    }
    Ok(hex(&h.finalize()))
}

fn validate(path: &Path, size: u64, expected: &str) -> Result<()> {
    ensure!(
        path.is_file() && fs::metadata(path)?.len() == size,
        "サイズが違います {}",
        path.display()
    );
    let actual = match expected.len() {
        64 => hash(path)?,
        40 => String::from_utf8(capture(
            Command::new("git")
                .args(["hash-object", "--no-filters", "--"])
                .arg(path),
            &[],
            30,
            200,
        )?)?
        .trim()
        .into(),
        _ => bail!("unknown checksum format"),
    };
    ensure!(
        actual == expected,
        "検証失敗。既存ファイルは保持します {}",
        path.display()
    );
    Ok(())
}
fn download(url: &str, path: &Path) -> Result<()> {
    let ok = Command::new("curl")
        .args([
            "-q",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "-fsSL",
            "--retry",
            "2",
            "--connect-timeout",
            "25",
            "--speed-time",
            "90",
            "--speed-limit",
            "100",
            "--output",
        ])
        .arg(path)
        .arg(url)
        .status()?;
    ensure!(ok.success(), "取得に失敗しました {url}");
    Ok(())
}
fn populate(base: &Path, model: &Model, kind: &str, prepare: bool) -> Result<()> {
    for (file, (size, expected)) in &model.files {
        let relative = match kind {
            "r0" | "jev" if !file.contains(".mlpackage/") => continue,
            "jev" => file.strip_prefix("coreml/").context("Jev package")?,
            _ => file.as_str(),
        };
        let dest = base.join(relative);
        if !dest.try_exists()? {
            ensure!(
                prepare,
                "{} がありません。--prepare で準備できます",
                dest.display()
            );
            // Do not complete, change or repair a user's linked package.
            ensure!(
                !dest
                    .ancestors()
                    .take_while(|p| p != &base)
                    .any(Path::is_symlink),
                "リンク先への書き込みを拒否しました {}",
                dest.display()
            );
            let parent = dest.parent().context("model directory")?;
            fs::create_dir_all(parent)?;
            let tmp = NamedTempFile::new_in(parent)?;
            let url = format!(
                "https://huggingface.co/{}/resolve/{}/{}",
                model.repo, model.revision, file
            );
            eprintln!("取得中 {kind}/{file}");
            download(&url, tmp.path())?;
            validate(tmp.path(), *size, expected)?;
            tmp.persist_noclobber(&dest)?;
        } else {
            validate(&dest, *size, expected)?;
        }
    }
    Ok(())
}
fn build_tool(dest: &Path, project: &Value, binary: &str) -> Result<()> {
    ensure!(!dest.is_symlink(), "unexpected tool symlink");
    let tmp = tempfile::tempdir()?;
    let path = tmp.path();
    let archive = path.join("source.tar.gz");
    let url = format!(
        "https://codeload.github.com/{}/tar.gz/{}",
        project["repo"].as_str().context("repo")?,
        project["revision"].as_str().context("rev")?
    );
    download(&url, &archive)?;
    ensure!(project["sha256"] == hash(&archive)?, "source hash mismatch");
    let src = path.join("source");
    fs::create_dir(&src)?;
    ensure!(
        Command::new("tar")
            .arg("-xzf")
            .arg(&archive)
            .arg("--strip-components=1")
            .arg("-C")
            .arg(&src)
            .status()?
            .success(),
        "source extraction"
    );
    let (mut build, relative) = if binary == "babelea" {
        let mut cmd = Command::new("cargo");
        cmd.args([
            "build",
            "--locked",
            "--release",
            "--features",
            "tiktoken",
            "--bin",
            "babelea",
            "--target-dir",
            "target",
        ]);
        (cmd, "target/release/babelea")
    } else if binary == "sakiyomi" {
        let mut cmd = Command::new("go");
        cmd.env("GOTOOLCHAIN", "local")
            .env("GOWORK", "off")
            .env("GOPROXY", "off")
            .env("CGO_ENABLED", "0")
            .args(["build", "-trimpath", "-o", "sakiyomi", "./cmd/sakiyomi"]);
        (cmd, "sakiyomi")
    } else {
        let mut cmd = Command::new("make");
        cmd.arg("all");
        (cmd, "bin/lci")
    };
    ensure!(
        build.current_dir(&src).status()?.success(),
        "build {binary}"
    );
    let folder = dest.parent().context("bin")?;
    fs::create_dir_all(folder)?;
    let tmp = NamedTempFile::new_in(folder)?;
    fs::copy(src.join(relative), tmp.path())?;
    let license = folder.join(format!("{binary}.LICENSE"));
    if !license.try_exists()? && !license.is_symlink() {
        let mut f = fs::File::create_new(&license)?;
        std::io::copy(&mut fs::File::open(src.join("LICENSE"))?, &mut f)?;
    }
    tmp.persist_noclobber(dest)?;
    Ok(())
}

#[cfg(unix)]
fn local_r0_package(repo: &Path) -> std::path::PathBuf {
    let package = "experiments/r0/artifacts/coreml/r0_mlp_s0.mlpackage";
    let migrated = repo.join("../Takamimusuhi").join(package);
    if migrated.is_dir() {
        migrated
    } else {
        repo.join(package)
    }
}

fn model_files(
    home: &Path,
    models: &BTreeMap<String, Model>,
    prepare: bool,
    reuse_local: bool,
) -> Result<()> {
    #[cfg(not(unix))]
    let _ = reuse_local;
    for kind in ["akebono", "miidu", "tokenizer", "r0", "jev", "reranker"] {
        let root = if kind == "jev" {
            home.join("jev")
        } else {
            home.join("models").join(kind)
        };
        #[cfg(unix)]
        if reuse_local && prepare && matches!(kind, "jev" | "r0") {
            let (package, prior) = if kind == "r0" {
                (
                    "coreml/r0_mlp_s0.mlpackage",
                    local_r0_package(Path::new(".")),
                )
            } else {
                (
                    "jevlite-512.mlpackage",
                    "../open-jev-coreml/artifacts/coreml-swechat-ja-ane-v1/jevlite-512.mlpackage"
                        .into(),
                )
            };
            let target = root.join(package);
            if !target.try_exists()? && prior.is_dir() {
                let parent = target.parent().context("invalid destination")?;
                if !target.is_symlink() {
                    fs::create_dir_all(parent)?;
                    std::os::unix::fs::symlink(fs::canonicalize(prior)?, target)?;
                }
            }
        }
        populate(&root, &models[kind], kind, prepare)?;
    }
    Ok(())
}

/// Fetch only the pinned public checkpoint, never write to a user-supplied path.
#[cfg(feature = "terminal")]
#[allow(dead_code)]
pub fn prepare_minidora(home: &Path, expected: &str) -> Result<()> {
    let models = home.join("models");
    let dest = models.join("minidora.safetensors");
    ensure!(
        !models.is_symlink() && !dest.is_symlink(),
        "リンク先への書き込みを拒否しました"
    );
    fs::create_dir_all(&models)?;
    let tmp = NamedTempFile::new_in(&models)?;
    download(
        "https://huggingface.co/summerAIO/minidora/resolve/53404e26476550a0504575477e7c71235573183c/model.safetensors",
        tmp.path(),
    )?;
    validate(tmp.path(), 16_363_808, expected)?;
    tmp.persist_noclobber(dest)?;
    Ok(())
}

#[cfg(feature = "terminal")]
#[allow(dead_code)]
pub fn prepare_portable(home: &Path) -> Result<()> {
    fs::create_dir_all(home)?;
    model_files(home, &serde_json::from_str(LOCK)?, true, false)?;
    coreml::provision(home, false)
}

pub fn local(home: &Path, checkpoint: &Path, prepare: bool) -> Result<()> {
    let source: Value = serde_json::from_str(SOURCES)?;
    let models: BTreeMap<String, Model> = serde_json::from_str(LOCK)?;
    ensure!(
        source["minidora"]["sha256"] == hash(checkpoint)?,
        "Minidora チェックポイントが異なります"
    );
    if prepare {
        fs::create_dir_all(home)?;
    }
    model_files(home, &models, prepare, true)?;
    for (binary, name, version) in [
        ("babelea", "Babelea", "babelea 0.4.0"),
        ("lci", "adaptive-local-ci", "lci 1.1.0"),
    ] {
        let dest = home.join("bin").join(binary);
        if prepare && !dest.try_exists()? {
            build_tool(&dest, &source[name], binary)?;
        }
        ensure!(
            dest.is_file(),
            "{} がありません。--prepare が必要です",
            dest.display()
        );
        let text = String::from_utf8(capture(
            Command::new(&dest).arg("--version"),
            &[],
            10,
            1024,
        )?)?;
        ensure!(
            text.trim().split(" (").next() == Some(version),
            "expected {version}"
        );
    }
    if prepare {
        coreml::provision(home, false)?;
    } else {
        coreml::check(home)?;
    }
    Ok(())
}

#[cfg(feature = "resident-api")]
#[allow(dead_code)]
pub fn sakiyomi(home: &Path, prepare: bool) -> Result<std::path::PathBuf> {
    let source: Value = serde_json::from_str(SOURCES)?;
    // bin/ can be shared with another checkout.
    let folder = home.join("sakiyomi");
    let dest = folder.join("sakiyomi");
    ensure!(
        !folder.is_symlink() && !dest.is_symlink(),
        "unexpected sakiyomi link"
    );
    if prepare && !dest.try_exists()? {
        build_tool(&dest, &source["sakiyomi"], "sakiyomi")?;
    }
    ensure!(
        dest.is_file(),
        "sakiyomi がありません。--prepare --sakiyomi で準備してください"
    );
    let version = capture(
        Command::new(&dest).env_clear().arg("--version"),
        &[],
        5,
        1024,
    )?;
    ensure!(
        version.trim_ascii() == b"sakiyomi v0.4.1",
        "expected sakiyomi v0.4.1"
    );
    dest.canonicalize().map_err(Into::into)
}

pub fn check_writer(file: &Path) -> Result<()> {
    let source: Value = serde_json::from_str(SOURCES)?;
    ensure!(
        source["writer"]["sha256"] == hash(file)?,
        "local writer SHA-256 mismatch"
    );
    Ok(())
}
pub fn stage_axiom(dir: &Path, prepare: bool) -> Result<()> {
    let models: BTreeMap<String, Model> = serde_json::from_str(LOCK)?;
    for name in ["base", "axiom"] {
        populate(&dir.join(name), &models[name], name, prepare)?;
    }
    Ok(())
}

#[cfg(feature = "resident-api")]
#[allow(dead_code)]
pub fn cuda(home: &Path) -> Result<()> {
    let pins: BTreeMap<String, String> =
        serde_json::from_str(include_str!("../../../scripts/fusion/cuda/lock.json"))?;
    for (name, expected) in pins {
        let path = home.join(&name);
        ensure!(hash(&path)? == expected, "CUDA artifact mismatch: {name}");
    }
    ensure!(
        home.join("bin/babelea").is_file() && home.join("bin/python").is_file(),
        "missing CUDA tools"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    #[test]
    fn r0_lookup_handles_clean_legacy_and_migrated_layouts() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let repo = temp.path().join("Amatsukaze");
        fs::create_dir(&repo)?;
        assert!(!local_r0_package(&repo).exists());
        let package = "experiments/r0/artifacts/coreml/r0_mlp_s0.mlpackage";
        let legacy = repo.join(package);
        fs::create_dir_all(&legacy)?;
        assert_eq!(local_r0_package(&repo), legacy);
        let migrated = temp.path().join("Takamimusuhi").join(package);
        fs::create_dir_all(&migrated)?;
        assert_eq!(
            local_r0_package(&repo).canonicalize()?,
            migrated.canonicalize()?
        );
        Ok(())
    }

    #[test]
    fn checked_locked_blobs() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let f = temp.path().join("model.bin");
        fs::write(&f, b"abc")?;
        validate(&f, 3, "f2ba8f84ab5c1bce84a7b441cb1959cfc7093b7f")?;
        validate(&f, 3, &crate::digest(b"abc"))?;
        assert!(validate(&f, 3, &crate::digest(b"def")).is_err());
        assert!(validate(&f, 4, &crate::digest(b"abc")).is_err());
        let models: BTreeMap<String, Model> = serde_json::from_str(LOCK)?;
        for m in models.values() {
            assert_eq!(m.revision.len(), 40);
            for (name, (size, hash)) in &m.files {
                assert!(
                    Path::new(name)
                        .components()
                        .all(|c| matches!(c, std::path::Component::Normal(_)))
                );
                assert!(*size > 0 && matches!(hash.len(), 40 | 64));
            }
        }
        Ok(())
    }
}
