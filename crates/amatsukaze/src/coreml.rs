//! Reconstruct the exact Akebono Core ML package from the locked FP32
//! checkpoint. The fixed graph, RoPE table and layout contain no learned
//! weights. An unknown model revision or partial package cannot pass.
use crate::digest;
use anyhow::{Context, Result, ensure};
use half::f16;
use serde_json::Value;
use std::{fs, path::Path};

const MANIFEST: &[u8] = include_bytes!("../native/akebono/Manifest.json");
const MODEL: &[u8] = include_bytes!("../native/akebono/model.mlmodel");
const ROPE: &[u8] = include_bytes!("../native/akebono/rope.f16");
const LAYOUT: &str = include_str!("../native/akebono/layout.tsv");
const DELTA: &str = "a0f4b75289c45c8df12d1d98ecf27aae44f695b093529b947aee6d8af6502d08";
const PACKAGE: &str = "akebono-128.mlpackage";

fn compile(input: &[u8]) -> Result<Vec<u8>> {
    let length = u64::from_le_bytes(input.get(..8).context("missing header")?.try_into()?) as usize;
    ensure!(
        length <= 4 * 1024 * 1024 && length + 8 < input.len(),
        "safetensors header"
    );
    let index: Value = serde_json::from_slice(&input[8..8 + length])?;
    let source = &input[8 + length..];
    let mut weights = Vec::with_capacity(53_180_224);
    let count = LAYOUT.lines().count();
    ensure!(count == 36, "invalid model layout");
    weights.extend_from_slice(&(count as u32).to_le_bytes());
    weights.extend_from_slice(&2u32.to_le_bytes());
    weights.resize(64, 0);
    for row in LAYOUT.lines() {
        let (name, n) = row.split_once('\t').context("malformed graph layout")?;
        let bytes = n.parse::<usize>()?;
        ensure!(bytes % 64 == 0 && bytes <= 10_485_760, "invalid buffer");
        let start = weights.len() + 64;
        for value in [0x1_dead_beef_u64, bytes as u64, start as u64] {
            weights.extend_from_slice(&value.to_le_bytes());
        }
        weights.resize(start, 0);
        match name {
            "@cos" => weights.extend_from_slice(&ROPE[..8192]),
            "@sin" => weights.extend_from_slice(&ROPE[8192..]),
            "@zero" => weights.resize(start + bytes, 0),
            "@causal" => {
                for i in 0..128 {
                    for j in 0..128 {
                        let val = if j > i { -10000. } else { 0. };
                        weights.extend_from_slice(&f16::from_f32(val).to_le_bytes());
                    }
                }
            }
            _ => {
                let (key, offset) = match name.split_once('+') {
                    Some((key, v)) => (key, v.parse::<usize>()?),
                    None => (name, 0),
                };
                let item = &index[key];
                let span: [usize; 2] = serde_json::from_value(item["data_offsets"].clone())?;
                ensure!(
                    item["dtype"] == "F32" && span[0] <= span[1] && span[1] <= source.len(),
                    "bad tensor"
                );
                let data = &source[span[0]..span[1]];
                let slice = data
                    .get(4 * offset..4 * offset + bytes * 2)
                    .context("missing weight")?;
                for b in slice.chunks_exact(4) {
                    let number = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    weights.extend_from_slice(&f16::from_f32(number).to_le_bytes());
                }
            }
        }
        ensure!(weights.len() == start + bytes, "layout mismatch");
    }
    ensure!(
        digest(&weights) == DELTA,
        "generated Core ML model does not match the reference"
    );
    Ok(weights)
}
pub fn check(home: &Path) -> Result<()> {
    let folder = home.join(PACKAGE);
    let data = folder.join("Data/com.apple.CoreML");
    ensure!(
        fs::read(folder.join("Manifest.json"))? == MANIFEST
            && fs::read(data.join("model.mlmodel"))? == MODEL
            && crate::assets::hash(&data.join("weights/weight.bin"))? == DELTA,
        "Akebono Core ML integrity"
    );
    Ok(())
}
fn materialize(root: &Path, source: &Path) -> Result<()> {
    let package = root.join(PACKAGE);
    let base = package.join("Data/com.apple.CoreML");
    fs::create_dir_all(base.join("weights"))?;
    fs::write(package.join("Manifest.json"), MANIFEST)?;
    fs::write(base.join("model.mlmodel"), MODEL)?;
    fs::write(
        base.join("weights/weight.bin"),
        compile(&fs::read(source)?)?,
    )?;
    check(root)
}
pub fn provision(home: &Path, rehearse: bool) -> Result<()> {
    let dest = home.join(PACKAGE);
    if dest.try_exists()? && !rehearse {
        return check(home);
    }
    let tmp = tempfile::tempdir_in(home)?;
    materialize(tmp.path(), &home.join("models/akebono/model.safetensors"))?;
    if !rehearse {
        ensure!(
            !dest.is_symlink() && !dest.try_exists()?,
            "refusing overwrite"
        );
        fs::rename(tmp.path().join(PACKAGE), dest)?;
    }
    check(home)
}

// Core ML compiles packages to an OS-specific directory. Keep that directory
// stable for the framework's accelerator cache. Never load partially built,
// obsolete, symlinked or locally modified compiled files.
fn inventory(root: &Path) -> Result<Vec<(String, String)>> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<(String, String)>, depth: u8) -> Result<()> {
        ensure!(
            depth < 10 && !dir.is_symlink() && dir.is_dir(),
            "invalid cache directory"
        );
        for child in fs::read_dir(dir)? {
            let item = child?;
            let path = item.path();
            if item.file_type()?.is_dir() {
                walk(root, &path, out, depth + 1)?;
            } else {
                ensure!(
                    item.file_type()?.is_file() && out.len() < 256,
                    "invalid compiled model file"
                );
                let name = path.strip_prefix(root)?.to_str().context("path encoding")?;
                if name != "manifest.json" {
                    out.push((name.to_string(), crate::assets::hash(&path)?));
                }
            }
        }
        Ok(())
    }
    let mut items = vec![];
    walk(root, root, &mut items, 0)?;
    items.sort_unstable();
    ensure!(!items.is_empty(), "empty compiled model");
    Ok(items)
}

fn validate_cache(dir: &Path) -> Result<()> {
    let actual = inventory(dir)?;
    let manifest = dir.join("manifest.json");
    ensure!(
        fs::metadata(&manifest)?.len() < 131072
            && fs::read(&manifest)? == serde_json::to_vec(&actual)?,
        "compiled model inventory changed"
    );
    Ok(())
}

pub fn compiled(home: &Path, binary: &Path) -> Result<(std::path::PathBuf, &'static str)> {
    use crate::process::capture;
    use std::process::Command;
    let version = capture(Command::new("/usr/bin/uname").arg("-rm"), &[], 4, 2048)?;
    let locks = include_str!("../../../scripts/fusion/models.lock.json");
    let key = digest(format!("mac-v1:{version:?}:{locks}:{DELTA}:{}", digest(MODEL)).as_bytes());
    let dir = home.join(format!("compiled-{}", &key[..24]));
    if dir.try_exists()? || dir.is_symlink() {
        validate_cache(&dir)?;
        return Ok((dir, "reused"));
    }
    let work = tempfile::Builder::new()
        .prefix(".mio-compile-")
        .tempdir_in(home)?;
    capture(
        Command::new(binary)
            .arg("--compile")
            .arg(home)
            .arg(work.path())
            .env_clear()
            .env("PATH", "/usr/bin:/bin"),
        &[],
        120,
        1024,
    )?;
    let manifest = inventory(work.path())?;
    fs::write(
        work.path().join("manifest.json"),
        serde_json::to_vec(&manifest)?,
    )?;
    if dir.try_exists()? || dir.is_symlink() {
        validate_cache(&dir)?;
        return Ok((dir, "reused"));
    }
    fs::rename(work.path(), &dir)?;
    Ok((dir, "built"))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn partial_or_changed_cache_never_reused() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let file = tmp.path().join("weights");
        fs::write(&file, b"local weights")?;
        assert!(validate_cache(tmp.path()).is_err());
        fs::write(
            tmp.path().join("manifest.json"),
            serde_json::to_vec(&inventory(tmp.path())?)?,
        )?;
        validate_cache(tmp.path())?;
        fs::write(&file, b"unexpected")?;
        assert!(validate_cache(tmp.path()).is_err());
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&file, tmp.path().join("alias"))?;
            assert!(inventory(tmp.path()).is_err());
        }
        Ok(())
    }
}
