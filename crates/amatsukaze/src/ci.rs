//! adaptive-local-ci sees only module markers in an empty Git repository.
//! No model, user utterance, filename or task command is passed to a shell.
use crate::process::capture;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
    process::Command,
};

const CONFIG: &str = include_str!("../../../scripts/fusion/lci.json");
fn git(dir: &Path) -> Command {
    let mut git = Command::new("git");
    git.current_dir(dir)
        .env_clear()
        .env("PATH", "/usr/bin:/bin:/opt/homebrew/bin")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .args([
            "-c",
            "core.fsmonitor=false",
            "-c",
            "core.hooksPath=/dev/null",
        ]);
    git
}
fn list<'a>(v: &'a Value, key: &str) -> Result<&'a [Value]> {
    v[key]
        .as_array()
        .map(Vec::as_slice)
        .context("invalid planner data")
}
fn strval(v: &Value) -> Result<&str> {
    v.as_str().context("planner string")
}
fn changed<'a>(
    root: &Path,
    paths: &BTreeMap<&str, &'a str>,
    global: &[&str],
) -> Result<BTreeSet<&'a str>> {
    let mut modules = BTreeSet::new();
    for args in [
        &[
            "diff",
            "--no-renames",
            "--no-ext-diff",
            "--name-only",
            "-z",
            "HEAD",
        ][..],
        &["ls-files", "--others", "--exclude-standard", "-z"],
    ] {
        let out = capture(
            git(root)
                .args(args)
                .arg("--")
                .args(paths.keys())
                .args(global),
            &[],
            12,
            2_097_152,
        )?;
        for name in out.split(|b| *b == 0).filter(|f| !f.is_empty()) {
            let s = String::from_utf8_lossy(name);
            if global.contains(&s.as_ref()) {
                return Ok(paths.values().copied().collect());
            }
            for (&path, &module) in paths {
                if s == path
                    || s.strip_prefix(path)
                        .is_some_and(|tail| tail.starts_with('/'))
                {
                    modules.insert(module);
                }
            }
        }
    }
    Ok(modules)
}

pub fn plan(home: &Path) -> Result<Value> {
    let config: Value = serde_json::from_str(CONFIG)?;
    ensure!(config["trusted"] == false, "planner must run untrusted");
    let modules = list(&config, "modules")?;
    let mut paths = BTreeMap::from([
        ("scripts/amatsukaze", "fusion"),
        ("scripts/Amatsukaze.command", "fusion"),
        ("scripts/fusion", "fusion"),
        ("evaluation/fusion", "fusion"),
        ("scripts/check-docs", "local"),
        ("scripts/demo-local", "local"),
        ("scripts/ci-local.sh", "local"),
        ("deepwiki", "local"),
        ("README.md", "local"),
        ("README.en.md", "local"),
        ("docs/amatsukaze.md", "local"),
    ]);
    for m in modules {
        paths.insert(strval(&m["path"])?, strval(&m["id"])?);
    }
    let global = list(&config, "global_invalidate_paths")?
        .iter()
        .map(strval)
        .collect::<Result<Vec<_>>>()?;
    let affected = changed(Path::new("."), &paths, &global)?;
    let tmp = tempfile::tempdir()?;
    let repo = tmp.path().join("scope");
    let cfg = tmp.path().join("lci.json");
    fs::write(&cfg, CONFIG)?;
    fs::create_dir(&repo)?;
    capture(
        git(&repo).args(["init", "--quiet", "--template="]),
        &[],
        10,
        2048,
    )?;
    for m in modules {
        let folder = repo.join(strval(&m["path"])?);
        fs::create_dir_all(&folder)?;
        if affected.contains(strval(&m["id"])?) {
            let name = if m["language"] == "rust" {
                "changed.rs"
            } else {
                "changed.js"
            };
            fs::write(folder.join(name), [])?;
        }
    }
    let payload = capture(
        Command::new(home.join("bin/lci").canonicalize()?)
            .current_dir(&repo)
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env("HOME", tmp.path())
            .arg("--repo")
            .arg(&repo)
            .arg("--config")
            .arg(cfg)
            .arg("--shared-state")
            .arg(tmp.path().join("state"))
            .args(["plan", "--adaptive", "--json"]),
        &[],
        15,
        1024 * 1024,
    )?;
    let report: Value = serde_json::from_slice(&payload)?;
    ensure!(
        report["schema"] == "lci.report.v1"
            && report["mode"] == "plan_only"
            && report["command"] == "plan"
            && report["exit_code"] == 0,
        "unexpected local CI report"
    );
    let allowed = list(&config, "tasks")?;
    let mut ids = vec![];
    for task in list(&report["plan_and_results"], "selected_tasks")? {
        let id = strval(&task["id"])?;
        ensure!(allowed.iter().any(|t| t["id"] == id), "unknown task");
        ids.push(id);
    }
    Ok(
        json!({"mode":"plan_only","modules":affected,"tasks":ids,"history":report["history_freshness"]["state"]}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn plan_dependencies_are_known_and_acyclic() -> Result<()> {
        let config: Value = serde_json::from_str(CONFIG)?;
        let mut remaining: BTreeMap<_, _> = list(&config, "modules")?
            .iter()
            .map(|m| {
                Ok((
                    strval(&m["id"])?,
                    list(m, "deps")?
                        .iter()
                        .map(strval)
                        .collect::<Result<BTreeSet<_>>>()?,
                ))
            })
            .collect::<Result<_>>()?;
        let tasks: BTreeSet<_> = list(&config, "tasks")?
            .iter()
            .map(|m| strval(&m["module"]))
            .collect::<Result<_>>()?;
        assert_eq!(remaining.keys().copied().collect::<BTreeSet<_>>(), tasks);
        let mut done = BTreeSet::new();
        while !remaining.is_empty() {
            let n = remaining.len();
            remaining.retain(|id, deps| {
                if deps.is_subset(&done) {
                    done.insert(*id);
                    false
                } else {
                    true
                }
            });
            ensure!(
                remaining.len() < n,
                "unknown dependency or cycle {remaining:?}"
            );
        }
        Ok(())
    }
}
