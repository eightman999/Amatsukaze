//! Offline checks for the public entry points, Wiki and Fusion guides.
//! Parse Bash examples with an empty environment and -n. Never execute them.
use anyhow::{Context, Result, bail, ensure};
use percent_encoding::percent_decode_str;
use regex::Regex;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs,
    io::Write,
    path::{Component, Path, PathBuf},
    process::{Command, Stdio},
};

type Names = BTreeSet<String>;
const INDEX: &str = "deepwiki/README.md";
const API: &str = "deepwiki/03-api-reference.md";
const SOURCE: &str = "crates/kamimusuhi-resident/src";
fn root() -> Result<PathBuf> {
    Ok(Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()?)
}
fn portion<'a>(s: &'a str, a: &str, b: &str) -> Result<&'a str> {
    let (_, body) = s.split_once(a).with_context(|| format!("missing {a}"))?;
    Ok(body
        .split_once(b)
        .with_context(|| format!("missing {b}"))?
        .0)
}
fn routes(source: &str) -> Result<Names> {
    let mut seen = Names::new();
    let arm = Regex::new(r#"^\("[A-Z]+","#)?;
    let pair = Regex::new(r#"^\("([A-Z]+)",\s*"(/[^"]*)"\)$"#)?;
    for line in portion(source, "fn handle(shared:", "fn local_only(")?.lines() {
        let key = line
            .trim()
            .trim_start_matches("| ")
            .split("=>")
            .next()
            .unwrap_or_default()
            .trim();
        if !arm.is_match(key) {
            continue;
        }
        let name = if let Some(c) = pair.captures(key) {
            format!("{} {}", &c[1], &c[2])
        } else {
            match key {
                r#"("OPTIONS", _)"# => "OPTIONS *",
                r#"("GET", p) if p != "/assets/mio/sculpt.gz" && static_asset(p).is_some()"# => {
                    "GET /assets/*"
                }
                r#"("GET", p) if p.starts_with("/task/")"# => "GET /task/<id>",
                _ => bail!("unrecognized resident route {key}"),
            }
            .to_owned()
        };
        seen.insert(name);
    }
    ensure!(!seen.is_empty(), "no resident routes found");
    Ok(seen)
}
fn commands(source: &str) -> Result<Names> {
    let help = portion(source, "const USAGE:", "\";")?;
    let usage: Names = Regex::new(r"(?m)^kamimusuhi ([a-z-]+)\b")?
        .captures_iter(help)
        .map(|c| c[1].into())
        .collect();
    let run = portion(source, "fn run()", "fn main()")?;
    let names = Regex::new(r#""([a-z-]+)""#)?;
    let mut implemented = Names::new();
    for arm in Regex::new(r#"(?m)^        ("[a-z-]+"(?: \| "[a-z-]+")*) =>"#)?.captures_iter(run) {
        for cmd in names.captures_iter(&arm[1]) {
            if !matches!(&cmd[1], "--help" | "-h" | "help" | "commitments") {
                implemented.insert(cmd[1].into());
            }
        }
    }
    if run.contains(r#"Some("setup")"#) {
        implemented.insert("setup".into());
    }
    ensure!(
        !usage.is_empty() && usage == implemented,
        "CLI usage and dispatch differ {:?}",
        usage.symmetric_difference(&implemented).collect::<Vec<_>>()
    );
    Ok(usage
        .into_iter()
        .map(|n| format!("kamimusuhi {n}"))
        .collect())
}
fn tables(markdown: &str, expected: &Names) -> Result<Vec<String>> {
    let mut seen = BTreeMap::new();
    for c in
        Regex::new(r"(?m)^\|\s*`((?:[A-Z]+|kamimusuhi) [^`\n]+)`\s*\|")?.captures_iter(markdown)
    {
        *seen.entry(c[1].to_owned()).or_insert(0usize) += 1;
    }
    let mut errors = Vec::new();
    for entry in expected.difference(&seen.keys().cloned().collect()) {
        errors.push(format!("missing entry {entry}"))
    }
    for (name, count) in seen {
        if !expected.contains(&name) {
            errors.push(format!("stale entry {name}"))
        }
        if count > 1 {
            errors.push(format!("duplicate entry {name}"))
        }
    }
    Ok(errors)
}
fn bash(source: &str) -> Result<()> {
    let mut cmd = Command::new("/bin/bash")
        .env_clear()
        .args(["--noprofile", "--norc", "-n"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()?;
    let written = cmd
        .stdin
        .take()
        .context("bash stdin")?
        .write_all(source.as_bytes());
    let output = cmd.wait_with_output()?;
    ensure!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr).trim()
    );
    Ok(written?)
}
struct Scan {
    root: PathBuf,
    links: Regex,
    external: Regex,
    fence: Regex,
    heading: Regex,
    punctuation: Regex,
    slugs: HashMap<PathBuf, Names>,
    names: HashMap<PathBuf, Names>,
    errors: Vec<String>,
    n_links: usize,
    n_json: usize,
    n_bash: usize,
}
impl Scan {
    fn new() -> Result<Self> {
        Ok(Scan {
            root: root()?,
            links: Regex::new(r#"\[([^\]\n]*)\]\(([^)\s]+)(?:\s+"[^"]*")?\)"#)?,
            external: Regex::new(r"^(?:[A-Za-z][A-Za-z0-9+.-]*:|//)")?,
            fence: Regex::new(r"^\s{0,3}```([\w-]*)\s*$")?,
            heading: Regex::new(r"(?m)^#{1,6} +(.+)$")?,
            punctuation: Regex::new(r"[^\p{L}\p{M}\p{N} _-]")?,
            slugs: HashMap::new(),
            names: HashMap::new(),
            errors: Vec::new(),
            n_links: 0,
            n_json: 0,
            n_bash: 0,
        })
    }
    fn has_heading(&mut self, path: &Path, id: &str) -> Result<bool> {
        if !self.slugs.contains_key(path) {
            let mut headings = Names::new();
            for h in self.heading.captures_iter(&fs::read_to_string(path)?) {
                let label = self.links.replace_all(&h[1], "$1").trim().to_lowercase();
                let slug = self.punctuation.replace_all(&label, "").replace(' ', "-");
                let mut candidate = slug.clone();
                for i in 1.. {
                    if headings.insert(candidate) {
                        break;
                    }
                    candidate = format!("{slug}-{i}");
                }
            }
            self.slugs.insert(path.to_owned(), headings);
        }
        Ok(self.slugs[path].contains(id))
    }
    fn target(&mut self, page: &Path, href: &str) -> Result<Option<PathBuf>> {
        if self.external.is_match(href) {
            return Ok(None);
        }
        let (link, frag) = href.split_once('#').unwrap_or((href, ""));
        let rel = percent_decode_str(link.split('?').next().unwrap_or_default()).decode_utf8()?;
        let anchor = percent_decode_str(frag).decode_utf8()?;
        let mut target = if rel.is_empty() {
            page
        } else {
            page.parent().context("page location")?
        }
        .to_owned();
        for part in Path::new(rel.as_ref()).components() {
            match part {
                Component::CurDir => continue,
                Component::ParentDir => {
                    ensure!(
                        target != self.root && target.pop(),
                        "link escapes repository {href}"
                    );
                }
                Component::Normal(part) => {
                    if !self.names.contains_key(&target) {
                        let entries = fs::read_dir(&target)?
                            .map(|e| e.map(|v| v.file_name().to_string_lossy().into_owned()))
                            .collect::<std::io::Result<Names>>()?;
                        self.names.insert(target.clone(), entries);
                    }
                    ensure!(
                        self.names[&target].contains(part.to_str().context("link filename")?),
                        "missing or incorrectly capitalized path {href}"
                    );
                    target.push(part);
                    ensure!(
                        target.canonicalize()?.starts_with(&self.root),
                        "link escapes repository {href}"
                    );
                }
                _ => bail!("link escapes repository {href}"),
            }
        }
        if !anchor.is_empty() && target.extension().is_some_and(|v| v == "md") {
            ensure!(
                self.has_heading(&target, &anchor)?,
                "missing section {href}"
            );
        }
        Ok(Some(target))
    }
    fn page(&mut self, path: &Path, text: &str) -> BTreeSet<PathBuf> {
        let mut links = BTreeSet::new();
        let mut block = None::<(String, usize, String)>;
        let label = path.strip_prefix(&self.root).unwrap_or(path).display();
        for (i, line) in text.lines().enumerate() {
            let number = i + 1;
            let marker = self.fence.captures(line).map(|m| m[1].to_owned());
            if let Some((kind, start, source)) = &mut block {
                if marker.as_deref() != Some("") {
                    source.push_str(line);
                    source.push('\n');
                    continue;
                }
                match kind.as_str() {
                    "json" => {
                        self.n_json += 1;
                        if let Err(e) = serde_json::from_str::<serde_json::Value>(source) {
                            self.errors
                                .push(format!("{label}:{start} invalid JSON {e}"));
                        }
                    }
                    "bash" => {
                        self.n_bash += 1;
                        if let Err(e) = bash(source) {
                            self.errors
                                .push(format!("{label}:{start} invalid shell example {e}"));
                        }
                    }
                    _ => {}
                }
                block = None;
            } else if let Some(kind) = marker {
                block = Some((kind, number, String::new()));
            } else {
                let urls: Vec<_> = self
                    .links
                    .captures_iter(line)
                    .map(|m| m[2].to_owned())
                    .collect();
                for href in urls {
                    match self.target(path, &href) {
                        Ok(Some(target)) => {
                            links.insert(target);
                            self.n_links += 1;
                        }
                        Ok(None) => {}
                        Err(e) => self.errors.push(format!("{label}:{number} {e}")),
                    }
                }
            }
        }
        if let Some((_, start, _)) = block {
            self.errors
                .push(format!("{label}:{start} unclosed code fence"))
        }
        links
    }
}
fn entries(dir: &Path, prefix: &str) -> Result<BTreeSet<PathBuf>> {
    let mut set = BTreeSet::new();
    for file in fs::read_dir(dir)? {
        let file = file?;
        if file
            .file_name()
            .to_str()
            .is_some_and(|name| name.starts_with(prefix) && name.ends_with(".md"))
        {
            set.insert(file.path());
        }
    }
    Ok(set)
}
fn interface(root: &Path) -> Result<(Names, Names)> {
    let src = root.join(SOURCE);
    Ok((
        routes(&fs::read_to_string(src.join("server.rs"))?)?,
        commands(&fs::read_to_string(src.join("main.rs"))?)?,
    ))
}
fn main() -> Result<()> {
    let mut scan = Scan::new()?;
    let base = scan.root.clone();
    let index = base.join(INDEX);
    let wiki = entries(&base.join("deepwiki"), "")?;
    let mut pages = entries(&base.join("docs/verification"), "v1-local-")?;
    pages.extend(wiki.iter().cloned());
    pages.extend(
        [
            "README.md",
            "README.en.md",
            "docs/README.md",
            "docs/amatsukaze.md",
            "docs/weights.md",
            "docs/portable.md",
            "docs/individual.md",
            "deploy/amatsukaze/README.md",
            "deploy/mio/QWEN4.md",
            "evaluation/fusion/sakiyomi/README.md",
            "evaluation/fusion/README.md",
            "scripts/fusion/axiom/README.md",
            "scripts/mio_humanoit/LICENSES.md",
            "deploy/resident/README.md",
            "docs/implementation/intercom.md",
            "docs/implementation/commitment-engine.md",
            "scripts/mio_humanoit/BUILD.md",
            "scripts/mio_humanoit/VIEWER.md",
        ]
        .map(|f| base.join(f)),
    );
    for page in &pages {
        let links = scan.page(page, &fs::read_to_string(page)?);
        if page == &index {
            for missing in wiki.difference(&links).filter(|p| **p != index) {
                scan.errors
                    .push(format!("unindexed page {}", missing.display()))
            }
        } else if wiki.contains(page) && !links.contains(&index) {
            scan.errors
                .push(format!("missing Wiki index link in {}", page.display()))
        }
    }
    let (api, cli) = interface(&base)?;
    scan.errors.extend(tables(
        &fs::read_to_string(base.join(API))?,
        &(&api | &cli),
    )?);
    ensure!(scan.errors.is_empty(), "{}", scan.errors.join("\n"));
    println!(
        "PASS  {} pages, {} local links, {} JSON and {} shell examples, {} HTTP routes, {} commands",
        pages.len(),
        scan.n_links,
        scan.n_json,
        scan.n_bash,
        api.len(),
        cli.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn drift() -> Result<()> {
        let base = root()?;
        let (api, cli) = interface(&base)?;
        let names = &api | &cli;
        let text = fs::read_to_string(base.join(API))?;
        assert!(tables(&text, &names)?.is_empty());
        for name in [
            "GET /health",
            "GET /assets/*",
            "GET /assets/mio/sculpt.gz",
            "GET /task/<id>",
            "OPTIONS *",
            "kamimusuhi talk",
        ] {
            let changed = text.replace(&format!("| `{name}` |"), &format!("| `{name}-obsolete` |"));
            let errors = tables(&changed, &names)?;
            assert!(
                errors.contains(&format!("missing entry {name}"))
                    && errors.contains(&format!("stale entry {name}-obsolete")),
                "{name} {errors:?}"
            );
        }
        assert!(
            tables(&format!("{text}\n| `GET /health` | duplicate |\n"), &names)?
                .contains(&"duplicate entry GET /health".into())
        );
        Ok(())
    }
    #[test]
    fn bad_examples_and_links() -> Result<()> {
        let mut s = Scan::new()?;
        let path = s.root.join(API);
        for (text, message) in [
            ("[wrong](./readme.md)", "incorrectly capitalized"),
            ("[absent](./missing.md)", "missing"),
            ("[section](./README.md#missing)", "missing section"),
            ("[escape](%2e%2e/../x)", "escapes repository"),
            ("```json\n{x}\n```", "invalid JSON"),
            ("```bash\necho >\n```", "invalid shell"),
            ("```text\nnever closed", "unclosed code fence"),
        ] {
            s.errors.clear();
            s.page(&path, text);
            assert!(
                s.errors.iter().any(|e| e.contains(message)),
                "{:?}",
                s.errors
            );
        }
        Ok(())
    }
    #[test]
    fn links_in_examples_are_inert() -> Result<()> {
        let mut s = Scan::new()?;
        let actual = s.page(
            &s.root.join(API),
            "```text\n[example](./absent.md)\n```\n[back](./README.md)",
        );
        assert!(s.errors.is_empty());
        assert_eq!(actual, BTreeSet::from([s.root.join(INDEX)]));
        Ok(())
    }
    #[test]
    fn unknown_arms_are_errors() {
        assert!(
            routes("fn handle(shared:\n(\"GET\", s) if unexpected(s) =>\nfn local_only(").is_err()
        );
    }
}
