use crate::{
    envelope::{Fact, key},
    language::{compare, focus, supports, terms},
    models::{Models, floats},
    process::capture,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    path::Path,
    process::Command,
};

pub const FEATURES: [&str; 16] = [
    "miidu",
    "swarm_local",
    "swarm_sequence",
    "swarm_structure",
    "swarm_consensus",
    "babelea",
    "coverage",
    "overlap",
    "key_match",
    "attribute_match",
    "attribute_conflict",
    "attribute_missing",
    "focus_miidu",
    "sym_miidu",
    "focus_swarm",
    "consensus_miidu",
];
pub type Row = [f64; 16];
pub const FROZEN: &str = include_str!("../../../scripts/fusion/head.json");
#[derive(Serialize, Deserialize, Clone)]
pub struct Head {
    pub features: Vec<String>,
    pub mean: Row,
    pub scale: Row,
    pub weights: Row,
    pub bias: f64,
    pub minimum: f64,
    pub margin: f64,
    pub guard: bool,
}
#[derive(Serialize, Deserialize)]
pub struct Heads {
    pub sha256: BTreeMap<String, String>,
    pub arms: BTreeMap<String, Head>,
}
pub fn heads() -> Result<Heads> {
    let model: Heads = serde_json::from_str(FROZEN)?;
    ensure!(
        model.arms.contains_key("fusion")
            && model
                .arms
                .values()
                .all(|h| h.features == FEATURES && h.scale.iter().all(|s| *s > 0.)),
        "invalid schema"
    );
    Ok(model)
}

fn babelea(home: &Path, q: &str, docs: &[&str]) -> Result<Vec<f64>> {
    let tmp = tempfile::Builder::new().prefix("mio-pack-").tempdir()?;
    let cli = home.join("bin/babelea").canonicalize()?;
    let rows: Vec<_> = docs
        .iter()
        .map(|d| d.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect();
    fs::write(
        tmp.path().join("rows.txt"),
        format!("{}\n", rows.join("\n")),
    )?;
    let run = |args: &[&str], input: &[u8]| {
        capture(
            Command::new(&cli)
                .args(args)
                .current_dir(tmp.path())
                .env_clear()
                .env("HOME", tmp.path()),
            input,
            8,
            524288,
        )
    };
    run(
        &["export", "rows.txt", "turn.bpack", "--pack", "evidence"],
        &[],
    )?;
    let msg = format!("{}\n", json!({"query":q}));
    let bytes = run(
        &[
            "pipe",
            "turn.bpack",
            "--budget",
            "800",
            "--top-k",
            "8",
            "--emit-slots",
        ],
        msg.as_bytes(),
    )?;
    let record: Value = serde_json::from_slice(&bytes)?;
    ensure!(record["query"] == q, "pack query mismatch");
    if record["passthrough"] != false
        || !matches!(record["confidence"].as_str(), Some("grounded" | "partial"))
    {
        return Ok(vec![0.; rows.len()]);
    }
    let slots = record["slots"].as_array().context("no slots")?;
    Ok(rows
        .iter()
        .map(|s| {
            slots
                .iter()
                .position(|v| v == s)
                .map(|pos| 1. / (1 + pos) as f64)
                .unwrap_or_default()
        })
        .collect())
}

pub struct View {
    miidu: Vec<f32>,
    swarm: Vec<f32>,
    focused: Vec<f32>,
    symmetric: Vec<f32>,
    short_swarm: Vec<f32>,
    tokens: HashSet<String>,
    key: String,
}
impl View {
    pub fn new(m: &mut Models, text: &str, query: bool) -> Result<Self> {
        let name = key(text);
        let sym = focus(text);
        let short = if !query && !name.is_empty() {
            &name
        } else {
            &sym
        };
        let r = m.embed(text, if query { "query" } else { "doc" }, short, &sym)?;
        Ok(Self {
            miidu: floats(&r, "miidu", 768)?,
            swarm: floats(&r, "swarm", 1024)?,
            focused: floats(&r, "focused", 768)?,
            symmetric: floats(&r, "symmetric", 768)?,
            short_swarm: floats(&r, "consensus", 1024)?,
            tokens: terms(text),
            key: name,
        })
    }
    fn row(&self, d: &View, babelea: f64, q: &str, text: &str) -> Row {
        fn dot(a: &[f32], b: &[f32]) -> f64 {
            a.iter()
                .zip(b)
                .map(|(&x, &y)| f64::from(x) * f64::from(y))
                .sum()
        }
        let peer = |i: usize| {
            dot(
                &self.swarm[i * 256..(i + 1) * 256],
                &d.swarm[i * 256..(i + 1) * 256],
            )
        };
        let miidu = dot(&self.miidu, &d.miidu);
        let focus = dot(&self.focused, &d.focused);
        let hits = self.tokens.intersection(&d.tokens).count() as f64;
        let union = self.tokens.union(&d.tokens).count().max(1);
        let [same, conflict, missing] = compare(q, text);
        [
            miidu,
            peer(0),
            peer(1),
            peer(2),
            peer(3),
            babelea,
            hits / self.tokens.len().max(1) as f64,
            hits / union as f64,
            f64::from(!self.key.is_empty() && self.key == d.key),
            same,
            conflict,
            missing,
            focus,
            dot(&self.symmetric, &d.symmetric),
            dot(&self.short_swarm[768..], &d.short_swarm[768..]),
            miidu.min(focus),
        ]
    }
}
pub fn matrix(m: &mut Models, q: &str, texts: &[&str], vectors: &[View]) -> Result<Vec<Row>> {
    ensure!(
        !texts.is_empty() && texts.len() == vectors.len() && texts.len() <= 32,
        "misaligned documents"
    );
    let query = View::new(m, q, true)?;
    // The portable session uses the frozen without_babelea head. Keep the
    // native path strict: never silently drop an unavailable local CLI.
    let slots = if m.portable {
        vec![0.; texts.len()]
    } else {
        babelea(&m.home, q, texts)?
    };
    Ok(vectors
        .iter()
        .zip(slots)
        .zip(texts)
        .map(|((v, b), s)| query.row(v, b, q, s))
        .collect())
}
pub fn encode(m: &mut Models, texts: &[&str]) -> Result<Vec<View>> {
    texts.iter().map(|s| View::new(m, s, false)).collect()
}

#[derive(Debug)]
pub struct Decision {
    pub chosen: Option<usize>,
    pub reason: &'static str,
    pub confidence: f64,
    pub margin: f64,
    pub order: Vec<usize>,
}
impl Decision {
    fn none(reason: &'static str, confidence: f64, margin: f64) -> Self {
        Self {
            chosen: None,
            reason,
            confidence,
            margin,
            order: vec![],
        }
    }
    pub fn verify_pointer(&mut self, actual: Option<usize>) {
        if self.chosen != actual {
            *self = Self::none("r0_mismatch", self.confidence, self.margin);
        }
    }
}
impl Head {
    pub fn score(&self, row: &Row) -> f64 {
        let z = self.bias
            + (0..16)
                .map(|j| (row[j] - self.mean[j]) * self.weights[j] / self.scale[j])
                .sum::<f64>();
        1. / (1. + (-z.clamp(-35., 35.)).exp())
    }
    pub fn choose(&self, q: &str, texts: &[&str], rows: &[Row]) -> Result<Decision> {
        self.choose_with(q, texts, rows, None)
    }
    pub fn choose_with(
        &self,
        q: &str,
        texts: &[&str],
        rows: &[Row],
        lexical: Option<&[f64]>,
    ) -> Result<Decision> {
        ensure!(
            lexical.is_none_or(
                |v| v.len() == texts.len() && v.iter().all(|x| x.is_finite() && *x >= 0.)
            ),
            "invalid lexical scores"
        );
        ensure!(
            texts.len() == rows.len() && rows.iter().flatten().all(|x| x.is_finite()),
            "invalid matrix"
        );
        if texts.is_empty() {
            return Ok(Decision::none("empty", 0., 0.));
        }
        let scores: Vec<_> = rows.iter().map(|r| self.score(r)).collect();
        ensure!(scores.iter().all(|s| s.is_finite()), "invalid scores");
        let mut order: Vec<_> = (0..rows.len()).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        let top = scores[order[0]];
        if self.guard {
            order.retain(|&i| rows[i][10] == 0.);
        }
        let Some(&i) = order.first() else {
            return Ok(Decision::none("different_attribute", top, 0.));
        };
        let s = scores[i];
        let gap = s - order
            .iter()
            .copied()
            .find(|&k| texts[k] != texts[i])
            .map_or(0., |k| scores[k]);
        if self.guard && !supports(q, texts[i]) {
            return Ok(Decision::none("different_attribute", s, gap));
        }
        // Keep the original margin as a veto. Lexical agreement cannot
        // resolve a close race, an attribute conflict or competing versions.
        let confidence = match lexical {
            Some(scores) if gap >= self.margin => crate::sakiyomi::corroborate(scores, i, s),
            _ => s,
        };
        if confidence < self.minimum {
            return Ok(Decision::none("low_support", s, gap));
        }
        let name = key(texts[i]);
        if gap < self.margin
            || (!name.is_empty() && texts.iter().any(|&t| t != texts[i] && key(t) == name))
        {
            return Ok(Decision::none("ambiguous", s, gap));
        }
        Ok(Decision {
            chosen: Some(i),
            reason: if confidence > s {
                "grounded_sakiyomi"
            } else {
                "grounded"
            },
            confidence,
            margin: gap,
            order,
        })
    }
    pub fn retrieve(&self, m: &mut Models, q: &str, docs: &[Fact]) -> Result<Decision> {
        let texts: Vec<_> = docs.iter().map(|d| d.text.as_str()).collect();
        if texts.is_empty() {
            return Ok(Decision::none("empty", 0., 0.));
        }
        let vectors = encode(m, &texts)?;
        let rows = matrix(m, q, &texts, &vectors)?;
        let lexical = match &m.sakiyomi {
            Some(engine) => engine.scores(q, &texts)?,
            None => None,
        };
        let mut result = self.choose_with(q, &texts, &rows, lexical.as_deref())?;
        if result.chosen.is_some() {
            result.verify_pointer(m.pointer(&result.order, false)?);
        }
        Ok(result)
    }
}
