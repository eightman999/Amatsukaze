//! Offline topic-level comparisons. Score each query against all statements
//! from its split; the production resident can supply fewer candidates.
use crate::digest;
use crate::{
    models::Models,
    retrieval::{self, Head, Row},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, path::Path};

#[derive(Clone, Serialize, Deserialize)]
pub struct Case {
    pub q: String,
    pub gold: Option<usize>,
    pub kind: String,
    pub matrix: Vec<Row>,
}
#[derive(Serialize, Deserialize)]
pub struct Cases {
    pub statements: Vec<String>,
    pub rows: Vec<Case>,
    pub digest: String,
}
impl Cases {
    pub fn load(m: &mut Models, root: &Path, split: &str) -> Result<Self> {
        let set = fs::read_to_string(root.join(format!("{split}.tsv")))?;
        let mut statements = vec![];
        let mut tasks = vec![];
        for (i, line) in set.lines().enumerate() {
            let parts: Vec<_> = line.split('\t').collect();
            ensure!(
                parts.len() == 4 && parts.iter().all(|f| !f.trim().is_empty()),
                "bad evaluation TSV"
            );
            statements.push(parts[0].to_string());
            for (j, &kind) in ["exact", "paraphrase", "unknown"].iter().enumerate() {
                tasks.push((parts[j + 1], (j < 2).then_some(i), kind));
            }
        }
        let texts: Vec<_> = statements.iter().map(String::as_str).collect();
        let vectors = retrieval::encode(m, &texts)?;
        let mut rows = vec![];
        for (question, gold, kind) in tasks {
            rows.push(Case {
                q: question.into(),
                gold,
                kind: kind.into(),
                matrix: retrieval::matrix(m, question, &texts, &vectors)?,
            });
        }
        Ok(Self {
            statements,
            rows,
            digest: digest(set.as_bytes()),
        })
    }
    pub fn texts(&self) -> Vec<&str> {
        self.statements.iter().map(String::as_str).collect()
    }
}

#[derive(Default, Serialize)]
pub struct Summary {
    pub n: usize,
    pub exact: usize,
    pub paraphrase: usize,
    pub unknown: usize,
    pub wrong: usize,
    pub miss: usize,
    pub false_accept: usize,
}
impl Summary {
    pub fn record(&mut self, c: &Case, pred: Option<usize>) {
        self.n += 1;
        if pred == c.gold {
            match c.kind.as_str() {
                "exact" => self.exact += 1,
                "paraphrase" => self.paraphrase += 1,
                _ => self.unknown += 1,
            }
        } else if pred.is_some() {
            self.wrong += 1;
            self.false_accept += usize::from(c.gold.is_none());
        } else {
            self.miss += 1;
        }
    }
    pub fn hits(&self) -> usize {
        self.n - self.wrong - self.miss
    }
}
pub fn measure(head: &Head, cases: &Cases) -> Result<Summary> {
    let mut summary = Summary::default();
    let texts = cases.texts();
    for case in &cases.rows {
        summary.record(case, head.choose(&case.q, &texts, &case.matrix)?.chosen);
    }
    Ok(summary)
}
fn round(x: f64) -> f64 {
    (x * 10000.).round() / 10000.
}
// Control for merely relaxing the effective threshold. Grant every eligible
// semantic winner the maximum bonus, independent of the lexical search.
// This branch is evaluation-only and never participates in answer selection.
fn unconditional_bonus(m: &mut Models, head: &Head, cases: &Cases) -> Result<Value> {
    let texts = cases.texts();
    let mut probe = head.clone();
    probe.minimum = 0.;
    let mut summary = Summary::default();
    let mut predictions = Vec::new();
    for c in &cases.rows {
        let mut d = probe.choose(&c.q, &texts, &c.matrix)?;
        let mut pred = None;
        if let Some(win) = d.chosen {
            let score = crate::sakiyomi::boost(d.confidence, 1.);
            if score >= head.minimum {
                d.verify_pointer(m.pointer(&d.order, false)?);
                if d.chosen.is_some()
                    && m.verify_pair(&c.q, texts[win])?
                        .is_some_and(|p| crate::support::check(score, p))
                {
                    pred = Some(win);
                }
            }
        }
        summary.record(c, pred);
        predictions.push(pred);
    }
    Ok(json!({"summary":summary,"predictions":predictions}))
}

pub fn audit(m: &mut Models, root: &Path, split: &str, cases: &Cases) -> Result<Value> {
    let mut arms = retrieval::heads()?.arms;
    for name in ["miidu", "lexical", "fusion"] {
        let mut h = arms[name].clone();
        h.guard = !h.guard;
        arms.insert(
            format!(
                "{name}_{}",
                if h.guard { "same_guard" } else { "unguarded" }
            ),
            h,
        );
    }
    let mut report = BTreeMap::new();
    let reference = match split {
        "heldout" => "results.json".to_owned(),
        _ => format!("{split}-results.json"),
    };
    let before: Value = serde_json::from_slice(&fs::read(root.join(reference))?)?;
    ensure!(
        before["set_sha256"] == cases.digest,
        "prior assessment covers different inputs"
    );
    let mut disagreements = 0;
    let mut ptr = 0;
    let mut confirmed = Summary::default();
    let mut verified_rows = vec![];
    let texts = cases.texts();
    let rev: Vec<_> = texts.iter().copied().rev().collect();
    let mut reversed = 0;
    // Reuse the same per-query scores for the permutation controls. Only
    // the deployed fusion arm changes, never the training or reference arms.
    let mut lexical = Vec::new();
    if let Some(engine) = &m.sakiyomi {
        for c in &cases.rows {
            lexical.push(engine.scores(&c.q, &texts)?);
        }
    }
    for (name, head) in &arms {
        let mut summary = Summary::default();
        let mut rows = vec![];
        for (i, c) in cases.rows.iter().enumerate() {
            let mut d = if name == "fusion" {
                head.choose_with(
                    &c.q,
                    &texts,
                    &c.matrix,
                    lexical.get(i).and_then(Option::as_deref),
                )?
            } else {
                head.choose(&c.q, &texts, &c.matrix)?
            };
            if name == "fusion" {
                if let Some(win) = d.chosen {
                    let digits = m.pointer(&d.order, false)?;
                    ensure!(
                        digits == Some(win) && m.pointer(&d.order, true)?.is_none(),
                        "R0 ablation failed"
                    );
                    d.verify_pointer(digits);
                    ptr += 1;
                }
                let cross = match d.chosen {
                    Some(win) => m.verify_pair(&c.q, texts[win])?,
                    None => None,
                };
                let prediction = d
                    .chosen
                    .filter(|_| cross.is_some_and(|p| crate::support::check(d.confidence, p)));
                confirmed.record(c, prediction);
                verified_rows.push(
                    json!({"base":d.chosen,"gold":c.gold,"prediction":prediction,"support":cross}),
                );
                let matrix: Vec<_> = c.matrix.iter().copied().rev().collect();
                let reversed_scores = match &m.sakiyomi {
                    Some(engine) => engine.scores(&c.q, &rev)?,
                    None => None,
                };
                let backwards = head
                    .choose_with(&c.q, &rev, &matrix, reversed_scores.as_deref())?
                    .chosen
                    .map(|x| rev.len() - x - 1);
                reversed += usize::from(d.chosen != backwards);
                disagreements += usize::from(
                    before["arms"]["fusion"]["rows"][i]["prediction"] != json!(d.chosen),
                );
                rows.push(
                    json!({"gold":c.gold,"prediction":d.chosen,"kind":c.kind,"reason":d.reason,
                                "score":round(d.confidence),"margin":round(d.margin)}),
                );
            }
            summary.record(c, d.chosen);
        }
        if name == "fusion" {
            eprintln!(
                "{split}: {}/{} correct, {} wrong, {} missed, {} changed",
                summary.hits(),
                summary.n,
                summary.wrong,
                summary.miss,
                disagreements
            );
            report.insert(name, json!({"summary":summary,"rows":rows}));
        } else {
            report.insert(name, json!({"summary":summary}));
        }
    }
    let mut shuffled = BTreeMap::new();
    if split == "audit" {
        for family in ["miidu", "swarm", "babelea"] {
            let mut rand = 1821u64;
            let mut counts = vec![];
            let head = arms.get("fusion").context("fusion head")?;
            for _ in 0..12 {
                let mut summary = Summary::default();
                for (index, c) in cases.rows.iter().enumerate() {
                    let mut perm: Vec<_> = (0..texts.len()).collect();
                    for i in (1..perm.len()).rev() {
                        rand = rand
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        perm.swap(i, (rand >> 32) as usize % (i + 1));
                    }
                    let mut matrix = c.matrix.clone();
                    for (j, k) in retrieval::FEATURES.iter().enumerate() {
                        if k.contains(family) {
                            for (i, &ix) in perm.iter().enumerate() {
                                matrix[i][j] = c.matrix[ix][j];
                            }
                        }
                    }
                    summary.record(
                        c,
                        head.choose_with(
                            &c.q,
                            &texts,
                            &matrix,
                            lexical.get(index).and_then(Option::as_deref),
                        )?
                        .chosen,
                    );
                }
                counts.push(summary.hits());
            }
            shuffled.insert(family, counts);
        }
    }
    eprintln!(
        "{split}: verified {}/{} correct, {} wrong, {} missed",
        confirmed.hits(),
        confirmed.n,
        confirmed.wrong,
        confirmed.miss
    );
    let mut result = json!({"arms":report,"verified":{"summary":confirmed,"rows":verified_rows},"set_sha256":cases.digest,"head_sha256":digest(retrieval::FROZEN.as_bytes()),
        "disagreement_with_prototype":disagreements,"permuted_correct":shuffled,
        "r0":{"reads":ptr,"accepted_after_erasure":0,"order_disagreement":reversed}});
    if m.sakiyomi.is_some() {
        result["sakiyomi"] = json!(true);
        result["unconditional_bonus"] = unconditional_bonus(m, &arms["fusion"], cases)?;
    }
    Ok(result)
}
pub fn run(m: &mut Models, root: &Path) -> Result<Value> {
    let mut results = BTreeMap::new();
    for split in ["audit", "heldout", "blind", "external"] {
        let cases = Cases::load(m, root, split)?;
        results.insert(split, audit(m, root, split, &cases)?);
    }
    Ok(json!(results))
}
