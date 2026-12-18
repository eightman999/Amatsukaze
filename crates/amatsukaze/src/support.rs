//! Separate check for whether a single candidate can answer the query.
//! Only synthetic train and dev rows are used to set the threshold.
use crate::models::Models;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fs, path::Path};

pub fn calibrate(m: &mut Models, root: &Path) -> Result<Value> {
    let mut pairs = vec![];
    let mut positive = vec![];
    let mut negative = vec![];
    let head = crate::retrieval::heads()?;
    for split in ["train", "dev"] {
        let raw = fs::read_to_string(root.join(format!("{split}.tsv")))?;
        ensure!(
            head.sha256[split] == crate::digest(raw.as_bytes()),
            "calibration file changed"
        );
        for line in raw.lines() {
            let row: Vec<_> = line.split('\t').collect();
            ensure!(row.len() == 4, "invalid calibration example");
            let mut values = vec![];
            for i in 1..4 {
                let p = m
                    .verify_pair(row[i], row[0])?
                    .context("missing local pair model")?;
                if i == 3 {
                    negative.push(p);
                } else {
                    positive.push(p);
                }
                values.push(p);
            }
            pairs.push(values);
        }
    }
    let mut best = None;
    // Cost of a false assertion is four times the cost of asking again.
    // Break ties in favor of the middle of the longest optimal interval.
    let mut low = 0;
    let mut high = 0;
    let mut run_start = 0;
    for i in 1..=999 {
        let t = f64::from(i) / 1000.;
        let fp = negative.iter().filter(|x| **x >= t).count();
        let missed = positive.iter().filter(|x| **x < t).count();
        let cost = 4 * fp + missed;
        if best.is_none_or(|prev| cost < prev) {
            best = Some(cost);
            low = i;
            high = i;
            run_start = i;
        } else if best == Some(cost) {
            if i - run_start >= high - low {
                low = run_start;
                high = i;
            }
        } else {
            run_start = i + 1;
        }
    }
    let threshold = f64::from(low + high) / 2000.;
    Ok(
        json!({"pairs":pairs,"minimum":threshold,"positive":positive.len(),"negative":negative.len(),
        "false_accept":negative.iter().filter(|x|**x>=threshold).count(),
        "miss":positive.iter().filter(|x|**x<threshold).count(),
        "train_sha256":head.sha256["train"],"dev_sha256":head.sha256["dev"]}),
    )
}

/// Independent confirmation of an existing proposal. Never promote a
/// different statement or bypass a missing field, conflict or failed pointer.
pub fn check(original: f64, cross: f64) -> bool {
    fn log_odds(p: f64) -> f64 {
        let p = p.clamp(1e-6, 1. - 1e-6);
        (p / (1. - p)).ln()
    }
    // The cross encoder was trained on retrieval pairs rather than personal
    // dialogue. Limit its influence, especially on informal paraphrases.
    log_odds(original) + 0.5 * log_odds(cross).clamp(-5., 5.) >= log_odds(0.35)
}
pub fn study(m: &mut Models, root: &Path) -> Result<Value> {
    use crate::evaluation::Summary;
    let mut report = std::collections::BTreeMap::new();
    let original: Value = serde_json::from_slice(&fs::read(root.join("native-results.json"))?)?;
    for split in ["audit", "heldout", "blind", "external"] {
        let baseline = &original[split];
        let raw = fs::read_to_string(root.join(format!("{split}.tsv")))?;
        ensure!(
            crate::digest(raw.as_bytes()) == baseline["set_sha256"]
                && crate::digest(crate::retrieval::FROZEN.as_bytes()) == baseline["head_sha256"],
            "snapshot mismatch"
        );
        let data: Vec<Vec<_>> = raw.lines().map(|l| l.split('\t').collect()).collect();
        let mut current = Summary::default();
        let mut standalone = Summary::default();
        let mut rows = Vec::new();
        for (i, rec) in baseline["arms"]["fusion"]["rows"]
            .as_array()
            .context("prior rows")?
            .iter()
            .enumerate()
        {
            let choice = rec["prediction"].as_u64().map(|x| x as usize);
            let question = data[i / 3][1 + i % 3];
            let case = crate::evaluation::Case {
                q: question.into(),
                kind: rec["kind"].as_str().context("kind")?.into(),
                gold: rec["gold"].as_u64().map(|x| x as usize),
                matrix: vec![],
            };
            let cross = match choice {
                Some(j) => m.verify_pair(question, data[j][0])?,
                None => None,
            };
            let s = rec["score"].as_f64().context("score")?;
            let prediction = choice.filter(|_| cross.is_some_and(|p| check(s, p)));
            current.record(&case, prediction);
            standalone.record(&case, choice.filter(|_| cross.is_some_and(|p| p >= 0.713)));
            rows.push(
                json!({"base":choice,"gold":case.gold,"prediction":prediction,"support":cross}),
            );
        }
        eprintln!(
            "{split} blend {}/{} wrong {} miss {}. Hard gate {}/{} wrong {} miss {}.",
            current.hits(),
            current.n,
            current.wrong,
            current.miss,
            standalone.hits(),
            standalone.n,
            standalone.wrong,
            standalone.miss
        );
        report.insert(
            split,
            json!({"summary":current,"standalone_gate":standalone,"rows":rows}),
        );
    }
    Ok(json!(report))
}
