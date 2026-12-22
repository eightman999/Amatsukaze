//! Per-turn lexical evidence. Never give the external tool the resident
//! directory, real IDs, or statements outside the final allowed candidate set.
use crate::{language::focus, process::capture};
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

pub struct Engine {
    pub cli: PathBuf,
    pub required: bool,
}

impl Engine {
    // Never count a fallback as a successful evaluation of the hybrid.
    pub fn scores(&self, q: &str, texts: &[&str]) -> Result<Option<Vec<f64>>> {
        if texts.len() < 2 {
            return Ok(None);
        }
        match search(&self.cli, q, texts) {
            Ok(scores) => Ok(Some(scores)),
            Err(_) if !self.required => {
                eprintln!("sakiyomi 検索に失敗したため、この質問は既存検索だけで処理します。");
                Ok(None)
            }
            Err(err) => Err(err),
        }
    }
}

#[derive(Deserialize)]
struct Reply {
    id: String,
    status: String,
    hits: Option<Vec<Hit>>,
}
#[derive(Deserialize)]
struct Hit {
    doc_index: usize,
    fact_id: String,
    lexical_score: f64,
}

// sakiyomi indexes fact_id along with body. Punctuation adds no search tokens.
fn local_id(i: usize) -> String {
    "!".repeat(i + 1)
}

fn decode(bytes: &[u8], n: usize) -> Result<Vec<f64>> {
    let reply: Reply = serde_json::from_slice(bytes)?;
    ensure!(
        reply.id == "turn" && reply.status == "ok",
        "sakiyomi search failed"
    );
    let mut scores = vec![0.; n];
    for hit in reply.hits.unwrap_or_default() {
        let i = hit.doc_index;
        ensure!(
            i < n
                && scores[i] == 0.
                && hit.fact_id == local_id(i)
                && hit.lexical_score.is_finite()
                && hit.lexical_score > 0.,
            "invalid sakiyomi hit"
        );
        scores[i] = hit.lexical_score;
    }
    Ok(scores)
}

fn search(cli: &Path, q: &str, texts: &[&str]) -> Result<Vec<f64>> {
    ensure!((1..=32).contains(&texts.len()), "sakiyomi candidate count");
    let mut builder = tempfile::Builder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(fs::Permissions::from_mode(0o700));
    }
    let tmp = builder.prefix("mio-sakiyomi-").tempdir()?;
    let rows: Vec<_> = texts.iter().enumerate().map(|(i, body)| {
        json!({"fact_id":local_id(i), "body":body, "scope":"local", "valid_from":1})
    }).collect();
    fs::write(tmp.path().join("rows.json"), serde_json::to_vec(&rows)?)?;
    let run = |args: &[&str], input: &[u8]| {
        capture(
            Command::new(cli)
                .args(args)
                .current_dir(tmp.path())
                .env_clear()
                .env("HOME", tmp.path())
                .env("TMPDIR", tmp.path()),
            input,
            5,
            1024 * 1024,
        )
    };
    let bytes = run(
        &["ingest", "--workdir", ".", "--input", "rows.json", "--json"],
        &[],
    )?;
    let ledger: Value = serde_json::from_slice(&bytes)?;
    ensure!(
        ledger["status"] == "ok"
            && ledger["ingested_count"] == texts.len()
            && ledger["total_ledger_records"] == texts.len(),
        "sakiyomi ingest failed"
    );
    let req =
        json!({"id":"turn","op":"search","query":focus(q),"scope":"local","top_k":texts.len()});
    let bytes = run(&["rpc", "--workdir", "."], format!("{req}\n").as_bytes())?;
    tmp.close()?;
    decode(&bytes, texts.len())
}

// Only corroborate a clear semantic winner. Cap the odds multiplier at 4,
// attenuate by the lexical runner-up, and never demote a semantic-only hit.
pub fn corroborate(scores: &[f64], winner: usize, p: f64) -> f64 {
    if scores.len() < 2 || scores[winner] <= 0. {
        return p;
    }
    let best = scores[winner];
    let rival = scores
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != winner)
        .map(|(_, s)| *s)
        .fold(0., f64::max);
    if best <= rival {
        return p;
    }
    boost(p, 1. - rival / best)
}

pub fn boost(p: f64, lead: f64) -> f64 {
    let multiplier = 4_f64.powf(lead);
    p * multiplier / (1. - p + p * multiplier)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_unique_shared_winner_gets_credit() {
        for scores in [&[0., 0.][..], &[1., 1.], &[0., 2.], &[1., 2.], &[7.]] {
            assert_eq!(corroborate(scores, 0, 0.2), 0.2);
        }
        assert_eq!(corroborate(&[1., 0.], 0, 0.2), 0.5);
        let partial = corroborate(&[2., 1.], 0, 0.2);
        assert!(partial > 0.2 && partial < 0.5);
        assert_eq!(partial, corroborate(&[1., 2.], 1, 0.2));
    }

    #[test]
    fn never_accept_foreign_or_duplicate_indices() {
        let hit = json!({"doc_index":1,"fact_id":"!!","lexical_score":1.});
        let read = |hits: Value| {
            decode(
                json!({"id":"turn","status":"ok","hits":hits})
                    .to_string()
                    .as_bytes(),
                2,
            )
        };
        assert_eq!(read(Value::Null).unwrap(), vec![0., 0.]);
        assert_eq!(read(json!([hit])).unwrap(), vec![0., 1.]);
        assert!(read(json!([hit, hit])).is_err());
        for (key, value) in [
            ("doc_index", json!(2)),
            ("fact_id", json!("!")),
            ("lexical_score", json!(-1)),
        ] {
            let mut bad = hit.clone();
            bad[key] = value;
            assert!(read(json!([bad])).is_err());
        }
    }

    #[test]
    fn ordinary_turns_fall_back_but_evaluation_fails_on_unavailable_engine() {
        let temp = tempfile::tempdir().unwrap();
        let mut engine = Engine {
            cli: temp.path().join("missing"),
            required: true,
        };
        assert!(engine.scores("色は？", &["箱は赤。"]).unwrap().is_none());
        let docs = ["箱は赤。", "机は黒。"];
        assert!(engine.scores("色は？", &docs).is_err());
        engine.required = false;
        assert!(engine.scores("色は？", &docs).unwrap().is_none());
    }

    #[test]
    fn agreement_does_not_replace_the_winner_or_bypass_vetoes() {
        use crate::retrieval::{Head, Row};
        let mut head = Head {
            features: vec![],
            mean: [0.; 16],
            scale: [1.; 16],
            weights: [0.; 16],
            bias: 0.,
            minimum: 0.35,
            margin: 0.15,
            guard: true,
        };
        head.weights[0] = 1.;
        let row = |logit| {
            let mut r: Row = [0.; 16];
            r[0] = logit;
            r
        };
        let q = "箱の色は何色？";
        let docs = ["箱の色は赤。", "机の色は黒。"];
        let lex = [5., 0.];
        let rows = [row(-1.), row(-5.)];
        assert_eq!(head.choose(q, &docs, &rows).unwrap().reason, "low_support");
        let choose = |texts: &[&str], r: &[Row]| head.choose_with(q, texts, r, Some(&lex)).unwrap();
        let mut decision = choose(&docs, &rows);
        assert_eq!(decision.chosen, Some(0));
        decision.verify_pointer(Some(1));
        assert_eq!(decision.chosen, None);
        assert_eq!(decision.reason, "r0_mismatch");
        assert_eq!(choose(&docs, &[row(-1.), row(1.)]).chosen, Some(1));
        assert_eq!(choose(&docs, &[row(1.), row(0.9)]).reason, "ambiguous");
        assert_eq!(
            choose(&["箱の色は赤。", "箱の色は白。"], &rows).reason,
            "ambiguous"
        );
        assert_eq!(
            choose(&["箱は二個。", "机は一台。"], &rows).reason,
            "different_attribute"
        );
        let mut conflict = rows;
        conflict[0][10] = 1.;
        assert!(choose(&docs, &conflict).chosen.is_none());
        assert!(head.choose_with(q, &docs, &rows, Some(&[1.])).is_err());
    }
}
