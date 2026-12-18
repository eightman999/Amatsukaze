//! Measure the actual dialogue route, independently of the all-candidate
//! benchmark. Every question and statement is sent through a temporary
//! individual, in order, with a real stop/restart between writing and recall.
use crate::{
    provider::Provider,
    resident::{self, Session},
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, path::Path};

pub fn run(session: &Session, provider: &Provider, writer: bool) -> Result<Value> {
    let mut result = BTreeMap::new();
    let ask = |topic: &str, question: &str| -> Result<(String, Value)> {
        provider.take_trace();
        let response = resident::request(
            session.port,
            "/v1/kamimusuhi/talk",
            Some(json!({"subject":topic,"message":question})),
        )?;
        let trace = provider.take_trace().context("no provider response")?;
        ensure!(
            response["history_saved"] == true && response["task_id"].is_string(),
            "turn not saved"
        );
        Ok((
            response["response"]
                .as_str()
                .context("empty reply")?
                .to_owned(),
            trace,
        ))
    };
    for split in ["blind", "heldout"] {
        let set = fs::read_to_string(Path::new("evaluation/fusion").join(format!("{split}.tsv")))?;
        let tests: Vec<_> = set
            .lines()
            .map(|s| s.split('\t').collect::<Vec<_>>())
            .collect();
        ensure!(
            tests.len() == 12
                && tests
                    .iter()
                    .all(|f| f.len() == 4 && f.iter().all(|s| !s.starts_with('/'))),
            "unexpected conversation set"
        );
        let mut seed = vec![];
        {
            let _process = session.start()?;
            for row in &tests {
                let (_, stats) = ask(split, row[0])?;
                seed.push(stats["route"].clone());
            }
        }
        let _process = session.start()?;
        let mut rows = vec![];
        let mut correct = [0usize; 3];
        let (mut wrong, mut miss, mut off_route) = (0, 0, 0);
        for (col, kind) in ["exact", "paraphrase", "unknown"].into_iter().enumerate() {
            for (i, case) in tests.iter().enumerate() {
                let (answer, t) = ask(split, case[1 + col])?;
                let route = t["route"].as_str().context("route")?;
                let cited = tests.iter().position(|r| answer.contains(r[0]));
                let expected = (col < 2).then_some(i);
                let outcome = match route {
                    "recall"
                        if t["evidence_id"].is_string() && cited.is_some() && expected == cited =>
                    {
                        correct[col] += 1;
                        "cited"
                    }
                    "recall" => {
                        wrong += 1;
                        "wrong"
                    }
                    "abstain" | "confirm" if expected.is_none() && cited.is_none() => {
                        correct[col] += 1;
                        "withheld"
                    }
                    "abstain" | "confirm" => {
                        miss += 1;
                        "miss"
                    }
                    _ => {
                        off_route += 1;
                        "outside_recall"
                    }
                };
                rows.push(json!({"index":i,"kind":kind,"cited":cited,"route":route,"result":outcome,
                    "lane":t["retrieval"]["lane"],"candidates":t["retrieval"]["n"],"reason":t["retrieval"]["reason"],"ms":t["ms"]}));
            }
            eprintln!("{split} {kind} {}/12", correct[col]);
        }
        let hits = correct.iter().sum::<usize>();
        ensure!(hits + wrong + miss + off_route == 36, "accounting");
        result.insert(
            split,
            json!({"sha256":crate::digest(set.as_bytes()),"seed":seed,
            "summary":{"correct":hits,"wrong":wrong,"miss":miss,"off_route":off_route,"n":36,
                "exact":correct[0],"paraphrase":correct[1],"unknown":correct[2]},"rows":rows}),
        );
    }
    Ok(json!({"writer":writer,"turns":96,"shortlists":provider.selections(),"runs":result}))
}
