//! One short-lived, read-only snapshot for the private Mio gateway.
//! No network listener, migrations, writer lease, trace, or user-controlled path.
#[path = "mio-recall/assessment.rs"]
mod assessment;

use kamimusuhi_core::{
    continuity::ContinuityStore,
    evidence::{EvidenceKind, EvidenceRecord},
};
use kamimusuhi_runtime::{
    c0::lexical_score,
    dialogue_recall::operator_statements,
    identity_gate::{MANIFEST_FILE, Manifest, PENDING_FILE},
};
use kamimusuhi_statements as statements;
use kamimusuhi_store_sqlite::SqliteStore;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    error::Error,
    fs,
    io::{self, Read},
    path::Path,
    process::ExitCode,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    subject: String,
    query: String,
    proposal: Option<String>,
}

fn relevant(query: &str, key: &str) -> bool {
    if key.chars().count() < 2 || matches!(key, "今回" | "前回" | "自分" | "今後" | "これから")
    {
        return false;
    }
    if query.contains(key) {
        return true;
    }
    // Ignore shared sentence framing, e.g. 好きな飲み物 must not match 好きな色.
    let topic = key
        .trim_start_matches("好きな")
        .trim_start_matches("お気に入りの");
    topic.chars().count() >= 2
        && (query.contains(topic)
            || (topic.chars().count() >= 5 && lexical_score(topic, query) >= 0.70))
}

fn snapshot(dir: &Path, req: Request) -> Result<Value, Box<dyn Error>> {
    let db = dir.join("kamimusuhi.sqlite");
    let path = dir.join(MANIFEST_FILE);
    if dir.is_symlink()
        || db.is_symlink()
        || path.is_symlink()
        || dir.join(PENDING_FILE).try_exists()?
        || req.subject.is_empty()
        || req.subject.len() > 64
        || !req
            .subject
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
    {
        return Err("invalid scope".into());
    }
    let accepted: Manifest = serde_json::from_slice(&fs::read(path)?)?;
    accepted.validate()?;
    let store = SqliteStore::open_read_snapshot(&db)?;
    let [individual] = store.individuals()?[..] else {
        return Err("ambiguous individual".into());
    };
    let id = individual.individual_id;
    if accepted.binding.individual_id != id
        || accepted.binding.root_commit_id != individual.root_commit_id
    {
        return Err("identity mismatch".into());
    }
    store.load_head(id)?;
    let (rows, latest) = operator_statements(&store, id, &req.subject)?;
    let verified = |row: &EvidenceRecord| -> Result<bool, Box<dyn Error>> {
        let Some(turn) = row.turn_id else {
            return Ok(false);
        };
        let events = store.evidence_for_turn(id, turn)?;
        Ok(events.iter().any(|e| {
            e.kind == EvidenceKind::SystemEvent
                && e.session_id == row.session_id
                && e.payload["event"] == "memory_writeback_verified"
                && e.payload["input_evidence_id"] == json!(row.evidence_id)
        }))
    };
    let q = statements::normalize(&req.query);
    let safe = statements::safe(&q);
    let proposal = req.proposal.as_deref().unwrap_or("");
    let topic = statements::key(proposal);
    let permitted = safe
        && !topic.is_empty()
        && statements::factual(proposal)
        && statements::safe(&statements::normalize(proposal));
    let mut present = false;
    let mut revision = None;
    let mut candidates = Vec::new();
    for row in rows.iter().rev() {
        let Some(text) = row.payload["text"].as_str() else {
            continue;
        };
        let key = statements::key(text);
        if !(permitted && key == topic || safe && relevant(&q, &key)) || !verified(row)? {
            continue;
        }
        if permitted && key == topic {
            revision = Some(row.evidence_id);
            present |= text == proposal;
        }
        if safe
            && relevant(&q, &key)
            && text.chars().count() <= 112
            && statements::safe(&statements::normalize(text))
        {
            candidates.push((
                lexical_score(&q, &key),
                json!({
                    "id": row.evidence_id, "text": text, "key":key
                }),
            ));
        }
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    let candidates: Vec<_> = candidates
        .into_iter()
        .take(8)
        .map(|(_, value)| value)
        .collect();
    let receipt = match latest {
        Some(row) if permitted && row.payload["text"] == proposal && verified(&row)? => row.turn_id,
        _ => None,
    };
    Ok(
        json!({"safe":safe, "recall":statements::recall(&q), "candidates":candidates,
        "permitted":permitted, "revision":revision, "existing":revision.is_some(), "present":present, "receipt":receipt}),
    )
}

fn run() -> Result<(), Box<dyn Error>> {
    let input = io::stdin().lock();
    let value = match std::env::args().nth(1).as_deref() {
        Some("--assess") => assessment::assess(serde_json::from_reader(input.take(524_288))?),
        None => snapshot(
            Path::new("individual"),
            serde_json::from_reader(input.take(16_384))?,
        )?,
        _ => return Err("unknown operation".into()),
    };
    serde_json::to_writer(io::stdout().lock(), &value)?;
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(_) => {
            eprintln!("Mio snapshot unavailable");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn avoid_generic_matches() {
        assert!(relevant("前に話した好きな色は何だっけ", "好きな色"));
        assert!(relevant("どんな飲み物が好き？", "好きな飲み物"));
        assert!(!relevant("好きな色は何だっけ", "好きな飲み物"));
        assert!(!relevant("こんにちは", "好きな色"));
    }
}
