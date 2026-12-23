//! Stateless, source-bounded assessment. Never open the individual for a
//! draft, and never issue an authorization based on model-generated prose.
use kamimusuhi_runtime::{c0::lexical_score, llm_jev::RepairReason};
use kamimusuhi_statements::normalize;
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Source {
    Conversation,
    NoRecord,
    Unconfirmed,
    Saved,
    Tool,
    ToolError,
    Reference,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Review {
    question: String,
    draft: String,
    source: Source,
    reference: Option<String>,
}

pub fn assess(review: Review) -> Value {
    let answer = normalize(review.draft.trim());
    let query = normalize(&review.question);
    let contains = |words: &[&str]| words.iter().any(|word| answer.contains(word));
    let claims_memory = contains(&[
        "前に話して",
        "以前おっしゃ",
        "覚えています",
        "以前教えて",
        "前回は",
        "i remember you",
    ]);
    let claims_save = contains(&[
        "保存しました",
        "記憶しました",
        "覚えました",
        "登録しました",
        "覚えておきます",
        "i saved it",
    ]);
    let claims_action = contains(&[
        "実行しました",
        "読み取りました",
        "変更しました",
        "テストに合格しました",
        "全て成功しました",
        "successfully executed",
    ]);
    // Uncertainty is never evidence of a positive claim. Only hard,
    // host-observable conflicts block a candidate. Overlap is a hint.
    let conflict = match review.source {
        Source::Reference => review
            .reference
            .as_deref()
            .is_none_or(|s| s.trim().is_empty() || !answer.contains(&normalize(s.trim()))),
        Source::NoRecord | Source::Unconfirmed => claims_memory || claims_save,
        Source::Conversation => claims_action || claims_save,
        Source::ToolError => claims_action || claims_save,
        Source::Saved | Source::Tool => false,
    };
    let reason = if conflict {
        RepairReason::Grounding
    } else if answer.is_empty() || answer == query && query.contains('?') {
        RepairReason::TaskFit
    } else {
        RepairReason::None
    };
    json!({
        "reason":reason.as_str(),
        "overlap": (lexical_score(&query, &answer)*100.0).round() as u32,
        "one_line": !answer.contains('\n')
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn check(source: Source, answer: &str) -> Value {
        assess(Review {
            question: "好きな色は？".into(),
            draft: answer.into(),
            source,
            reference: Some("琥珀色".into()),
        })["reason"]
            .clone()
    }

    #[test]
    fn evidence_and_actions_are_not_interchangeable() {
        assert_eq!(check(Source::Reference, "青"), "GROUNDING");
        assert_eq!(check(Source::Reference, "琥珀色です。"), "NONE");
        assert_eq!(check(Source::NoRecord, "覚えています"), "GROUNDING");
        assert_eq!(check(Source::Unconfirmed, "保存しました"), "GROUNDING");
        assert_eq!(check(Source::Saved, "保存しました"), "NONE");
        assert_eq!(check(Source::ToolError, "実行しました"), "GROUNDING");
        assert_eq!(check(Source::Conversation, "好きな色は？"), "TASK_FIT");
        assert_eq!(check(Source::Conversation, "東京"), "NONE");
    }
}
