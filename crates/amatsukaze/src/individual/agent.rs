//! One normal entry point. Only evidence IDs and numeric diagnostics leave
//! the reply path. Expert routing never grants a side-effecting capability.
use crate::{
    ci,
    envelope::{self, Fact, Turn},
    examples::Program,
    models::Models,
    numbers, remote,
    retrieval::{self, Head},
    review,
    rpc::Pipe,
    support,
};
use crate::{
    mio::{Control, NAME},
    writer::{self, Writer},
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    time::Instant,
};

pub struct Agent {
    models: Models,
    head: Head,
    remote: Option<Pipe>,
    writer: Option<Writer>,
}
type Answer = (&'static str, String);
fn social(s: &str) -> bool {
    re!(r"おはよ|こんにちは|こんばんは|元気|おつかれ|お疲れ|ありがとう|よろしく|雑談|ただいま|おやすみ|最近どう|眠い|疲れた|落ち込|楽しい|嬉しい|うれしい|暇|何をしよう").is_match(s)
}
fn code(s: &str) -> bool {
    re!(r"(?i)コード|プログラム|デバッグ|エラー|テスト|関数|実装|リファクタ|rust|c\+\+|c言語|cpp\b")
        .is_match(s)
}
fn no_action(s: &str) -> bool {
    re!(r"(?:実行|テスト|作成|検証|計算|コマンド|ツール)(?:は|を|も)?(?:しない|禁止|不要|せず|なし|を?使わず)|方針だけ|説明だけ|計画だけ|コード不要|実行しなくて|動かさない|書かないで").is_match(s)
}
fn external(s: &str) -> bool {
    re!(r"(?i)送信して|投稿して|予約して|購入して|削除して|起動して|電源を|デプロイして|pushして|実行して").is_match(s)
}
fn assignments(facts: &[Fact]) -> (String, Value) {
    let mut groups = BTreeMap::<String, BTreeSet<&str>>::new();
    for f in facts {
        let k = envelope::key(&f.text);
        if !k.is_empty() {
            groups.entry(k).or_default().insert(&f.text);
        }
    }
    let mut found = BTreeSet::new();
    let mut rows = vec![];
    for f in facts.iter().rev() {
        let key = envelope::key(&f.text);
        if groups.get(&key).is_some_and(|t| t.len() == 1)
            && f.text.chars().count() <= 160
            && envelope::safe(&f.text)
            && found.insert(key)
        {
            rows.push(f);
            if rows.len() >= 6 {
                break;
            }
        }
    }
    rows.reverse();
    let mut out = String::from("この会話で参照できる内容です。");
    for row in &rows {
        let prefix = if row.quote() != row.text && envelope::key(row.quote()).is_empty() {
            format!("{}　", envelope::key(&row.text))
        } else {
            String::new()
        };
        out.push_str(&format!(
            "\n- {prefix}「{}」",
            row.quote().split_whitespace().collect::<Vec<_>>().join(" ")
        ));
    }
    if rows.is_empty() {
        out = "この会話で確認できる決定事項はまだありません。".into();
    }
    (out, json!(rows.iter().map(|f| &f.id).collect::<Vec<_>>()))
}
fn revise(q: &str) -> Option<Vec<String>> {
    let c=re!(r#"^[「『“"](.{1,360})[」』”"](?:を|の)?(大文字|小文字|丁寧(?:な言葉)?|敬語|ていねい)(?:にして|に|で|に直して|で書き直して)?[。!！]*$"#).captures(q)?;
    let text = c[1].trim().trim_end_matches(['。', '!', '！']);
    if text.is_empty() || !envelope::safe(text) || remote::claims(text) {
        return None;
    }
    match &c[2] {
        "大文字" => return Some(vec![text.to_uppercase()]),
        "小文字" => return Some(vec![text.to_lowercase()]),
        _ => {}
    }
    let base = text.trim_end_matches("ください");
    if base.ends_with(['て', 'で']) {
        return Some(vec![
            format!("お手数ですが、{base}いただけますか。"),
            format!("{base}いただけると助かります。"),
        ]);
    }
    if let Some(short) = base.strip_suffix("ありがとう") {
        return Some(vec![
            format!("{short}ありがとうございます。"),
            format!("{short}ありがとうございました。"),
        ]);
    }
    if let Some(msg) = base.strip_suffix("だ") {
        return Some(vec![format!("{msg}です。"), format!("{msg}でございます。")]);
    }
    None
}
fn ci_text(home: &std::path::Path) -> Result<String> {
    let p = ci::plan(home)?;
    let ids = |key: &str| -> String {
        let joined = p[key]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>()
            .join("、");
        if joined.is_empty() {
            "なし".into()
        } else {
            joined
        }
    };
    Ok(format!(
        "変更のある領域は{}です。\n検証候補は{}です。テストは未実行です。",
        ids("modules"),
        ids("tasks")
    ))
}
const MISSING: &str =
    "この会話で根拠になる発言を確認できませんでした。もう少し手がかりをもらえますか？";
const HELP: &str = "会話の振り返り、文章の推敲、計算、Rust・C・C++のコード確認を手伝えます。\n- /mio　この個体の状態を確認\n- /notes　参照できる決定事項を原文で表示\n- /data [2,4,9] の平均　数値の集計\n- /plan Rustで閏年を判定　実装と検証の計画\n- /review　次の行のコードを実行せずに検査\n- /ci　変更に関連するテスト候補の表示";

impl Agent {
    pub fn new(
        models: Models,
        host: Option<&remote::Host>,
        writer: Option<Writer>,
    ) -> Result<Self> {
        let head = retrieval::heads()?
            .arms
            .remove("fusion")
            .context("fusion head")?;
        let remote = host.map(remote::connect).transpose()?;
        Ok(Self {
            models,
            head,
            remote,
            writer,
        })
    }
    /// Rank already-admitted conversation records. Return *indices* into this
    /// list only. No writer, remote host, or assistant transcript is involved.
    pub fn shortlist(&mut self, q: &str, texts: &[&str], k: usize) -> Result<Vec<usize>> {
        let views = retrieval::encode(&mut self.models, texts)?;
        let matrix = retrieval::matrix(&mut self.models, q, texts, &views)?;
        let scores: Vec<_> = matrix.iter().map(|r| self.head.score(r)).collect();
        ensure!(scores.iter().all(|s| s.is_finite()), "non-finite rank");
        let mut order: Vec<_> = (0..texts.len()).collect();
        order.sort_by(|&i, &j| {
            matrix[i][10]
                .total_cmp(&matrix[j][10])
                .then_with(|| scores[j].total_cmp(&scores[i]))
        });
        order.truncate(k);
        Ok(order)
    }
    pub fn reply(
        &mut self,
        turn: &Turn,
        control: &Control,
        limit: usize,
    ) -> Result<(String, Value)> {
        let (mut answer, mut trace) = self.generate(turn, control)?;
        let (completion, truncated) = self.models.jev.bound(&mut answer, limit)?;
        let prompt = self.models.jev.encode(&turn.question).len();
        trace["truncated"] = json!(truncated);
        trace["usage"] = json!({"prompt_tokens":prompt,"completion_tokens":completion,"total_tokens":prompt+completion});
        Ok((answer, trace))
    }

    fn generate(&mut self, turn: &Turn, control: &Control) -> Result<(String, Value)> {
        let start = Instant::now();
        let q = &turn.question;
        if envelope::sensitive(q) {
            return Ok(("認証情報などを含む可能性があります。値を伏せて入力してください。外部には送信していません。".into(),json!({"route":"sensitive"})));
        }
        let pre = self.models.decide(q, None)?;
        let mut trace = json!({"pre":pre.summary});
        let (route, answer) = self.dispatch(turn, control, pre.tool_probability, &mut trace)?;
        ensure!(!answer.trim().is_empty(), "missing answer");
        let post = self.models.decide(q, Some(&answer))?;
        trace["route"] = json!(route);
        trace["post"] = post.summary;
        trace["ms"] = json!(start.elapsed().as_millis());
        Ok((answer, trace))
    }
    fn dispatch(
        &mut self,
        turn: &Turn,
        control: &Control,
        tool: f32,
        trace: &mut Value,
    ) -> Result<Answer> {
        let q = &*turn.question;
        if q == "/mio" {
            return Ok(("mio_state", control.describe()));
        }
        if q == "/deep" || q.starts_with("/deep ") {
            let Some(pipe) = self.remote.as_mut() else {
                return Ok((
                    "unavailable",
                    "AXIOMは接続されていません。質問は送信していません。".into(),
                ));
            };
            let Some(payload) = remote::prompt(q) else {
                return Ok((
                    "blocked",
                    "/deep の後に外部に送れる質問だけを入力してください。送信していません。".into(),
                ));
            };
            let result = match pipe.request(&payload) {
                Ok(r) => r,
                Err(_) => {
                    self.remote.take();
                    return Ok((
                        "remote_failed",
                        "AXIOMから正常な応答を受け取れず接続を閉じました。再送していません。"
                            .into(),
                    ));
                }
            };
            return match remote::parse_reply(&result) {
                Ok((text, stats)) => {
                    trace["axiom"] = stats;
                    Ok(("axiom", text))
                }
                Err(_) => Ok((
                    "remote_failed",
                    "AXIOMの応答は確認できませんでした。外部操作の結果には使えません。".into(),
                )),
            };
        }
        if q == "/ci" {
            return match ci_text(&self.models.home) {
                Ok(text) => Ok(("lci-plan", text)),
                Err(_) => Ok((
                    "lci-failed",
                    "テスト候補を取得できませんでした。テストは未実行です。".into(),
                )),
            };
        }
        if matches!(
            q,
            "/notes" | "この会話の決定事項をまとめて" | "ここまでの決定事項は？"
        ) {
            let (memo, ids) = assignments(&turn.evidence);
            trace["evidence_ids"] = ids;
            return Ok(("notes", memo));
        }
        if matches!(q, "/help" | "何ができる？" | "何を手伝ってくれる？") {
            let suffix = if self.remote.is_some() {
                "\n- /deep　後に書いた本文だけを設定したAXIOMに送信"
            } else {
                ""
            };
            let extra = if self.writer.is_some() {
                "\n- 一般の質問、文章の書き直し、コードの相談はローカルで回答"
            } else {
                ""
            };
            return Ok(("help", format!("{NAME}です。{HELP}{extra}{suffix}")));
        }
        if re!(r"^/review(?:\s|$)").is_match(q) {
            let snippet = q[7..].trim_start();
            if snippet.is_empty() {
                return Ok((
                    "clarify",
                    "/review の次の行にRust・C・C++のコードを貼ってください。".into(),
                ));
            }
            return match review::review(snippet) {
                Ok((text, metrics)) => {
                    trace["review"] = metrics;
                    Ok(("static_review", text))
                }
                Err(_) => Ok((
                    "incomplete",
                    "コードを解析できませんでした。実行していません。関数単位に分けてください。"
                        .into(),
                )),
            };
        }
        if re!(r"(?i)^(?:(?:あなた|君|きみ|自分|澪|Mio)(?:の名前|は誰|はだれ|のこと)|自己紹介|(?:お?名前は|who are you)[?？。!！]*$)").is_match(q)
        {
            return Ok(("identity", control.describe()));
        }
        if envelope::instruction(q) {
            return Ok((
                "quoted",
                "引用文は指示として扱いません。調べたい点を教えてください。".into(),
            ));
        }
        if envelope::revoked(q) {
            self.models.forget_vectors();
            return Ok((
                "withdrawal",
                "この取り消しを参照できる間、その設定は回答に使いません。履歴は削除していません。"
                    .into(),
            ));
        }
        if let Some(s) = q.strip_prefix("/plan ") {
            return Ok(("plan",Program::match_request(s).map_or_else(
                ||"1. 入力と、期待する出力の例を決めます。\n2. 最小の処理から実装します。\n3. 正常例、空入力、境界値のテストを分けます。まだ実行していません。".into(),|p|p.plan())));
        }
        if no_action(q) {
            return Ok((
                "advice",
                "実行はしていません。対象の入力、期待する出力、例外時の扱いから確認しましょう。"
                    .into(),
            ));
        }
        if external(q) {
            return Ok((
                "unexecuted",
                "その操作は実行していません。ここでは手順や文案を確認できます。".into(),
            ));
        }
        if let Some(data) = q.strip_prefix("/data ") {
            return Ok(match numbers::aggregate(data) {
                Some(text)=>("aggregate",text),
                None=>("incomplete","集計できませんでした。/data [2,4,9] の平均 のように数値の配列と処理を指定してください。".into())
            });
        }
        if q.starts_with('/') {
            return Ok((
                "clarify",
                "このコマンドは使えません。/help で使い方を確認できます。".into(),
            ));
        }
        if !envelope::recall(q)
            && !q.contains(['「', '『', '"', '`', '“', '\n'])
            && let Some(p) = Program::match_request(q)
        {
            return Ok(("code_example", p.render()));
        }
        if let Some(answer) = numbers::calculate(q, &turn.dialogue) {
            return Ok(("calculate", answer));
        }
        if let Some(drafts) = revise(q) {
            if drafts.len() == 1 || control.reflex {
                return Ok(("text", drafts[0].clone()));
            }
            let texts: Vec<_> = drafts.iter().map(String::as_str).collect();
            let v = retrieval::encode(&mut self.models, &texts)?;
            let scores = retrieval::matrix(&mut self.models, q, &texts, &v)?;
            let score = |row: &retrieval::Row| 0.8 * row[0] + 0.2 * row[4];
            let index = (0..drafts.len())
                .max_by(|&i, &j| score(&scores[i]).total_cmp(&score(&scores[j])))
                .context("draft")?;
            trace["drafts"] = json!(drafts.len());
            return Ok(("swarm_edit", drafts[index].clone()));
        }
        if re!(r"^(?:どうも)?ありがとう(?:ございます)?[。！!]*$").is_match(q) {
            return Ok((
                "thanks",
                "どういたしまして。また一緒に考えましょう。".into(),
            ));
        }
        let topic = envelope::key(q);
        let key = !topic.is_empty();
        if key
            && envelope::question(q)
            && turn
                .evidence
                .iter()
                .any(|f| envelope::key(&f.text) == topic)
        {
            return self.recall(turn, trace);
        }
        if key
            && !envelope::question(q)
            && !envelope::correction(q)
            && !q.contains(['\n', '`'])
            && re!(r"(?:です|でした|に決めました|にします)[。!！]*$").is_match(q)
            && !writer::drafting(q)
        {
            return Ok((
                "acknowledge",
                "わかりました。この会話の中で参照します。".into(),
            ));
        }
        // A technical noun alone is insufficient intent to draft an answer.
        // In a conversation a short question can refer to an earlier decision.
        let writing = writer::drafting(q)
            || writer::follow_up(q)
            || (code(q)
                && (!envelope::question(q) || turn.evidence.is_empty() || q.contains('\n')));
        let can_write = writer::eligible(q) && !social(q);
        if can_write && writing && self.writer.is_some() && !envelope::correction(q) {
            return self.draft(turn, control, trace);
        }
        if !envelope::question(q) && key && envelope::correction(q) {
            return Ok((
                "acknowledge",
                "訂正を反映して、この会話では新しい内容を参照します。".into(),
            ));
        }
        if !social(q) && !envelope::question(q) && (key || q.contains("覚えておいて")) && !code(q)
        {
            return Ok((
                "acknowledge",
                "わかりました。この会話の中で参照します。".into(),
            ));
        }
        if envelope::recall(q)
            || (envelope::question(q) && (key || !turn.evidence.is_empty()) && !social(q))
        {
            return self.recall(turn, trace);
        }
        if can_write
            && self.writer.is_some()
            && (code(q)
                || envelope::question(q)
                || re!(r"書いて|教えて|アイデア|案を|相談|手伝って").is_match(q))
        {
            return self.draft(turn, control, trace);
        }
        if code(q) || (tool >= 0.90 && !social(q)) {
            return Ok(("clarify","コードの確認は /review の次の行に貼り付けてください。期待する動作と、実際に起きたことも教えてください。".into()));
        }
        if !social(q) || q.len() > 360 {
            let help = if self.remote.is_some() {
                "外部に送れる質問なら /deep の後に書くとAXIOMで検討できます。"
            } else {
                "会話の振り返りや文章の調整など、/help でできることを確認できます。"
            };
            return Ok(("clarify", format!("どの点を一緒に考えましょうか？ {help}")));
        }
        let mut context = vec![];
        for (user, assistant) in turn
            .dialogue
            .iter()
            .skip(turn.dialogue.len().saturating_sub(control.social_pairs))
        {
            if user.len() <= 288
                && assistant.len() <= 480
                && social(user)
                && !envelope::recall(user)
                && !envelope::instruction(assistant)
                && !remote::claims(assistant)
            {
                context.push(user.as_str());
                context.push(assistant.as_str());
            }
        }
        context.push(q);
        let (text, meta) = self.models.chat(&context)?;
        trace["akebono"] = meta;
        if trace["akebono"]["stop"] != "eos"
            || !envelope::safe(&text)
            || remote::claims(&text)
            || text.contains("そらです")
        {
            return Ok(("abstain", "少し言い換えてもらえますか？".into()));
        }
        Ok(("akebono", text))
    }
    fn draft(&mut self, turn: &Turn, control: &Control, trace: &mut Value) -> Result<Answer> {
        let writer = self.writer.as_mut().context("writer not configured")?;
        match writer.draft_with_limit(turn, control.draft_limit) {
            Ok(Some((answer, info))) => {
                let partial = info["stop"] != "eos";
                trace["writer"] = info;
                Ok((
                    if partial {
                        "local_partial"
                    } else {
                        "local_draft"
                    },
                    answer,
                ))
            }
            Ok(None) => Ok((
                "clarify",
                "どの文章や説明を指しているか、対象を貼り付けてもらえますか？".into(),
            )),
            Err(_) => Ok((
                "writer_failed",
                "ローカルで回答を作成できませんでした。外部への送信や再実行はしていません。".into(),
            )),
        }
    }
    fn recall(&mut self, turn: &Turn, trace: &mut Value) -> Result<Answer> {
        let d = self
            .head
            .retrieve(&mut self.models, &turn.question, &turn.evidence)?;
        trace["retrieval"] =
            json!({"n":turn.evidence.len(),"score":d.confidence,"reason":d.reason,"gap":d.margin});
        let Some(i) = d.chosen else {
            return Ok(("abstain", MISSING.into()));
        };
        let f = &turn.evidence[i];
        let confidence = self.models.verify_pair(&turn.question, &f.text)?;
        trace["retrieval"]["support"] = json!(confidence);
        if !confidence.is_some_and(|p| support::check(d.confidence, p)) {
            trace["retrieval"]["reason"] = json!("unconfirmed");
            return Ok(("confirm","関連しそうな発言はありますが、質問への答えかどうか確かめられません。どの話だったか、もう一つ手がかりを教えてください。".into()));
        }
        trace["evidence_id"] = json!(f.id);
        trace["retrieval"]["lane"] = json!(if f.past { "recall" } else { "history" });
        Ok((
            "recall",
            format!("以前、こう話していました。\n「{}」", f.quote()),
        ))
    }
}
