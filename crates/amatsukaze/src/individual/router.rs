//! Amatsukaze inference routing. The loopback gateway dispatches a single pinned tier. No DialogueSession, memory handle,
//! local prompt, subject, user-supplied host, tool, or provider credential.
use crate::{envelope, process, tokens::Jev};
use anyhow::{Context, Result, ensure};
use kamimusuhi_core::digest::{content_digest, json_digest};
use serde::Serialize;
use serde_json::{Value, json};
use std::{collections::HashSet, process::Command, sync::Arc};

pub const MODEL: &str = "kamimusuhi";
const RELAY: &str = include_str!("router/relay.py");
type Exchange = dyn Fn(&Value) -> Result<Value> + Send + Sync;

fn local_gateway(query: &Value) -> Result<Value> {
    let seconds = if query["op"] == "snapshot" { 20 } else { 200 };
    let mut cmd = Command::new("/usr/bin/python3");
    cmd.env_clear().args(["-I", "-B", "-c", RELAY]);
    let bytes = process::capture(&mut cmd, &serde_json::to_vec(query)?, seconds, 262144)?;
    envelope::loads(&bytes)
}

#[derive(Serialize)]
struct Tier {
    name: String,
    model: Option<String>,
    healthy: Option<bool>,
    completion: String,
    historical: bool,
    attempts: u64,
    successes: u64,
    median_ms: Option<u64>,
    reference_microusd: Option<u64>,
    capacity_on_dispatch: bool,
    billing: String,
    in_flight: Option<u64>,
    waiting: Option<u64>,
    excluded: Option<&'static str>,
    #[serde(skip)]
    preferred: Vec<String>,
    #[serde(skip)]
    small_only: bool,
}

#[derive(Serialize)]
pub struct Snapshot {
    state: &'static str,
    host: &'static str,
    node: String,
    at: String,
    primary: Option<String>,
    tiers: Vec<Tier>,
    #[serde(skip)]
    pin: String,
    #[serde(skip)]
    fast_chars: usize,
    #[serde(skip)]
    small_chars: usize,
}

// Reference cost in micro-USD for 1,000 input + 500 output tokens, not
// a charge. See deploy/mio/pricing.md for tariffs and the JPY scenario.
fn reference_cost(name: &str, model: &str, billing: &str) -> Option<u64> {
    if matches!(billing, "free_tier" | "local") {
        return Some(0);
    }
    match (name, model) {
        ("opencode_go", "deepseek-v4.1-flash") | ("mistral", "deepseek-v4-1-flash-1017") => {
            Some(900)
        }
        ("hai", "qwen3.8-flash-next-uncensored") => Some(3333),
        ("hai_qwen27b", "qwen3.8-27b-uncensored") => Some(2067),
        ("arch_glm", "glm-5.3-flash") => Some(400),
        ("groq", "openai/gpt-oss-120b") => Some(450),
        ("cerebras", "gpt-oss-120b") => Some(725),
        _ => None,
    }
}

impl Tier {
    fn rank_cost(&self) -> u64 {
        // Failure rate with a Beta(1,1) prior, capped median wait and
        // reference tariff. Unknown prices are not treated as zero.
        let failures = self.attempts - self.successes;
        let risk = 600 * (failures + 1) / (self.attempts + 2);
        let wait = self.median_ms.unwrap_or(10_000).min(20_000) / 100;
        let price = self.reference_microusd.unwrap_or(5000).min(5000) / 25;
        risk + wait + price
    }
}

fn label(value: &Value) -> Result<&str> {
    value
        .as_str()
        .filter(|s| re!(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$").is_match(s))
        .context("invalid tier")
}

fn hash(s: &str) -> String {
    content_digest(s.as_bytes())
}

impl Snapshot {
    fn read(mut view: Value) -> Result<Self> {
        let mut declaration = view["identity"].take();
        let pin = declaration
            .as_object_mut()
            .and_then(|o| o.remove("digest"))
            .context("no pin")?;
        let node = label(&view["node"])?;
        ensure!(
            declaration["version"] == 1
                && pin == json_digest(&declaration)
                && declaration["node_hash"] == hash(node),
            "unverified declaration"
        );
        let components = &declaration["components"];
        let policy = &components["routing"];
        let declared = components["tiers"].as_array().context("tiers")?;
        let models = view["models"].as_array().context("models")?;
        let capacity = view["capacity"].as_object().context("capacity")?;
        let rows = view["tiers"].as_array().context("probes")?;
        ensure!(
            rows.len() == declared.len() && rows.len() <= 128,
            "tier drift"
        );
        let mut seen = HashSet::new();
        let mut tiers = Vec::new();
        let model_label = re!(r"^[a-zA-Z0-9_./:+-]+$");
        for (row, spec) in rows.iter().zip(declared) {
            let name = label(&row["name"])?;
            ensure!(
                seen.insert(name)
                    && spec["id"] == hash(name)
                    && !matches!(name, "auto" | "kamimusuhi" | "k0" | "mio"),
                "unexpected tier"
            );
            let mut listed = models.iter().filter(|v| v["id"] == name);
            let model = listed
                .next()
                .map(|m| -> Result<String> {
                    let id = m["model"].as_str().context("missing backend")?;
                    ensure!(
                        id.len() <= 160 && model_label.is_match(id) && spec["model"] == hash(id),
                        "changed backend"
                    );
                    Ok(id.into())
                })
                .transpose()?;
            ensure!(listed.next().is_none(), "ambiguous model");
            let completion = row["completion"].as_str().context("completion")?;
            ensure!(
                matches!(completion, "answered" | "failed" | "unmeasured"),
                "completion"
            );
            let billing = spec["billing_class"].as_str().unwrap_or("unknown");
            ensure!(
                matches!(
                    billing,
                    "subscription" | "free_tier" | "local" | "metered" | "unknown"
                ),
                "billing"
            );
            let group = capacity
                .iter()
                .find(|(key, _)| spec["capacity_group"] == hash(key));
            // Resident creates a group lazily on its first peek/acquire. A
            // missing group has no observed headroom. Only a declared, bounded
            // group can defer to the pinned dispatcher's atomic capacity gate.
            let max = policy["provider_capacity"]
                [spec["capacity_group"].as_str().context("group")?]["max_concurrent"]
                .as_u64();
            let slot = group.map_or(&Value::Null, |(_, slot)| slot);
            let historical = row["historical"] == true;
            let capacity_on_dispatch = group.is_none() && max.is_some_and(|n| n > 0);
            let in_flight = slot["in_flight"].as_u64();
            let waiting = slot["waiting"].as_u64();
            let healthy = row["healthy"].as_bool();
            let attempts = row["attempts"].as_u64().unwrap_or(0);
            let successes = row["successes"].as_u64().unwrap_or(0);
            ensure!(
                successes <= attempts && attempts <= 32,
                "invalid usage window"
            );
            let excluded = if row["charge_seen"] == true
                || !matches!(billing, "subscription" | "free_tier" | "local")
            {
                Some("billing")
            } else if spec["privacy"] != true || spec["peer_local_only"] != false {
                Some("privacy")
            } else if healthy != Some(true) || model.is_none() {
                Some("unlisted")
            } else if completion == "failed" {
                Some("generation_failed")
            } else if capacity_on_dispatch {
                None
            } else if slot["window_exhausted"] != false
                || slot["cooldown_remaining_ms"].as_u64().unwrap_or(0) > 0
                || waiting != Some(0)
                || in_flight.zip(max).is_none_or(|(n, m)| n >= m)
            {
                Some("capacity")
            } else {
                None
            };
            tiers.push(Tier {
                name: name.into(),
                attempts,
                successes,
                median_ms: row["median_ms"].as_u64(),
                reference_microusd: reference_cost(
                    name,
                    model.as_deref().unwrap_or_default(),
                    billing,
                ),
                model,
                healthy,
                completion: completion.into(),
                historical,
                capacity_on_dispatch,
                billing: billing.into(),
                in_flight,
                waiting,
                excluded,
                preferred: serde_json::from_value(spec["prefer_lanes"].clone())?,
                small_only: spec["condition"] == "small_request",
            });
        }
        let at = view["at"]
            .as_str()
            .filter(|s| re!(r"^[0-9T:Z.+-]{15,36}$").is_match(s))
            .context("timestamp")?;
        Ok(Self {
            host: "gateway",
            state: "connected",
            node: node.into(),
            at: at.into(),
            primary: view["primary"]
                .as_str()
                .filter(|p| seen.contains(p))
                .map(Into::into),
            tiers,
            pin: pin.as_str().context("pin")?.into(),
            fast_chars: policy["fast_chat_max_input_chars"]
                .as_u64()
                .context("lane")? as usize,
            small_chars: policy["small_request_chars"].as_u64().context("size")? as usize,
        })
    }

    // The resident can fall back to metered providers in auto mode. Pin a
    // single eligible tier and still use its capacity, privacy and cost gates.
    fn select(&self, text: &str) -> Result<&Tier> {
        let size = text.chars().count();
        let lane = if size > self.fast_chars {
            "DEEP_REASONING"
        } else {
            "FAST_CHAT"
        };
        self.tiers
            .iter()
            .filter(|t| t.excluded.is_none() && (!t.small_only || size <= self.small_chars))
            .min_by_key(|t| {
                (
                    t.completion != "answered",
                    t.rank_cost(),
                    t.historical,
                    t.capacity_on_dispatch,
                    !t.preferred.iter().any(|l| l == lane),
                    t.in_flight,
                    self.primary.as_ref() != Some(&t.name),
                )
            })
            .context("no eligible route")
    }

    fn summary(&self) -> String {
        let mut out = format!(
            "gateway のルーター（{}）\n短い質問の推奨は {}。生成実績・応答時間・参考単価・空き枠を考慮します。",
            self.at,
            self.select("chat")
                .map(|t| t.name.as_str())
                .unwrap_or("なし")
        );
        for t in &self.tiers {
            let generation = match t.completion.as_str() {
                "answered" => "生成成功",
                "failed" => "生成失敗",
                _ => "生成未確認",
            };
            let state = match t.excluded {
                Some("billing") => "料金区分で対象外",
                Some("privacy") => "公開範囲で対象外",
                Some("unlisted") => "一覧確認失敗",
                Some("capacity") => "空き枠なし",
                Some(_) => "対象外",
                None if t.capacity_on_dispatch => "送信時に空き枠を確認",
                None => "候補",
            };
            out.push_str(&format!(
                "\n・{} ({}) {}{}、{}",
                t.name,
                t.model.as_deref().unwrap_or("一覧外"),
                if t.historical {
                    "前回の記録で"
                } else {
                    ""
                },
                generation,
                state
            ));
            if t.attempts > 0 {
                out.push_str(&format!("（直近 {}/{} 成功）", t.successes, t.attempts));
            }
        }
        out
    }
}

pub fn check() -> Result<Value> {
    Ok(serde_json::to_value(Snapshot::read(local_gateway(
        &json!({"op":"snapshot"}),
    )?)?)?)
}

pub struct Router {
    pub exchange: Box<Exchange>,
    pub tokenizer: Arc<Jev>,
}

impl Router {
    pub fn new(tokenizer: Arc<Jev>) -> Self {
        Self {
            exchange: Box::new(local_gateway),
            tokenizer,
        }
    }

    pub fn inspect(&self) -> Result<Snapshot> {
        Snapshot::read((self.exchange)(&json!({"op":"snapshot"}))?)
    }

    pub fn reply(&self, question: &str, limit: usize, remote: bool) -> Result<(String, Value)> {
        let view = self.inspect()?;
        let (mut answer, mut trace) = if remote {
            let tier = view.select(question)?;
            let mut query = json!({"op":"complete","text":question,"limit":limit.min(2048),
                "tier":tier.name,"pin":view.pin});
            if tier.name == "opencode_go" && tier.model.as_deref() == Some("deepseek-v4.1-flash") {
                query["direct_text"] = json!(true);
            }
            let response = (self.exchange)(&query)?;
            let answer = response["answer"].as_str().context("missing answer")?;
            ensure!(
                response["tier"] == tier.name
                    && response["billing"] == tier.billing
                    && response["model"] == tier.model.as_deref().context("missing model")?
                    && matches!(response["finish"].as_str(), Some("stop" | "length"))
                    && !answer.trim().is_empty()
                    && answer.len() <= 65536
                    && !envelope::instruction(answer)
                    && !envelope::sensitive(answer),
                "unverified response"
            );
            (
                answer.to_owned(),
                json!({"kamimusuhi_route":{"tier":tier.name,"model":tier.model,"billing":tier.billing},
                "truncated":response["finish"]=="length"}),
            )
        } else {
            (view.summary(), json!({}))
        };
        let prompt = self.tokenizer.encode(question).len();
        let (completion, cut) = self.tokenizer.bound(&mut answer, limit)?;
        trace["truncated"] = json!(cut || trace["truncated"] == true);
        trace["usage"] = json!({"prompt_tokens":prompt,"completion_tokens":completion,"total_tokens":prompt+completion});
        Ok((answer, trace))
    }
}

#[cfg(test)]
pub(crate) mod tests;
