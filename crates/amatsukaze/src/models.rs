use crate::{
    rpc::Pipe,
    tokens::{Akebono, Jev},
};
use anyhow::{Context, Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    process::Command,
    sync::Arc,
    time::Instant,
};

pub struct Models {
    worker: Pipe,
    akebono: Akebono,
    pub(crate) jev: Arc<Jev>,
    pub home: PathBuf,
    pub sakiyomi: Option<crate::sakiyomi::Engine>,
    pub coreml: bool,
    pub portable: bool,
    // Dedicated CUDA worker uses a different wire protocol from the portable backend.
    dedicated_cuda: bool,
    startup: Value,
    vectors: BTreeMap<String, Value>,
    pub reranker: bool,
}

pub fn floats(row: &Value, name: &str, n: usize) -> Result<Vec<f32>> {
    let bytes = STANDARD.decode(row[name].as_str().context("missing tensor")?)?;
    ensure!(bytes.len() == 4 * n, "invalid tensor length");
    let values: Vec<_> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    ensure!(values.iter().all(|x| x.is_finite()), "non-finite tensor");
    Ok(values)
}
fn best(values: &[f32]) -> usize {
    let mut winner = 0;
    for (i, &x) in values.iter().enumerate().skip(1) {
        if x > values[winner] {
            winner = i;
        }
    }
    winner
}

struct LabelGroup {
    name: &'static str,
    temperature: f32,
    task: &'static str,
    choices: &'static [(&'static str, &'static str)],
}
const PRE: [LabelGroup; 2] = [
    LabelGroup {
        name: "complexity",
        temperature: 1.4,
        task: "作業規模をツールの実行回数で見積もってください。",
        choices: &[
            ("0", "0回"),
            ("1", "1〜3回の軽い作業"),
            ("2", "4〜12回の調査や実装"),
            ("3", "13回以上の複数工程"),
        ],
    },
    LabelGroup {
        name: "tool_needed",
        temperature: 1.4,
        task: "ユーザーの今回の依頼にツールの実行が必要か？",
        choices: &[
            ("false", "文章だけで完結する"),
            ("true", "確認、実行、編集等の操作が必要"),
        ],
    },
];
const POST: [LabelGroup; 2] = [
    LabelGroup {
        name: "needs_correction",
        temperature: 1.4,
        task: "この返答にユーザーから訂正ややり直しの指示が来るか？",
        choices: &[
            ("false", "了承、続行または完了"),
            ("true", "訂正ややり直しを求める"),
        ],
    },
    LabelGroup {
        name: "next_action",
        temperature: 1.3,
        task: "応答直後にユーザーがとる行動は？",
        choices: &[
            ("continue", "次の工程を依頼"),
            ("correction", "修正を依頼"),
            ("done", "依頼を終了"),
        ],
    },
];
pub struct Decisions {
    pub summary: Value,
    pub tool_probability: f32,
}
fn short(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

impl Models {
    #[cfg(feature = "terminal")]
    #[allow(dead_code)]
    pub fn portable(home: &Path, command: &mut Command, requested: &str) -> Result<Self> {
        let akebono = Akebono::load(&home.join("models/akebono/tokenizer.model"))?;
        let jev = Jev::load(&home.join("models/tokenizer/tokenizer.json"))?;
        let started = Instant::now();
        let (worker, ready) = Pipe::start(command, 180, 90)?;
        let backend = ready["backend"].as_str().context("missing backend")?;
        ensure!(
            ready["reranker"] == true
                && matches!(backend, "cpu" | "cuda")
                && (requested == "auto" || requested == backend),
            "requested inference backend unavailable"
        );
        eprintln!("推論先 {backend} / 検索 without_babelea");
        Ok(Self {
            worker,
            akebono,
            jev: Arc::new(jev),
            startup: json!({"models_ms":started.elapsed().as_millis(),"backend":backend,"device":ready["device"]}),
            vectors: BTreeMap::new(),
            coreml: false,
            portable: true,
            home: home.into(),
            sakiyomi: None,
            dedicated_cuda: false,
            reranker: true,
        })
    }
    #[cfg(feature = "resident-api")]
    #[allow(dead_code)]
    pub fn cuda(home: &Path) -> Result<Self> {
        let start = Instant::now();
        let (worker, ready) = Pipe::start(
            Command::new(home.join("bin/python"))
                .args(["-I", "-B"])
                .arg(home.join("gpu/worker.py"))
                .arg(home)
                .env_clear()
                .env("PATH", "/usr/bin:/bin")
                .env("HOME", home),
            150,
            90,
        )?;
        ensure!(
            ready["cuda"] == true && ready["reranker"] == true,
            "GPU worker unavailable"
        );
        let startup = json!({"models_ms":start.elapsed().as_millis(),"device":ready["device"],"allocated":ready["allocated"]});
        eprintln!("CUDA {startup}");
        Ok(Self {
            worker,
            akebono: Akebono::load(&home.join("models/akebono/tokenizer.model"))?,
            jev: Arc::new(Jev::load(&home.join("models/tokenizer/tokenizer.json"))?),
            home: home.into(),
            sakiyomi: None,
            coreml: false,
            dedicated_cuda: true,
            portable: false,
            startup,
            vectors: BTreeMap::new(),
            reranker: true,
        })
    }
    pub fn start(home: &Path, checkpoint: &Path, cpu: bool) -> Result<Self> {
        let start = Instant::now();
        let binary = Path::new(env!("OUT_DIR")).join("mio-models");
        ensure!(
            binary.is_file(),
            "macOS でビルドしたモデル実行ファイルが必要です"
        );
        let akebono = Akebono::load(&home.join("models/akebono/tokenizer.model"))?;
        let jev = Jev::load(&home.join("models/tokenizer/tokenizer.json"))?;
        let (dir, cache) = crate::coreml::compiled(home, &binary).unwrap_or_else(|_| {
            eprintln!("検証済みのCore MLキャッシュがないため一時的にコンパイルします。");
            (std::path::PathBuf::new(), "temporary")
        });
        let open = |path: &Path| {
            Pipe::start(
                Command::new(&binary)
                    .arg(home)
                    .arg(checkpoint)
                    .arg(if cpu { "cpu" } else { "ml" })
                    .arg(path)
                    .env_clear()
                    .env("PATH", "/usr/bin:/bin"),
                150,
                60,
            )
        };
        let ((worker, ready), cache) = match open(&dir) {
            Ok(pair) => (pair, cache),
            Err(_) if !dir.as_os_str().is_empty() => {
                eprintln!("保存済みのモデルを読めないため一時的に再コンパイルします。");
                (open(Path::new(""))?, "temporary")
            }
            Err(e) => return Err(e),
        };
        let ms = start.elapsed().as_millis();
        eprintln!("Core ML {cache} / モデル読込 {ms} ms");
        let startup = json!({"models_ms":ms,"coreml_cache":cache});
        Ok(Self {
            worker,
            akebono,
            jev: Arc::new(jev),
            startup,
            vectors: BTreeMap::new(),
            portable: false,
            coreml: ready["coreml"] == true,
            dedicated_cuda: false,
            home: home.into(),
            sakiyomi: None,
            reranker: ready["reranker"] == true,
        })
    }
    pub fn embed(&mut self, text: &str, role: &str, focus: &str, sym: &str) -> Result<Value> {
        // Derived tensor bytes only. The caller must still present the exact
        // scoped document on each request. No conversation text or IDs here.
        let request = json!({"op":"embed","role":role,"text":text,"focus":focus,"sym":sym});
        let hash = crate::digest(&serde_json::to_vec(&request)?);
        if let Some(vec) = self.vectors.get(&hash) {
            return Ok(vec.clone());
        }
        let answer = self.worker.request(&request)?;
        if self.vectors.len() >= 64 {
            self.vectors.clear();
        }
        self.vectors.insert(hash, answer.clone());
        Ok(answer)
    }
    #[cfg(feature = "terminal")]
    #[allow(dead_code)]
    pub fn usage(&self, q: &str, answer: &mut String, limit: usize) -> Result<(Value, bool)> {
        let prompt = self.jev.encode(q).len();
        let (completion, truncated) = self.jev.bound(answer, limit)?;
        Ok((
            json!({"prompt_tokens":prompt, "completion_tokens":completion,
            "total_tokens":prompt + completion}),
            truncated,
        ))
    }
    pub fn forget_vectors(&mut self) {
        self.vectors.clear();
    }
    pub fn verify_pair(&mut self, q: &str, doc: &str) -> Result<Option<f64>> {
        if !self.reranker {
            return Ok(None);
        }
        let mut ids = vec![1];
        ids.extend(self.jev.encode(q));
        ids.extend([2, 1]);
        ids.extend(self.jev.encode(doc));
        ids.push(2);
        if ids.len() > 512 {
            return Ok(None);
        }
        let r = self.worker.request(&json!({"op":"verify","ids":ids}))?;
        let logit = r["logit"].as_f64().context("invalid logit")?;
        ensure!(logit.is_finite(), "invalid logit");
        Ok(Some(1. / (1. + (-logit).exp())))
    }
    pub fn pointer(&mut self, order: &[usize], erase: bool) -> Result<Option<usize>> {
        let window = &order[..8.min(order.len())];
        if window.is_empty() {
            return Ok(None);
        }
        let mut table = window.to_vec();
        table.sort_unstable();
        table.dedup();
        ensure!(table.len() == window.len(), "duplicate pointer");
        let rank: Vec<_> = window
            .iter()
            .map(|v| table.binary_search(v).expect("table member"))
            .collect();
        let r = self
            .worker
            .request(&json!({"op":"gate","rank":rank,"erase":erase}))?;
        let slot = r["slot"].as_i64().context("invalid slot")?;
        if slot < 0 {
            return Ok(None);
        }
        Ok(table.get(slot as usize).copied().filter(|v| *v == order[0]))
    }
    pub fn decide(&mut self, question: &str, answer: Option<&str>) -> Result<Decisions> {
        let mut state = format!("ユーザーの依頼\n{}", short(question, 1600));
        let groups = if let Some(reply) = answer {
            state.push_str(&format!("\nアシスタントの返答\n{}", short(reply, 1200)));
            &POST
        } else {
            &PRE
        };
        let mut tail = vec![];
        let mut positions = vec![];
        for group in groups {
            tail.push(102400);
            tail.extend(self.jev.encode(group.task));
            tail.push(102401);
            tail.extend(self.jev.encode("-: options"));
            for (label, desc) in group.choices {
                positions.push(tail.len());
                tail.push(102401);
                tail.extend(self.jev.encode(&format!("{label}: {desc}")));
            }
        }
        ensure!(tail.len() <= 478, "JevLite prompt");
        let mut ids = vec![6];
        ids.extend(self.jev.encode(&state).into_iter().take(510 - tail.len()));
        for pos in &mut positions {
            *pos += ids.len();
        }
        ids.extend(tail);
        ids.push(4);
        let output = self
            .worker
            .request(&json!({"op":"decide","ids":ids,"positions":positions}))?;
        let scores: Vec<f32> = serde_json::from_value(output["logits"].clone())?;
        ensure!(
            scores.len() == positions.len() && scores.iter().all(|v| v.is_finite()),
            "label logits"
        );
        let mut summary = BTreeMap::new();
        let mut start = 0;
        let mut tool_probability = 0.;
        for group in groups {
            let logits = &scores[start..start + group.choices.len()];
            let winner = best(logits);
            let p: Vec<_> = logits
                .iter()
                .map(|v| ((v - logits[winner]) / group.temperature).exp())
                .collect();
            let denom = p.iter().sum::<f32>();
            let confidence = (p[winner] / denom * 1000.).round() as f64 / 1000.;
            if group.name == "tool_needed" {
                tool_probability = p[1] / denom;
            }
            summary.insert(group.name, json!([group.choices[winner].0, confidence]));
            start += logits.len();
        }
        Ok(Decisions {
            summary: json!(summary),
            tool_probability,
        })
    }
    fn prompt(&mut self, turns: &[&str]) -> Result<Vec<u32>> {
        let mut inputs = vec![];
        for t in turns {
            let r = self.worker.request(&json!({"op":"clean","text":t}))?;
            inputs.push(
                r["text"]
                    .as_str()
                    .context("invalid normalization")?
                    .to_string(),
            );
        }
        self.akebono.prompt(&inputs)
    }
    fn next(&mut self, ids: &[u32], cpu: bool) -> Result<(Vec<f32>, bool)> {
        let r = self
            .worker
            .request(&json!({"op":"chat","ids":ids,"cpu":cpu}))?;
        Ok((
            floats(&r, "scores", 8192)?,
            r[if self.portable || self.dedicated_cuda {
                "converted"
            } else {
                "coreml"
            }] == true,
        ))
    }
    pub fn chat(&mut self, turns: &[&str]) -> Result<(String, Value)> {
        let mut ids = self.prompt(turns)?;
        let mut generated = Vec::<u32>::new();
        let mut steps = 0;
        let mut stop = "length";
        for _ in 0..72 {
            let (mut scores, coreml) = self.next(&ids, false)?;
            steps += i32::from(coreml);
            scores[..2].fill(f32::NEG_INFINITY);
            for tri in generated.windows(3) {
                if generated.ends_with(&tri[..2]) {
                    scores[tri[2] as usize] -= 2.;
                }
            }
            let chosen = best(&scores) as u32;
            if chosen == 2 {
                stop = "eos";
                break;
            }
            generated.push(chosen);
            ids.push(chosen);
        }
        Ok((
            self.akebono.decode(&generated)?,
            json!({"tokens":generated.len(),(if self.dedicated_cuda { "cuda_converted_steps" } else if self.portable { "converted_steps" } else { "coreml_steps" }):steps,"stop":stop}),
        ))
    }
    pub fn verify(&mut self) -> Result<Value> {
        ensure!(
            self.coreml || self.portable || self.dedicated_cuda,
            "converted model not loaded"
        );
        let (mut count, mut matches, mut max_delta) = (0, 0, 0f32);
        let mut times = vec![];
        for text in [
            "こんにちは",
            "おはようございます。",
            "犬と猫、どっちが好き？",
            "お疲れさま",
            "好きな季節は？",
            "明日は何をしよう",
            "コーヒーは好き？",
            "元気？",
        ] {
            let mut ids = self.prompt(&[text])?;
            for _ in 0..4 {
                let (cpu, flag) = self.next(&ids, true)?;
                let start = Instant::now();
                let (core, ml) = self.next(&ids, false)?;
                times.push(start.elapsed().as_micros());
                ensure!(ml && !flag, "wrong backend");
                let token = best(&cpu);
                matches += usize::from(token == best(&core));
                count += 1;
                for (a, b) in cpu.iter().zip(&core) {
                    max_delta = max_delta.max((a - b).abs());
                }
                if token == 2 {
                    break;
                }
                ids.push(token as u32);
            }
        }
        times.sort();
        let mut pointers = 0;
        for n in (1..=8).chain([12, 24, 32]) {
            for position in 0..n.min(8) {
                let mut order: Vec<usize> = (0..n).rev().collect();
                order[..n.min(8)].rotate_left(position);
                ensure!(
                    self.pointer(&order, false)? == Some(order[0])
                        && self.pointer(&order, true)?.is_none(),
                    "R0 controls"
                );
                pointers += 1;
            }
        }
        let prompt = "本棚のラベルは薄明色です。";
        let pre = self.decide(prompt, None)?;
        let post = self.decide(prompt, Some("わかりました。この会話の中で参照します。"))?;
        let (response, chat) = self.chat(&["おはよう"])?;
        let long = "言葉を集める。".repeat(68);
        let r = self.embed(&long, "doc", "言葉", "言葉")?;
        let embedding = floats(&r, "miidu", 768)?;
        let length = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        ensure!(
            (length - 1.).abs() < 1e-4
                && matches * 100 >= count * 95
                && count >= 24
                && chat["stop"] == "eos"
                && response.contains("おはよう"),
            "model parity or generation"
        );
        Ok(
            json!({"startup":self.startup,"akebono":{"n":count,"top1":matches,"max_abs_logit_difference":max_delta,
            "median_rpc_us":times[times.len()/2],"chat":chat,"reply":response},
            "r0":{"trials":pointers,"correct":pointers,"accepted_after_erasure":0},
            "jev":{"pre":pre.summary,"post":post.summary},"long_miidu":{"bytes":long.len(),"norm":length}}),
        )
    }
}
