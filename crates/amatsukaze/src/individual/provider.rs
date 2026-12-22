//! The embedded language organ accepts a typed runtime turn. No HTTP persona,
//! prompt reconstruction, writable proposals, tools or store handles.
use crate::{
    agent::Agent,
    envelope::{self, Turn},
    mio::{Control, MODEL},
};
use anyhow::{Result, ensure};
use kamimusuhi_core::{
    ids::{PersonaBackendId, TurnId},
    persona::{PersonaBackendDescriptor, PersonaTurnResult},
};
use kamimusuhi_runtime::{
    dialogue::StatementRanker,
    llm_jev::{ConversationError, LanguageProvider, LanguageRequest, LanguageResult},
};
use serde_json::{Value, json};
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};

pub trait Organ: Send {
    fn express(&mut self, turn: &Turn, control: &Control, limit: usize) -> Result<(String, Value)>;
    fn rank(&mut self, q: &str, rows: &[&str], k: usize) -> Option<Vec<usize>>;
}

impl Organ for Agent {
    fn express(&mut self, turn: &Turn, control: &Control, limit: usize) -> Result<(String, Value)> {
        self.reply(turn, control, limit)
    }
    fn rank(&mut self, q: &str, rows: &[&str], k: usize) -> Option<Vec<usize>> {
        self.shortlist(q, rows, k).ok()
    }
}

#[derive(Clone)]
pub struct Provider {
    organ: Arc<Mutex<dyn Organ>>,
    semantic: bool,
    selections: Arc<AtomicUsize>,
}

impl Provider {
    pub fn new(organ: impl Organ + 'static, semantic: bool) -> Self {
        Self {
            organ: Arc::new(Mutex::new(organ)),
            semantic,
            selections: Arc::default(),
        }
    }
    pub fn selections(&self) -> usize {
        self.selections.load(Ordering::Relaxed)
    }
    pub fn ranker(&self, reflex: bool) -> Arc<StatementRanker> {
        let provider = self.clone();
        Arc::new(move |q, rows, k| {
            if reflex
                || !provider.semantic
                || rows
                    .iter()
                    .any(|row| !kamimusuhi_statements::factual(row) || envelope::revoked(row))
            {
                return None;
            }
            let result = if k == rows.len() {
                (0..k).collect()
            } else {
                provider.organ.lock().ok()?.rank(q, rows, k)?
            };
            provider.selections.fetch_add(1, Ordering::Relaxed);
            Some(result)
        })
    }
    pub fn attach(&self) -> Language {
        Language {
            provider: self.clone(),
            frame: Arc::default(),
            trace: Arc::default(),
        }
    }
}

#[derive(Clone)]
pub struct Language {
    provider: Provider,
    frame: Arc<Mutex<Option<(Control, usize)>>>,
    trace: Arc<Mutex<Option<(TurnId, Value)>>>,
}

impl Language {
    pub fn begin(&self, control: Control, limit: usize) -> Result<()> {
        *self
            .frame
            .lock()
            .map_err(|_| anyhow::anyhow!("control unavailable"))? = Some((control, limit));
        Ok(())
    }
    pub fn take_trace(&self, turn: TurnId) -> Option<Value> {
        let (id, trace) = self.trace.lock().ok()?.take()?;
        (id == turn).then_some(trace)
    }
    fn express(&self, request: &LanguageRequest) -> Result<(String, Value)> {
        let input = &request.persona_input;
        let turn = envelope::from_runtime(input)?;
        let (control, limit) = self
            .frame
            .lock()
            .map_err(|_| anyhow::anyhow!("control unavailable"))?
            .ok_or_else(|| anyhow::anyhow!("missing control"))?;
        ensure!(
            control.individual_id == input.context.individual_id
                && control.input_bytes == input.input.text.len(),
            "wrong control frame"
        );
        let mut organ = self
            .provider
            .organ
            .lock()
            .map_err(|_| anyhow::anyhow!("organ unavailable"))?;
        ensure!(
            !request
                .cancellation
                .as_ref()
                .is_some_and(|t| t.is_cancelled()),
            "cancelled"
        );
        let (answer, mut trace) = organ.express(&turn, &control, limit)?;
        trace["mio"] = json!(control);
        Ok((answer, trace))
    }
}

impl LanguageProvider for Language {
    fn descriptor(&self) -> PersonaBackendDescriptor {
        PersonaBackendDescriptor {
            backend_id: PersonaBackendId::from_u128(0x6d696f),
            kind: "embedded".into(),
            name: MODEL.into(),
            version: "1".into(),
        }
    }
    fn generate(&self, request: &LanguageRequest) -> Result<LanguageResult, ConversationError> {
        let start = Instant::now();
        let (answer, trace) = self
            .express(request)
            .map_err(|_| ConversationError::Transport)?;
        let context = request.persona_input.context;
        *self
            .trace
            .lock()
            .map_err(|_| ConversationError::Transport)? = Some((context.turn_id, trace));
        Ok(LanguageResult {
            persona: PersonaTurnResult {
                context,
                backend: self.descriptor(),
                response_intent: answer,
                proposals: vec![],
                tool_calls: vec![],
            },
            provider: "fusion".into(),
            provider_id: "primary".into(),
            model: MODEL.into(),
            latency_ms: start.elapsed().as_millis() as u64,
        })
    }
}
