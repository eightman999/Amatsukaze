//! Text habitat for one Machine Information Organism. Reconstruct operational
//! state from its own bounded, source-scoped experience. Neither sensors nor
//! language organs can author evidence, change the genome or activate beliefs.
use anyhow::{Context, Result};
use kamimusuhi_core::{
    evidence::EvidenceKind,
    genome::Phenotype,
    ids::IndividualId,
    interoception::{InteroceptionSnapshot, ViabilityRegulator},
};
use kamimusuhi_runtime::Runtime;
use serde::Serialize;
use std::collections::VecDeque;

pub const MODEL: &str = "mio";
pub const NAME: &str = "澪";

// Bounded replay, keyed by subject, independent of the language context
// window. A diagnostic call or an unverified response cannot advance it.
#[derive(Default)]
pub struct Body {
    traffic: VecDeque<(usize, usize)>,
}
impl Body {
    const WINDOW: usize = 16;
    pub fn restore(runtime: &Runtime, subject: &str) -> Result<Self> {
        let mut body = Self::default();
        let id = runtime.individual_id();
        let rows = runtime.store().recent_conversation(
            id,
            &format!("text-chat:{subject}"),
            2 * Self::WINDOW,
        )?;
        for pair in rows.windows(2) {
            let (input, output) = (&pair[0], &pair[1]);
            if input.kind != EvidenceKind::UserUtterance
                || output.kind != EvidenceKind::AgentUtterance
                || input.turn_id != output.turn_id
            {
                continue;
            }
            let Some(turn_id) = input.turn_id else {
                continue;
            };
            let records = runtime.store().evidence_for_turn(id, turn_id)?;
            if records.iter().any(|r| {
                r.kind == EvidenceKind::SystemEvent
                    && r.payload["event"] == "memory_writeback_verified"
                    && r.payload["input_evidence_id"] == input.evidence_id.to_string()
                    && r.payload["emitted_evidence_id"] == output.evidence_id.to_string()
            }) {
                body.record(
                    input.payload["text"]
                        .as_str()
                        .context("missing input")?
                        .len(),
                    output.payload["text"]
                        .as_str()
                        .context("missing output")?
                        .len(),
                );
            }
        }
        Ok(body)
    }
    pub fn record(&mut self, input: usize, output: usize) {
        if self.traffic.len() == Self::WINDOW {
            self.traffic.pop_front();
        }
        self.traffic.push_back((input, output));
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Control {
    pub individual_id: IndividualId,
    pub history_pairs: usize,
    pub input_bytes: usize,
    pub debt: f64,
    pub compute_pressure: f64,
    pub reflex: bool,
    pub draft_limit: usize,
    pub social_pairs: usize,
}

// M1 virtual_env's nominal 0.5, safe band 0.25, gain 1 and decay 0.9.
// The two channels here measure text traffic, not host utilization. No
// linguistic labels, wall clock, client transcript or model telemetry.
fn load(bytes: usize, capacity: usize) -> f64 {
    (bytes as f64 / capacity as f64).min(1.0)
}

impl Body {
    pub fn sense(&self, id: IndividualId, phenotype: &Phenotype, input_bytes: usize) -> Control {
        let mut debt = 0.0;
        for &(read, written) in &self.traffic {
            let input = load(read, 4096);
            let output = load(written, 2048);
            let violation = (0.5 * input - 0.25).max(0.0) + (0.5 * output - 0.25).max(0.0);
            debt = (0.9 * debt + violation).min(1.0);
        }
        // One virtual budget per turn. Long turns borrow from the next
        // turn; short turns allow recovery. Recall/admission rules stay fixed.
        let pressure = (0.6 * load(input_bytes, 8192) + 0.6 * debt).min(1.0);
        let sensors =
            InteroceptionSnapshot::sanitized(pressure, 1., 0., 0., 0., 0., 1. - pressure, 1., 0.);
        let regulation = ViabilityRegulator::evaluate(&sensors);
        let (draft_limit, social_pairs) = if regulation.degrade_to_reflex {
            (96, 0)
        } else {
            let span = phenotype.history_messages(2).min(4);
            (((480.0 * (1.0 - pressure)).round() as usize).max(96), span)
        };
        Control {
            individual_id: id,
            history_pairs: self.traffic.len(),
            input_bytes,
            debt,
            compute_pressure: pressure,
            reflex: regulation.degrade_to_reflex,
            draft_limit,
            social_pairs,
        }
    }
}
impl Control {
    pub fn describe(&self) -> String {
        format!(
            "{NAME}（みお）です。個体 ID の先頭は {} です。今回の入力と直近 {} 往復から計算した仮想負荷は {:.0}%、作文の上限は {} トークンです。",
            &self.individual_id.to_string()[..8],
            self.history_pairs,
            self.compute_pressure * 100.,
            self.draft_limit
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kamimusuhi_core::genome::Genome;
    #[test]
    fn closed_loop_and_recovery() {
        let genome = Genome::new_default();
        let sense = |body: &Body| body.sense(IndividualId::from_u128(1), &genome.phenotype(), 8192);
        let mut body = Body::default();
        let baseline = sense(&body);
        body.record(4096, 2048);
        let stressed = sense(&body);
        assert!(stressed.reflex && !baseline.reflex);
        assert!(stressed.draft_limit < baseline.draft_limit && stressed.social_pairs == 0);
        body.record(16, 12);
        assert!(sense(&body).debt < stressed.debt);
        for _ in 0..5 {
            body.record(16, 12);
        }
        assert!(!sense(&body).reflex);
        for _ in 0..Body::WINDOW {
            body.record(16, 12);
        }
        assert_eq!(sense(&body).debt, 0.);
        assert_eq!(sense(&body).history_pairs, Body::WINDOW);
    }
}
