//! A single embedded Kamimusuhi runtime owns continuity, retrieval and
//! evidence. The host serializes API turns, including their verified writeback.
use crate::{
    mio::{Body, MODEL, NAME},
    provider::{Language, Provider},
};
use anyhow::{Context, Result, ensure};
use kamimusuhi_core::{digest::content_digest, routing::PrivacyConstraint};
use kamimusuhi_runtime::{
    PersonaBackendKind, PersonaSetting, ResourceImplementation, Runtime, RuntimeConfig,
    RuntimeOptions, RuntimePaths,
    config::{DecisionSetting, PersonaSeedSetting},
    dialogue::{DialogueReply, DialogueSession},
    llm_jev::RuleBasedDecisionProvider,
    memory_writeback,
};
use kamimusuhi_runtime::{c0::chat, social::TurnSocialOptions};
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

pub struct Session {
    root: PathBuf,
    pub provider: Provider,
    diagnostics: bool,
    _temporary: Option<Arc<tempfile::TempDir>>,
}

pub struct Mio {
    runtime: Runtime,
    provider: Provider,
    sessions: VecDeque<(DialogueSession, Language, Body)>,
    diagnostics: bool,
    _lease: fs::File,
    // Keep the directory alive through the last database and lease drop.
    _temporary: Option<Arc<tempfile::TempDir>>,
}

fn embedded() -> PersonaSetting {
    PersonaSetting {
        backend: PersonaBackendKind::Embedded,
        provider: None,
        seed: PersonaSeedSetting::None,
    }
}

fn declarations() -> Value {
    let base = json!({"version":1,"model_hashes":[content_digest(MODEL.as_bytes())],
        "organism":{"name":NAME, "habitat":"text-v1",
        "control":content_digest(include_bytes!("mio.rs")),
        "language":content_digest(include_bytes!("agent.rs")),
        "draft":content_digest(include_bytes!("writer.rs")),
        "models":content_digest(include_bytes!("../../../../scripts/fusion/models.lock.json"))}});
    #[cfg(target_os = "linux")]
    let base = {
        let mut linux = base;
        linux["organism"]["cuda"] = json!(content_digest(include_bytes!(
            "../../../../scripts/fusion/cuda/lock.json"
        )));
        linux["organism"]["linux_draft"] =
            json!(content_digest(crate::writer::LINUX_WORKER.as_bytes()));
        linux
    };
    base
}

impl Session {
    pub fn new(
        root: &Path,
        provider: Provider,
        temporary: bool,
        diagnostics: bool,
    ) -> Result<Self> {
        let temp = temporary
            .then(|| tempfile::Builder::new().prefix("mio-session-").tempdir())
            .transpose()?;
        let root = temp
            .as_ref()
            .map_or_else(|| root.to_owned(), |d| d.path().join("individual"));
        Ok(Self {
            root,
            provider,
            diagnostics,
            _temporary: temp.map(Arc::new),
        })
    }

    pub fn start(&self) -> Result<Mio> {
        let root = &self.root;
        ensure!(!root.is_symlink(), "個体のシンボリックリンクは使えません");
        let fresh = !root.try_exists()?;
        if fresh {
            let mut dir = fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                dir.mode(0o700);
            }
            dir.create(root)?;
        }
        ensure!(
            root.is_dir() && !root.join("config/resident.json").try_exists()?,
            "既存の resident 個体は保持します。--state-dir で新しい保存先を指定してください"
        );
        let lease = fs::File::open(root)?;
        lease.try_lock().context("この個体は既に起動中です")?;
        let paths = RuntimePaths::new(root);
        let runtime = if fresh {
            Runtime::init_local_resident(root, embedded(), declarations())?
        } else {
            // Never adopt a partially initialized or foreign data directory.
            for file in [
                paths.config(),
                paths.database(),
                paths.genome(),
                root.join("identity-manifest.json"),
            ] {
                ensure!(
                    file.is_file() && !file.is_symlink(),
                    "専用個体のファイルがありません。上書きしません"
                );
            }
            let config = RuntimeConfig::load(&paths.config())?;
            let mut expected = RuntimeConfig::new(config.node_id, ResourceImplementation::FakeA);
            expected.persona = embedded();
            expected.decision = DecisionSetting::RuleBased;
            ensure!(
                config == expected,
                "専用個体の設定が異なります。上書きしません"
            );
            let mut runtime = Runtime::open(root, RuntimeOptions::default())?;
            runtime.set_identity_context(declarations())?;
            runtime
        };
        runtime.ensure_identity()?;
        Ok(Mio {
            runtime,
            provider: self.provider.clone(),
            sessions: VecDeque::new(),
            diagnostics: self.diagnostics,
            _lease: lease,
            _temporary: self._temporary.clone(),
        })
    }
}

impl Mio {
    pub fn turn(
        &mut self,
        subject: &str,
        text: &str,
        limit: usize,
    ) -> Result<(DialogueReply, Value)> {
        self.run(subject, text, limit, TurnSocialOptions::default())
    }
    pub fn host_frame(&mut self, subject: &str, request: &Value) -> Result<Value> {
        if let Some(action) = request["action"].as_str() {
            self.runtime.ensure_identity()?;
            let (mut dialogue, _, _) = self.checkout(subject)?;
            return Ok(chat::handle_quiet_social_action(
                &mut self.runtime,
                &mut dialogue,
                action,
                request,
            )?);
        }
        let text = request["message"].as_str().context("message")?;
        ensure!(
            !text.trim().is_empty() && text.len() <= 8192,
            "invalid message"
        );
        let opts = chat::parse_social_options(request)?;
        ensure!(
            opts.defer_delivery == opts.social_context.is_some(),
            "delivery protocol"
        );
        let (reply, _) = self.run(subject, text, usize::MAX, opts)?;
        Ok(serde_json::to_value(reply)?)
    }
    fn checkout(&mut self, subject: &str) -> Result<(DialogueSession, Language, Body)> {
        let runtime = &mut self.runtime;
        Ok(
            match self
                .sessions
                .iter()
                .position(|(d, _, _)| d.subject() == subject)
            {
                Some(i) => self.sessions.remove(i).expect("position exists"),
                None => {
                    let language = self.provider.attach();
                    let dialogue = DialogueSession::start_with_providers(
                        runtime,
                        subject,
                        PrivacyConstraint::LocalOnly,
                        Box::new(RuleBasedDecisionProvider),
                        Some(Box::new(language.clone())),
                    )?;
                    (dialogue, language, Body::restore(runtime, subject)?)
                }
            },
        )
    }
    fn run(
        &mut self,
        subject: &str,
        text: &str,
        limit: usize,
        opts: TurnSocialOptions,
    ) -> Result<(DialogueReply, Value)> {
        let (mut dialogue, language, mut body) = self.checkout(subject)?;
        let runtime = &mut self.runtime;
        let control = body.sense(runtime.individual_id(), &runtime.phenotype(), text.len());
        dialogue.set_statement_ranker(self.provider.ranker(control.reflex));
        language.begin(control, limit)?;
        // Accept the expression into the host buffer. A socket write is never
        // taken as proof of human receipt. Only release a verified expression.
        let pending = opts.defer_delivery;
        let reply = dialogue.turn_with_social(runtime, text, opts, |_| Ok(()))?;
        if pending {
            // The resident checks its social policy first. Only a platform
            // delivery receipt may admit the proposal. Rebuild from disk next turn.
            let trace = language
                .take_trace(reply.turn_id)
                .context("missing social trace")?;
            return Ok((reply, trace));
        }
        let writeback = &reply
            .c0
            .as_ref()
            .context("missing C0 result")?
            .memory_writeback;
        ensure!(
            writeback["event"] == "memory_writeback_verified"
                && writeback["input_evidence_id"] == json!(reply.input_evidence_id)
                && writeback["generated_evidence_id"] == json!(reply.generated_evidence_id),
            "unverified turn"
        );
        let trace = language
            .take_trace(reply.turn_id)
            .context("missing turn trace")?;
        if self.diagnostics {
            eprintln!("{trace}");
        }
        body.record(text.len(), reply.response.len());
        self.sessions.push_front((dialogue, language, body));
        self.sessions.truncate(16);
        Ok((reply, trace))
    }
    pub fn status(&self) -> Result<Value> {
        let head = self.runtime.head()?;
        let status = memory_writeback::status(&self.runtime)?;
        Ok(
            json!({"object":"mio","model":MODEL,"name":NAME,"individual_id":head.individual_id,
            "root_commit_id":self.runtime.individual().root_commit_id,"generation":head.generation.0,
            "genome_hash":self.runtime.genome().hash,"unresolved":status["unresolved"],"aborted":status["aborted"],
            "identity_gate":self.runtime.identity_status()?.state}),
        )
    }
}
impl Drop for Mio {
    fn drop(&mut self) {
        self.runtime.stopping();
    }
}

/// Explicit import works only on a dedicated snapshot. Keep the old baseline
/// intact until the exact changed components have been reviewed.
pub fn import(mut args: impl Iterator<Item = String>) -> Result<()> {
    use kamimusuhi_runtime::identity_gate::{GateState, Manifest};
    let root = PathBuf::from(args.next().context("snapshot directory")?);
    let accept = args.next();
    ensure!(
        args.next().is_none() && !root.is_symlink(),
        "snapshot arguments"
    );
    let paths = RuntimePaths::new(&root);
    let lock = fs::File::open(&root)?;
    lock.try_lock()?;
    for path in [
        &paths.database(),
        &root.join("identity-manifest.json"),
        &root.join("source-node.json"),
    ] {
        ensure!(
            path.is_file() && !path.is_symlink(),
            "missing snapshot input"
        );
    }
    let (individual, head) = Runtime::inspect_continuity(&root)?;
    let before: Manifest = serde_json::from_slice(&fs::read(root.join("identity-manifest.json"))?)?;
    ensure!(
        before.binding.individual_id == individual.individual_id
            && before.binding.root_commit_id == individual.root_commit_id,
        "snapshot identity mismatch"
    );
    let node = serde_json::from_slice(&fs::read(root.join("source-node.json"))?)?;
    let mut config = RuntimeConfig::new(node, ResourceImplementation::FakeA);
    config.persona = embedded();
    config.decision = DecisionSetting::RuleBased;
    if !paths.config().try_exists()? {
        ensure!(
            accept.is_none() && !paths.config().is_symlink(),
            "review snapshot first"
        );
        config.save(&paths.config())?;
    }
    ensure!(
        !paths.config().is_symlink() && config == RuntimeConfig::load(&paths.config())?,
        "configuration mismatch"
    );
    if !paths.genome().try_exists()? {
        ensure!(
            accept.is_none() && !paths.genome().is_symlink(),
            "missing genome"
        );
        kamimusuhi_core::genome::Genome::new_default().save(&paths.genome())?;
    }
    let mut runtime = Runtime::open(&root, RuntimeOptions::default())?;
    runtime.set_identity_context(declarations())?;
    if let Some(token) = accept {
        ensure!(
            runtime.identity_status()?.state == GateState::AcceptRequired,
            "not a pending revision"
        );
        runtime.accept_identity(&token)?;
        runtime.ensure_identity()?;
        ensure!(runtime.head()? == head, "head changed");
    }
    println!("{}", serde_json::to_string(&runtime.identity_status()?)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temporary_root_outlives_session() -> Result<()> {
        let parent = tempfile::tempdir()?;
        let session = Session::new(
            parent.path(),
            Provider::new(crate::api::tests::Fixture("test"), false),
            true,
            false,
        )?;
        let root = session.root.clone();
        let mut mio = session.start()?;
        drop(session);
        assert!(root.is_dir());
        mio.turn("temporary", "hello", 128)?;
        drop(mio);
        assert!(!root.exists());
        assert!(parent.path().is_dir());
        Ok(())
    }
}
