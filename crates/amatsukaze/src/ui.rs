//! Real loopback / file UI tests against the newly launched QA page only.
use crate::browser::Page;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fs, path::Path, thread, time::Duration};

fn scene(page: &mut Page) -> Result<Value> {
    let stats = page.eval("hMio3d.stats")?;
    ensure!(
        stats["variant"] == "tripo"
            && stats["bones"] == 91
            && stats["triangles"].as_u64() >= Some(600000)
            && stats["calls"].as_u64() > Some(40),
        "incomplete 3D {}",
        stats["variant"]
    );
    ensure!(
        page.eval(
            "document.querySelectorAll('#hMioPuppetCanvas,#hMioIdleVideo,#hMioClassicBtn').length"
        )? == 0,
        "obsolete fallback rendered"
    );
    Ok(
        json!({"variant":stats["variant"],"triangles":stats["triangles"],"bones":stats["bones"],"draw_calls":stats["calls"],"software_gl":stats["simplified"]}),
    )
}
fn hands(page: &mut Page, dir: &Path, mobile: bool) -> Result<()> {
    page.click("#hMioHands summary")?;
    let digits = ["thumb", "index", "middle", "ring", "pinky"];
    for side in ["R", "L"] {
        page.click(&format!("[data-mio-hand='{side}']"))?;
        page.until(&format!("hMio3d.stats.study==='{side}'"))?;
        ensure!(
            page.eval("document.querySelectorAll('.mio-digits input').length")? == 5,
            "finger selection"
        );
        if mobile {
            page.until("hMio3d.getBoundingClientRect().top>=-1 && hMio3d.getBoundingClientRect().bottom<=innerHeight+1")?;
        }
        for (k, name) in digits.iter().enumerate() {
            let old = page.eval("hMio3d.stats.frame")?;
            let value = (if side == "R" { 42 } else { 23 }) + k;
            page.fill(&format!("[data-digit='{name}']"), &value.to_string())?;
            page.until(&format!("hMio3d.stats.frame>{old}"))?;
        }
        if mobile {
            page.screenshot(&dir.join(format!("Mio-{side}-mobile.png")))?;
        }
    }
    page.click("[data-mio-hand='R']")?;
    page.until("hMio3d.stats.study==='R'")?;
    ensure!(page.eval("[...document.querySelectorAll('.mio-digits input')].every((el,i)=>Number(el.value)===42+i)")?==true,"hand state crossed sides");
    page.click("#hMioRelease")?;
    page.until("!hMio3d.stats.study")?;
    page.click("#hMioHands summary")?;
    Ok(())
}
fn portable(dir: &Path, art: &Path, mobile: bool) -> Result<Value> {
    let url = format!(
        "file://{}",
        art.join("Mio.html")
            .canonicalize()?
            .to_str()
            .context("local file URL")?
            .replace('%', "%25")
            .replace(' ', "%20")
            .replace('#', "%23")
            .replace('?', "%3F")
    );
    let (w, h) = if mobile { (390, 844) } else { (1440, 944) };
    let mut page = Page::open(&url, w, h, mobile)?;
    let mut report = scene(&mut page)?;
    ensure!(page.eval("document.body.scrollWidth<=innerWidth+1 && document.querySelector('.console').scrollWidth<=document.querySelector('.console').clientWidth+1")?==true,"horizontal overflow");
    page.screenshot(&dir.join(if mobile {
        "Mio-studio-mobile.png"
    } else {
        "Mio-studio.png"
    }))?;
    hands(&mut page, dir, mobile)?;
    page.click("[data-mio-view='face']")?;
    page.click("[data-mio-outfit='gothic']")?;
    page.click("[data-mio-mode='blush']")?;
    page.until("hMioStage.dataset.expression==='blush' && hMioPin.value==='gothic_bow'")?;
    page.click("#hMioGlasses")?;
    page.until("!hMioGlasses.checked")?;
    page.call("Page.reload", json!({"ignoreCache":true}))?;
    page.until("document.getElementById('hMio3d')?.stats?.frame>1 && !hMioGlasses.checked && hMioPin.value==='gothic_bow'")?;
    page.click("#hMioReset")?;
    page.until(
        "hMioGlasses.checked && hMioPin.value==='crystal' && hMio3d.stats.variant==='tripo'",
    )?;
    if !mobile {
        page.fill("#line", "<svg>水面の月</svg>")?;
        page.click("#lineForm button")?;
        page.until(
            "hMioSpeech.textContent==='<svg>水面の月</svg>' && !hMioSpeech.querySelector('svg')",
        )?;
        for view in ["face", "full", "portrait"] {
            page.click(&format!("[data-mio-view='{view}']"))?;
        }
        for gesture in ["grace", "wave", "glasses", "welcome", "cast"] {
            page.click(&format!("[data-mio-gesture='{gesture}']"))?;
            page.until(&format!("hMioStage.dataset.gesture==='{gesture}'"))?;
        }
        pause(&mut page)?;
    }
    ensure!(
        page.files.iter().all(|f| f == "/") && page.posts.is_empty(),
        "offline viewer network"
    );
    report["width"] = json!(w);
    report["height"] = json!(h);
    report["fingers"] = json!(10);
    report["outgoing"] = json!(0);
    eprintln!("PASS file viewer {w}x{h} · ten independent controls, outfit recovery, no network");
    Ok(report)
}
fn pause(p: &mut Page) -> Result<()> {
    p.click("#hMioPause")?;
    let frame = p.eval("hMio3d.stats.frame")?;
    thread::sleep(Duration::from_millis(260));
    ensure!(
        p.eval("hMio3d.stats.frame")? == frame,
        "animation advanced while paused"
    );
    p.click("#hMioPause")?;
    p.until(&format!("hMio3d.stats.frame>{frame}"))
}
fn directory() -> Result<&'static Path> {
    let dir = Path::new("artifacts/fusion");
    fs::create_dir_all(dir)?;
    Ok(dir)
}
pub fn viewer(art: &Path) -> Result<Value> {
    let dir = directory()?;
    Ok(json!({"desktop":portable(dir,art,false)?,"mobile":portable(dir,art,true)?}))
}

fn send(p: &mut Page, text: &str, must: &str, avoid: &str) -> Result<Value> {
    let n = p.talks.len();
    let count = p.posts.len();
    let before = p.eval("hMio3d.stats.frame")?;
    p.fill("#hChatInput", text)?;
    p.click("#hChatSend")?;
    p.until("!hChatInput.value && !hChatSend.disabled")?;
    p.until(&format!("hMio3d.stats.frame>{before}"))?;
    ensure!(
        p.talks.len() == n + 1 && p.talks[n].1 == 200,
        "expected one accepted message {}",
        n + 1
    );
    let response = p.call("Network.getResponseBody", json!({"requestId":p.talks[n].0}))?;
    let body = crate::envelope::loads(
        response["body"]
            .as_str()
            .context("response body")?
            .as_bytes(),
    )?;
    let answer = body["response"].as_str().context("text")?;
    ensure!(
        body["history_saved"] == true
            && body["task_id"].is_string()
            && answer.contains(must)
            && (avoid.is_empty() || !answer.contains(avoid)),
        "saved answer {}",
        n + 1
    );
    let marker = json!(must);
    p.until(&format!(
        "hMioSpeech.textContent.includes({marker}) && hChatCol.textContent.includes({marker})"
    ))?;
    let requests = &p.posts[count..];
    ensure!(
        requests
            .iter()
            .filter(|s| *s == "/v1/kamimusuhi/talk")
            .count()
            == 1
            && requests.iter().all(|s| matches!(
                &**s,
                "/v1/kamimusuhi/talk"
                    | "/v1/commitments"
                    | "/v1/tasks"
                    | "/v1/kamimusuhi/history"
                    | "/v1/agents"
                    | "/v1/kamimusuhi/memory"
                    | "/v1/kamimusuhi/self_notes"
            )),
        "unexpected write"
    );
    eprintln!(
        "PASS single browser submission {} · persisted answer and 3D speech",
        n + 1
    );
    Ok(body)
}
fn sample_wav() -> Vec<u8> {
    let n = 16_000_u32 * 5;
    let mut bytes = b"RIFF".to_vec();
    bytes.extend_from_slice(&(36 + 2 * n).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16_u32.to_le_bytes());
    bytes.extend_from_slice(&[1, 0, 1, 0]);
    bytes.extend_from_slice(&16_000_u32.to_le_bytes());
    bytes.extend_from_slice(&32_000_u32.to_le_bytes());
    bytes.extend_from_slice(&[2, 0, 16, 0]);
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&(2 * n).to_le_bytes());
    for i in 0..n {
        let t = f64::from(i) / 16_000.;
        let a = t * std::f64::consts::TAU * 220.;
        let sample = if (0.5..0.96).contains(&t.fract()) {
            0.38 * a.sin() + 0.11 * (a * 2.).sin()
        } else {
            0.
        };
        bytes.extend_from_slice(&((sample * 32767.) as i16).to_le_bytes());
    }
    bytes
}
fn wav(p: &mut Page, file: &Path) -> Result<()> {
    let document = p.call("DOM.getDocument", json!({"depth":0}))?;
    let input = p.call(
        "DOM.querySelector",
        json!({"nodeId":document["root"]["nodeId"],"selector":"#hMioWav"}),
    )?;
    p.call(
        "DOM.setFileInputFiles",
        json!({"nodeId":input["nodeId"],"files":[file.canonicalize()?]}),
    )?;
    Ok(())
}
fn audio(p: &mut Page) -> Result<Value> {
    let tmp = tempfile::tempdir()?;
    let file = tmp.path().join("signal.wav");
    fs::write(&file, sample_wav())?;
    let idx = p.posts.len();
    let result = p.eval(
        r#"(()=>{
        const s=new Float32Array(16000);
        for(let i=8000;i<s.length;i++)s[i]=.4*Math.sin(i*.13);
        const {sample}=MioHumanoit.analyze(s);
        let t=0;while(t<99&&sample(.01*t).raw[0]<.3)t++;
        return [sample(.23).raw[0],t*10,sample(.83).raw[0]];
    })()"#,
    )?;
    ensure!(
        result[0].as_f64() == Some(0.)
            && result[1].as_i64().is_some_and(|t| (t - 500).abs() <= 40)
            && result[2].as_f64() > Some(0.72),
        "UHV1 {result}"
    );
    p.click("#hMioWardrobeBtn")?;
    wav(p, &file)?;
    p.until("hMioStage.dataset.speech==='WAV'")?;
    p.click("#hMioDone")?;
    p.click("#hMioPause")?;
    let position = p.eval("hMio3d.stats.voiceSeconds")?;
    let jaw = p.eval("hMio3d.stats.jaw")?;
    // Force a layout change and a render while paused.
    p.eval("mioPlayer.resize()")?;
    thread::sleep(Duration::from_millis(245));
    let frozen = p.eval("hMio3d.stats.voiceSeconds")?;
    ensure!(
        position.is_number() && frozen == position && p.eval("hMio3d.stats.jaw")? == jaw,
        "audio clock while paused {position} -> {frozen}"
    );
    p.click("#hMioPause")?;
    p.until(&format!("hMio3d.stats.voiceSeconds>{position}"))?;
    let sample=p.eval(r#"(async()=>{
        const high=[],low=[],frames=new Set();
        for(let i=0;i<145;i++){
            const {frame,voiceSeconds:t,jaw}=hMio3d.stats;
            if(!Number.isFinite(t))break;
            if(!frames.has(frame)){
                frames.add(frame);
                if(t%1>.61&&t%1<.90)high.push(jaw);
                if(t%1>.16&&t%1<.43)low.push(jaw);
            }
            await new Promise(done=>setTimeout(done,43));
        }
        return {frames:frames.size,voiced:high.length,silent:low.length,minOpen:Math.min(...high),maxQuiet:Math.max(...low)};
    })()"#)?;
    ensure!(
        sample["voiced"].as_u64() > Some(0)
            && sample["silent"].as_u64() > Some(0)
            && sample["minOpen"].as_f64() > Some(0.72)
            && sample["maxQuiet"].as_f64().is_some_and(|v| v < 0.04),
        "mouth timing {sample}"
    );
    p.until("hMioStopVoice.hidden")?;
    p.click("#hMioWardrobeBtn")?;
    let bad = tmp.path().join("bad.wav");
    fs::write(&bad, b"bad audio")?;
    wav(p, &bad)?;
    p.until("hMioVoiceNote.textContent.includes('PCM')")?;
    p.click("#hMioDone")?;
    ensure!(
        p.posts[idx..].iter().all(|s| matches!(
            &**s,
            "/v1/tasks" | "/v1/commitments" | "/v1/kamimusuhi/history"
        )),
        "unexpected write during audio"
    );
    p.eval("mioTriggerReaction('reply','前の会話にだけ表示')")?;
    wav(p, &file)?;
    p.until("hMioStage.dataset.speech==='WAV'")?;
    p.eval("setSubject('after-audio')")?;
    p.until("!hMioSpeech.textContent.includes('前の会話') && hMioStopVoice.hidden")?;
    eprintln!(
        "PASS WAV · UHV1 sampled at {} ms, playback, pause, subject switch, invalid audio",
        result[1]
    );
    Ok(json!({"onset_ms":result[1],"playback":sample}))
}
fn recovery(p: &mut Page) -> Result<()> {
    p.eval("clearMioReply()")?;
    p.call(
        "Emulation.setEmulatedMedia",
        json!({"features":[{"name":"prefers-reduced-motion","value":"reduce"}]}),
    )?;
    p.until("hMioStageMode.textContent==='動きを軽減'")?;
    p.eval("new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(()=>requestAnimationFrame(()=>done(true)))))")?;
    let idle = p.eval("hMio3d.stats.frame")?;
    thread::sleep(Duration::from_millis(310));
    ensure!(p.eval("hMio3d.stats.frame")? == idle, "reduced motion");
    p.click("[data-mio-mode='smile']")?;
    p.until(&format!("hMio3d.stats.frame>{idle}"))?;
    p.eval("window.loss=hMio3d.getContext('webgl2').getExtension('WEBGL_lose_context');loss.loseContext()")?;
    p.until("!hMioRetry.hidden && !hMioFallbackImg.hidden")?;
    thread::sleep(Duration::from_millis(380));
    p.eval("loss.restoreContext()")?;
    p.until("hMioStage.dataset.renderer==='humanoit' && hMio3d.stats.variant==='tripo' && hMioFallbackImg.hidden")?;
    eprintln!("PASS motion reduction, WebGL context recovery");
    Ok(())
}
pub fn resident(url: &str) -> Result<Value> {
    let dir = directory()?;
    let mut p = Page::open(url, 1500, 948, false)?;
    let work = |p: &mut Page| -> Result<Value> {
        let mut report = scene(p)?;
        ensure!(p.files.iter().any(|v|v=="/assets/mio/sculpt.gz") &&
            p.eval("localStorage.getItem('km.mioModel')===localStorage.getItem('km.mioWardrobe') && localStorage.getItem('km.mioModel').includes('school')")?==true,"local model or legacy preferences");
        p.eval("setMuseView('chat')")?;
        send(p, "おはよう", "おはよう", "")?;
        send(p, "しおりの色は薄紫です。", "この会話", "")?;
        send(p, "訂正、しおりの色は若草色です。", "この会話", "")?;
        send(p, "しおりの色は何色だっけ？", "若草色", "薄紫")?;
        p.screenshot(&dir.join("Amatsukaze.png"))?;
        p.eval("setSubject('another-test')")?;
        ensure!(
            p.eval("!hMioSpeech.textContent.includes('若草色')")? == true,
            "old reply after subject switch"
        );
        let other = send(p, "しおりの色は何色だっけ？", "根拠", "若草色")?;
        ensure!(other["history_messages"] == 0, "subject separation");
        send(p, "2時間半は何分？", "150", "")?;
        p.fill("#hChatInput", "/deep テスト")?;
        p.until("hChatInputDeep.textContent.includes('AXIOM')")?;
        p.fill("#hChatInput", "")?;
        p.until("!hChatInputDeep.textContent")?;
        report["turns"] = json!(p.talks.len());
        p.click("[data-mio-mode='wink']")?;
        p.click("[data-mio-gesture='wave']")?;
        p.until("hMio3d.stats.gestures.wave>.95 && hMioStage.dataset.expression==='wink'")?;
        pause(p)?;
        p.click("#hCloseMioStage")?;
        let last = p.eval("hMio3d.stats.frame")?;
        thread::sleep(Duration::from_millis(310));
        ensure!(
            p.eval("hMio3d.stats.frame")? == last,
            "closed stage still active"
        );
        p.click("#hAvatarBtn")?;
        p.until(&format!("hMio3d.stats.frame>{last}"))?;
        p.click("[data-mio-gesture='auto']")?;
        p.click("[data-mio-mode='neutral']")?;
        p.click("#hMioWardrobeBtn")?;
        hands(p, dir, false)?;
        p.click("#hMioDone")?;
        report["audio"] = audio(p)?;
        recovery(p)?;
        report["network"] = json!("ephemeral-loopback-only");
        Ok(report)
    };
    let r = work(&mut p);
    if r.is_err() {
        let _ = p.screenshot(&dir.join("qa-error.png"));
    }
    r
}
