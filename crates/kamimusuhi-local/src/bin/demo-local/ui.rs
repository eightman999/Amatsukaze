//! Exercise real UI actions and inject failures in this private browser only.
use super::*;
use kamimusuhi_local::browser::{Interceptor, Page};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};
const UNSAVED: &str = "受け取った返答をこのタブに保持しています。";
const INPUT: &str = "#hChatInput";
const SEND: &str = "#hChatSend";
#[derive(Clone, Copy, PartialEq)]
enum Fault {
    None,
    Connection,
    Intake,
    Journal,
}

#[derive(Clone)]
struct Network {
    mode: Rc<Cell<Fault>>,
    sent: Rc<RefCell<Vec<String>>>,
}
impl Network {
    fn hook(&self) -> Interceptor {
        let s = self.clone();
        Box::new(move |path, request| {
            let mode = s.mode.get();
            if path == "/v1/kamimusuhi/talk" {
                let body: Value = serde_json::from_str(
                    request["postData"].as_str().context("missing POST data")?,
                )?;
                s.sent.borrow_mut().push(
                    body["subject"]
                        .as_str()
                        .context("missing subject")?
                        .to_owned(),
                );
                match mode {
                    Fault::Intake => return Ok(Some((503, fixture::rejected()))),
                    Fault::Journal => {
                        return Ok(Some((
                            200,
                            json!({"task_id":"demo-unsaved","history_saved":false,"response":UNSAVED}),
                        )));
                    }
                    _ => {}
                }
            }
            Ok(match (mode, path) {
                (Fault::Connection, "/status") => Some((503, json!({"error":"unavailable"}))),
                (Fault::Journal, "/v1/kamimusuhi/history") => {
                    Some((503, json!({"error":"history_unavailable"})))
                }
                _ => None,
            })
        })
    }
    fn count(&self, n: usize) -> Result<()> {
        let sent = self.sent.borrow();
        ensure!(
            sent.len() == n && sent.iter().all(|s| s == "local-user"),
            "unexpected subject, dispatch count or automatic retry"
        );
        Ok(())
    }
}
fn contains(p: &mut Page, id: &str, text: &str) -> Result<()> {
    p.until(&format!(
        "document.getElementById({})?.textContent.includes({})",
        json!(id),
        json!(text)
    ))
}
fn status(p: &mut Page, text: &str) -> Result<()> {
    p.until(&format!(
        "document.getElementById('hStatusText')?.textContent.trim()==={}",
        json!(text)
    ))
}
fn visit_reader(p: &mut Page) -> Result<()> {
    p.click("#hThreadSwitcher")?;
    p.until("document.querySelector('[data-sw-subj=\"reader\"]')?.getClientRects().length")?;
    p.click("[data-sw-subj=\"reader\"]")?;
    contains(p, "hChatCol", "薄明色")
}
fn input(p: &mut Page, expected: &str) -> Result<()> {
    p.until("!document.getElementById('hChatInput').disabled")?;
    ensure!(
        p.eval("document.getElementById('hChatInput').value")? == expected,
        "draft mismatch"
    );
    Ok(())
}
fn submit_key(p: &mut Page) -> Result<()> {
    for kind in ["rawKeyDown", "keyUp"] {
        p.call("Input.dispatchKeyEvent",json!({"type":kind,"modifiers":2,"key":"Enter","code":"Enter","windowsVirtualKeyCode":13}))?;
    }
    Ok(())
}
pub fn check(port: u16) -> Result<()> {
    let shots = env::var_os("KAMIMUSUHI_UI_SCREENSHOTS").map(PathBuf::from);
    if let Some(dir) = &shots {
        fs::create_dir_all(dir)?
    }
    let url = format!("http://127.0.0.1:{port}/");
    for (label, width, height) in [("mobile", 390, 844), ("desktop", 1440, 900)] {
        let capture = |p: &mut Page, name: &str| -> Result<()> {
            if let Some(path) = &shots {
                p.screenshot(&path.join(format!("{label}-{name}.png")))?;
            }
            Ok(())
        };
        let net = Network {
            mode: Rc::new(Cell::new(Fault::None)),
            sent: Rc::default(),
        };
        let mut p = Page::demo(&url, width, height, net.hook())?;
        status(&mut p, "応答確認済み")?;
        p.until("['hChatInput','hStatusText'].every(id=>document.getElementById(id).getClientRects().length)&&!document.getElementById('hChatNotice').textContent.trim()")?;
        capture(&mut p, "start")?;
        if label == "mobile" {
            for (w, h) in [(320, 640), (width, height)] {
                p.call(
                    "Emulation.setDeviceMetricsOverride",
                    json!({"width":w,"height":h,"deviceScaleFactor":1,"mobile":false}),
                )?;
                p.until(r#"['hThreadSwitcher','hStatusPill','hToggleMioStageBtn','hToggleStatusBtn']
                    .map(id=>document.getElementById(id).getBoundingClientRect())
                    .every((r,i,a)=>r.width>0 && r.left>=0 && r.right<=innerWidth && (!i||r.left>=a[i-1].right))"#)?;
            }
        }
        p.click("#hStatusPill")?;
        contains(&mut p, "hStatusPanelBody", MODEL)?;
        net.mode.set(Fault::Connection);
        p.click("#hpRefresh")?;
        status(&mut p, "接続エラー")?;
        net.mode.set(Fault::None);
        p.click("#hpRefresh")?;
        status(&mut p, "応答確認済み")?;
        p.click("#hCloseStatusPanel")?;
        let long = "あ".repeat(2731);
        p.fill(INPUT, &long)?;
        p.click(SEND)?;
        contains(&mut p, "hChatNotice", "8,192")?;
        input(&mut p, &long)?;
        net.count(0)?;
        p.fill(INPUT, &format!("動作確認 {label}"))?;
        p.click(SEND)?;
        contains(&mut p, "hChatCol", fixture::FIXTURE)?;
        input(&mut p, "")?;
        net.count(1)?;
        capture(&mut p, "reply")?;
        net.mode.set(Fault::Intake);
        let draft = "保存できなければ残す下書き";
        p.fill(INPUT, draft)?;
        submit_key(&mut p)?;
        contains(&mut p, "hChatNotice", "実行していません")?;
        contains(&mut p, "hChatNotice", "tabc12x")?;
        ensure!(
            p.eval("document.body.textContent.includes('operator-only fixture')")? == false,
            "revealed operator diagnostics"
        );
        input(&mut p, draft)?;
        net.mode.set(Fault::Journal);
        p.click(SEND)?;
        contains(&mut p, "hChatCol", UNSAVED)?;
        p.until("Array.from(document.querySelectorAll('.h-receipt')).at(-1)?.textContent.includes('履歴未保存')")?;
        contains(&mut p, "hChatNotice", "履歴を更新できません")?;
        input(&mut p, "")?;
        net.count(3)?;
        capture(&mut p, "warning")?;
        // Never touch the system clipboard. Allow the in-tab stub to be removed.
        p.eval("void Object.defineProperty(navigator,'clipboard',{configurable:true,value:{writeText:async t=>{window.lastCopy=t}}})")?;
        p.eval("document.querySelectorAll('[data-hcopy]').item(document.querySelectorAll('[data-hcopy]').length-1).setAttribute('data-test-copy','last')")?;
        p.click("[data-test-copy=last]")?;
        ensure!(p.eval("window.lastCopy")? == UNSAVED, "wrong reply copied");
        p.eval("void Object.defineProperty(navigator,'clipboard',{value:null})")?;
        p.click("[data-test-copy=last]")?;
        contains(&mut p, "mToast", "手動でコピー")?;
        net.mode.set(Fault::None);
        let local = "この会話だけの下書き";
        p.fill(INPUT, local)?;
        p.with_tab(width, height, |second| {
            status(second, "応答確認済み")?;
            visit_reader(second)?;
            capture(second, "reader")
        })?;
        input(&mut p, local)?;
        contains(&mut p, "hChatCol", UNSAVED)?;
        visit_reader(&mut p)?;
        ensure!(
            p.eval(&format!(
                "document.getElementById('hChatCol').textContent.includes({})",
                json!(UNSAVED)
            ))? == false,
            "unsaved reply leaked to other subject"
        );
        input(&mut p, "")?;
        p.click("#hBackMainBtn")?;
        input(&mut p, local)?;
        contains(&mut p, "hChatCol", UNSAVED)?;
        ensure!(
            p.eval("document.body.scrollWidth<=innerWidth")? == true,
            "horizontal page overflow"
        );
        p.verify_interception()?;
        p.call("Page.navigate", json!({"url":format!("{url}admin")}))?;
        p.until("document.getElementById('connText')?.textContent.trim()==='connected'")?;
        contains(&mut p, "memorySummary", "activation")?;
        ensure!(
            p.eval(&format!(
                "document.getElementById('thoughts').textContent.includes({})",
                json!(UNSAVED)
            ))? == false,
            "unsaved reply on admin page"
        );
        p.verify_interception()?;
        net.count(3)?;
        println!("PASS  {label} UI, reconnect, draft, unsaved reply, subjects and admin");
    }
    Ok(())
}
