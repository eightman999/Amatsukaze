//! Read-only inspection. Parse Rust syntax in a bounded subprocess without
//! expanding any macros. For C and C++ report lexical findings only.
use anyhow::{Context, Result, ensure};
use proc_macro2::Span;
use serde_json::{Value, json};
use std::{collections::BTreeSet, io::Read, process::Command};
use syn::{Expr, Stmt, spanned::Spanned, visit::Visit};

#[derive(Default)]
struct Lints {
    issues: BTreeSet<(usize, &'static str)>,
    functions: usize,
}
impl Lints {
    fn flag(&mut self, span: Span, detail: &'static str) {
        self.issues.insert((span.start().line, detail));
    }
}
fn zero(expr: &Expr) -> bool {
    match expr {
        Expr::Lit(x) => matches!(&x.lit,syn::Lit::Int(i) if i.base10_digits()=="0"),
        Expr::Paren(p) => zero(&p.expr),
        _ => false,
    }
}
impl<'ast> Visit<'ast> for Lints {
    fn visit_signature(&mut self, s: &'ast syn::Signature) {
        self.functions += 1;
        syn::visit::visit_signature(self, s);
    }
    fn visit_expr_binary(&mut self, b: &'ast syn::ExprBinary) {
        if matches!(
            b.op,
            syn::BinOp::Div(_)
                | syn::BinOp::Rem(_)
                | syn::BinOp::DivAssign(_)
                | syn::BinOp::RemAssign(_)
        ) && zero(&b.right)
        {
            self.flag(b.op.span(),"除数が 0 です。整数演算ではエラーになるため、入力の検査か checked_div などを使ってください。");
        }
        syn::visit::visit_expr_binary(self, b);
    }
    fn visit_expr_method_call(&mut self, m: &'ast syn::ExprMethodCall) {
        if m.method == "unwrap" || m.method == "expect" {
            self.flag(m.method.span(),"値がない場合や失敗時にパニックになる可能性があります。呼び出し元に返せる場合は ? や match を検討してください。");
        }
        syn::visit::visit_expr_method_call(self, m);
    }
    fn visit_expr_unsafe(&mut self, u: &'ast syn::ExprUnsafe) {
        self.flag(
            u.unsafe_token.span(),
            "unsafe の前提条件と寿命を確認してください。安全性の根拠をコメントに残せます。",
        );
        syn::visit::visit_expr_unsafe(self, u);
    }
    fn visit_macro(&mut self, m: &'ast syn::Macro) {
        if m.path.is_ident("todo") || m.path.is_ident("unimplemented") {
            self.flag(
                m.span(),
                "未実装の分岐です。ここに到達するとパニックになります。",
            );
        }
        syn::visit::visit_macro(self, m);
    }
    fn visit_block(&mut self, b: &'ast syn::Block) {
        for two in b.stmts.windows(2) {
            if matches!(
                two[0],
                Stmt::Expr(Expr::Return(_) | Expr::Break(_) | Expr::Continue(_), _)
            ) && !matches!(two[1], Stmt::Item(_))
            {
                self.flag(
                    two[1].span(),
                    "直前の文で制御が移るため、同じブロックのこの文には到達しません。",
                );
            }
        }
        syn::visit::visit_block(self, b);
    }
}

fn c_family(text: &str) -> Lints {
    let mut lint = Lints::default();
    // Preserve line numbers while hiding string/comment contents.
    let hidden = re!(r#"(?s:/\*.*?(?:\*/|\z))|//[^\n]*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'"#)
        .replace_all(text, |c: &regex::Captures<'_>| {
            format!(" {}", "\n".repeat(c[0].matches('\n').count()))
        });
    let rules = [
        (
            re!(r"\b(?:gets|strcpy|strcat|sprintf)\s*\("),
            "書き込み先の容量を超えないか確認してください。出力の上限や戻り値の検査も必要です。",
        ),
        (
            re!(r"\b(?:malloc|calloc|realloc)\s*\("),
            "確保サイズの上限、失敗時の分岐、解放の組み合わせを確認してください。",
        ),
        (
            re!(r"\b(?:if|while)\s*\([^;()]*[^=!<>]=[^=]"),
            "条件の中に代入があります。比較の意図なら == を使ってください。",
        ),
        (
            re!(r"[/%]\s*0(?:[uUlL]*)\s*[;,)}]"),
            "除数が 0 です。整数演算の前に検査してください。",
        ),
        (
            re!(r"\b(?:std::)?move\s*\(\s*std::move\s*\("),
            "std::move の重複を確認してください。",
        ),
    ];
    for (i, line) in hidden.lines().enumerate() {
        for (pattern, detail) in rules {
            if pattern.is_match(line) {
                lint.issues.insert((i + 1, detail));
            }
        }
    }
    lint
}

fn inspect(raw: &str) -> Value {
    let raw = raw.trim_end();
    let (lang, src) = if let Some((open, rest)) = raw
        .split_once('\n')
        .filter(|(o, _)| o.starts_with("```") || o.starts_with("~~~"))
    {
        (
            &open[3..],
            rest.strip_suffix(&open[..3]).unwrap_or(rest).trim_end(),
        )
    } else {
        ("", raw)
    };
    let is_c=matches!(lang.trim(),"cpp"|"c++"|"c"|"cc") || (lang.is_empty() &&
        re!(r"(?m)^\s*(?:#\s*(?:include|define)\b|(?:static\s+)?(?:void|int|char|float|double|long|unsigned|auto)\s+\*?\w+|using namespace |std::)").is_match(src));
    let n = src.lines().count();
    let (lint, summary) = if is_c {
        (
            c_family(src),
            format!("C/C++ {n}行を字句レベルで確認しました。構文・型は未確認です。"),
        )
    } else {
        let ast = match syn::parse_file(src) {
            Ok(f) => f,
            Err(e) => {
                return json!({"summary":format!("Rust {}行目付近に構文エラーがあります。ファイル単位のコードを貼ってください。実行していません。",e.span().start().line),
                "review":{"language":"rust","syntax":false,"lines":n}});
            }
        };
        let mut visitor = Lints::default();
        visitor.visit_file(&ast);
        let s = format!(
            "Rust {n}行、関数{}個を構文解析しました。型・マクロの展開結果は未確認です。",
            visitor.functions
        );
        (visitor, s)
    };
    let mut output = vec![summary, "コードは実行していません。".to_string()];
    if lint.issues.is_empty() {
        output.push("確認した項目では指摘はありません。".into());
    }
    for (i, msg) in lint.issues.iter().take(10) {
        output.push(format!("- {i}行目　{msg}"));
    }
    if lint.issues.len() > 10 {
        output.push(format!("ほか{}件あります。", lint.issues.len() - 10));
    }
    json!({"summary":output.join("\n"),"review":{"language":if is_c{"c/c++"}else{"rust"},
        "syntax":(!is_c).then_some(true),"lines":n,"findings":lint.issues.len()}})
}

pub fn stdin_main() -> Result<()> {
    let mut s = String::new();
    std::io::stdin().take(8193).read_to_string(&mut s)?;
    ensure!(s.len() <= 8192 && !s.trim().is_empty(), "code size");
    println!("{}", inspect(&s));
    Ok(())
}
pub fn review(text: &str) -> Result<(String, Value)> {
    let tmp = tempfile::tempdir()?;
    let data = crate::process::capture(
        Command::new(std::env::current_exe()?)
            .arg("--inspect-stdin")
            .env_clear()
            .current_dir(tmp.path()),
        text.as_bytes(),
        6,
        32768,
    )?;
    let mut row: Value = serde_json::from_slice(&data)?;
    Ok((
        row["summary"].as_str().context("review failed")?.into(),
        row["review"].take(),
    ))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rust_parse_never_expands() {
        let r = inspect(
            "fn run() {\n    let _ = include_str!(\"not-an-input\");\n    let n = Some(3).unwrap() / 0;\n    return;\n    todo!();\n}",
        );
        assert_eq!(r["review"]["findings"], 4);
        assert!(r["summary"].as_str().unwrap().contains("5行目"));
        assert_eq!(inspect("fn run( {}")["review"]["syntax"], false);
        assert_eq!(
            inspect("fn a() { /*  / 0 */ let s = \"x.unwrap()\"; }")["review"]["findings"],
            0
        );
    }
    #[test]
    fn c_family_is_lexical() {
        let c = inspect(
            "#include <stdio.h>\n/* gets(s);\n */\nint main(){\n if (x=y) strcpy(t, s);\n return x / 0;\n}",
        );
        assert_eq!(c["review"]["findings"], 3);
        assert!(c["review"]["syntax"].is_null());
        assert!(c["summary"].as_str().unwrap().contains("6行目"));
    }
}
