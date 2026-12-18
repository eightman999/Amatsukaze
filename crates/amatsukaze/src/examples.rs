//! Only compile-time examples can enter this catalog. The chat process does
//! not launch a compiler. The test suite compiles the exact displayed snippets.
#[derive(Clone, Copy)]
enum Goal {
    Leap,
    Prime,
    Gcd,
    Series,
}
#[derive(Clone, Copy, PartialEq)]
enum Lang {
    Rust,
    C,
    Cpp,
}

pub struct Program {
    goal: Goal,
    lang: Lang,
}
impl Program {
    pub fn match_request(q: &str) -> Option<Self> {
        let lang = if re!(r"(?i)c\+\+|cpp\b").is_match(q) {
            Lang::Cpp
        } else if re!(r"(?i)(?:^|\s)c(?:言語|で|\s)").is_match(q) {
            Lang::C
        } else if re!(r"(?i)rust|関数|プログラム|コード|実装|アルゴリズム").is_match(q)
        {
            Lang::Rust
        } else {
            return None;
        };
        let goal = if re!(r"(?i)閏年|うるう年|leap.?year").is_match(q) {
            Goal::Leap
        } else if re!(r"(?i)素数(?:か|判定|を判定|の判定|チェック)|is.?prime").is_match(q)
        {
            Goal::Prime
        } else if re!(r"(?i)最大公約数|\bgcd\b").is_match(q) {
            Goal::Gcd
        } else if re!(r"(?i)1\s*から\s*n\s*まで.*(?:総和|合計|和)").is_match(q) {
            Goal::Series
        } else {
            return None;
        };
        Some(Self { goal, lang })
    }
    pub fn plan(&self) -> String {
        let (inputs, logic, tests) = self.description();
        format!("1. {inputs}\n2. {logic}\n3. テストでは{tests}を確認します。まだ実行していません。")
    }
    fn description(&self) -> (&'static str, &'static str, &'static str) {
        match self.goal {
            Goal::Leap => (
                "西暦の正の年を受け取ります。",
                "4の倍数で、100の倍数を除きます。ただし400年ごとの例外は閏年にします。",
                "1900年・2000年・2024年・2100年",
            ),
            Goal::Prime => (
                "32ビット符号なし整数を受け取ります。",
                "2より小さい数を除外します。除数の上限は平方根までで、乗算の桁あふれを避けます。",
                "0・1・2・完全平方数・大きい素数",
            ),
            Goal::Gcd => (
                "非負整数を2つ受け取ります。両方が0なら、この関数では0を返します。",
                "余りが0になるまで、ユークリッドの互除法を繰り返します。",
                "片方が0の入力・互いに素な入力・共通因数のある入力",
            ),
            Goal::Series => (
                "非負の32ビット整数 n を受け取ります。",
                "1から n までの和を n(n+1)/2 で求めます。加算の前に64ビットに広げます。",
                "0・1・10・32ビットの最大値",
            ),
        }
    }
    fn snippet(&self) -> String {
        if self.lang == Lang::Rust {
            return match self.goal {
                Goal::Leap=>"pub fn leap(y: u32) -> bool {\n    y > 0 && y % 4 == 0 && (y % 100 != 0 || y % 400 == 0)\n}",
                Goal::Prime=>"pub fn prime(n: u32) -> bool {\n    if n < 2 { return false; }\n    let mut d = 2;\n    while d <= n / d {\n        if n % d == 0 { return false; }\n        d += 1;\n    }\n    true\n}",
                Goal::Gcd=>"pub fn gcd(mut a: u32, mut b: u32) -> u32 {\n    while b != 0 {\n        (a, b) = (b, a % b);\n    }\n    a\n}",
                Goal::Series=>"pub fn sum_to(n: u32) -> u64 {\n    let n = u64::from(n);\n    n * (n + 1) / 2\n}",
            }.into();
        }
        let body = match self.goal {
            Goal::Leap => {
                "bool leap(uint32_t y) {\n    return y > 0 && y % 4 == 0 && (y % 100 != 0 || y % 400 == 0);\n}"
            }
            Goal::Prime => {
                "bool prime(uint32_t n) {\n    if (n < 2) return false;\n    for (uint32_t d = 2; d <= n / d; ++d) {\n        if (n % d == 0) return false;\n    }\n    return true;\n}"
            }
            Goal::Gcd => {
                "uint32_t gcd(uint32_t a, uint32_t b) {\n    while (b != 0) {\n        uint32_t r = a % b;\n        a = b;\n        b = r;\n    }\n    return a;\n}"
            }
            Goal::Series => {
                "uint64_t sum_to(uint32_t n) {\n    uint64_t x = n;\n    return x * (x + 1) / 2;\n}"
            }
        };
        let header = if self.lang == Lang::C {
            "#include <stdbool.h>\n"
        } else {
            ""
        };
        format!("{header}#include <stdint.h>\n\n{body}")
    }
    fn tag(&self) -> &'static str {
        match self.lang {
            Lang::Rust => "rust",
            Lang::C => "c",
            Lang::Cpp => "cpp",
        }
    }
    pub fn render(&self) -> String {
        let (inputs, logic, tests) = self.description();
        format!(
            "{inputs}{logic}\n\n```{}\n{}\n```\n\nテスト候補は{tests}です。この会話ではコンパイルや保存をしていません。",
            self.tag(),
            self.snippet()
        )
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::{Result, ensure};
    use std::{fs, process::Command};
    #[test]
    fn compile_fixed_examples() -> Result<()> {
        let dir = tempfile::tempdir()?;
        for lang in [Lang::Rust, Lang::C, Lang::Cpp] {
            let rust = lang == Lang::Rust;
            let mut src = String::new();
            for goal in [Goal::Leap, Goal::Prime, Goal::Gcd, Goal::Series] {
                src.push_str(&Program { lang, goal }.snippet());
                src.push('\n');
            }
            src.push_str(if rust {
                "fn main(){\n"
            } else {
                "#include <assert.h>\nint main(void){\n"
            });
            for check in [
                "!leap(0)",
                "!leap(1900)",
                "leap(2000)",
                "leap(2024)",
                "!leap(2100)",
                "!prime(0)",
                "!prime(1)",
                "prime(2)",
                "!prime(49)",
                "prime(4294967291)",
                "gcd(0,0)==0",
                "gcd(35,0)==35",
                "gcd(45,60)==15",
                "gcd(7,17)==1",
                "sum_to(0)==0",
                "sum_to(1)==1",
                "sum_to(10)==55",
                "sum_to(4294967295)==9223372034707292160",
            ] {
                src.push_str(&format!(
                    "assert{}({check});\n",
                    if rust { "!" } else { "" }
                ));
            }
            src.push_str("}\n");
            let (compiler, flag, file) = match lang {
                Lang::Rust => ("rustc", "--edition=2021", "demo.rs"),
                Lang::C => ("cc", "-std=c17", "demo.c"),
                Lang::Cpp => ("c++", "-std=c++20", "demo.cpp"),
            };
            fs::write(dir.path().join(file), src)?;
            ensure!(
                Command::new(compiler)
                    .current_dir(dir.path())
                    .args([flag, file, "-o", "example"])
                    .status()?
                    .success(),
                "compiler"
            );
            ensure!(
                Command::new(dir.path().join("example"))
                    .current_dir(dir.path())
                    .status()?
                    .success(),
                "example test"
            );
        }
        Ok(())
    }
}
