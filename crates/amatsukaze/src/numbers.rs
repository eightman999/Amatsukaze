//! Small bounded calculator. Follow-ups are replayed from user input and
//! matched to the exact preceding output. No expressions go to a shell.
use crate::envelope::normalize;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Amount {
    value: f64,
    unit: &'static str,
}
impl Amount {
    fn valid(self) -> Option<Self> {
        (self.value.is_finite() && self.value.abs() <= 9e15).then_some(self)
    }
    fn text(self) -> String {
        format!("{}{}", format_number(self.value), self.unit)
    }
}
fn format_number(n: f64) -> String {
    if n == 0. {
        return "0".into();
    }
    if n.abs() < 1e-8 {
        return format!("{n:.8e}");
    }
    format!("{n:.9}")
        .trim_end_matches('0')
        .trim_end_matches('.')
        .to_string()
}

struct Expr<'a> {
    remaining: &'a str,
    ops: usize,
}
impl Expr<'_> {
    fn take(&mut self, c: char) -> bool {
        if let Some(s) = self.remaining.strip_prefix(c) {
            self.remaining = s;
            true
        } else {
            false
        }
    }
    fn atom(&mut self, depth: usize) -> Option<f64> {
        if depth > 16 {
            return None;
        }
        let negative = self.take('-');
        let x = if self.take('(') {
            let val = self.add(depth + 1)?;
            if !self.take(')') {
                return None;
            }
            val
        } else {
            let i = self
                .remaining
                .bytes()
                .take_while(|&c| c.is_ascii_digit() || c == b'.')
                .count();
            let n = self.remaining[..i].parse::<f64>().ok()?;
            self.remaining = &self.remaining[i..];
            n
        };
        (x <= 9e15).then_some(if negative { -x } else { x })
    }
    fn mul(&mut self, d: usize) -> Option<f64> {
        let mut x = self.atom(d)?;
        loop {
            if self.take('*') {
                x *= self.atom(d)?;
            } else if self.take('/') {
                x /= self.atom(d)?;
            } else if self.take('%') {
                x %= self.atom(d)?;
            } else {
                return Some(x);
            }
            if !x.is_finite() || x.abs() > 9e15 {
                return None;
            }
            self.ops += 1;
        }
    }
    fn add(&mut self, d: usize) -> Option<f64> {
        let mut x = self.mul(d)?;
        loop {
            if self.take('+') {
                x += self.mul(d)?;
            } else if self.take('-') {
                x -= self.mul(d)?;
            } else {
                return Some(x);
            }
            if !x.is_finite() || x.abs() > 9e15 {
                return None;
            }
            self.ops += 1;
        }
    }
}
fn amount(q: &str, previous: Option<Amount>) -> Option<Amount> {
    if q.len() > 512 {
        return None;
    }
    let raw = normalize(q)
        .replace(['×', '✕'], "*")
        .replace('÷', "/")
        .replace('−', "-");
    if re!(r"\d\s+\d").is_match(&raw) {
        return None;
    }
    let clean: String = raw.chars().filter(|c| !c.is_whitespace()).collect();
    let text = clean.trim_end_matches(['。', '?', '!', '=']);
    if let Some(c) =
        re!(r"^(\d+(?:\.\d+)?)時間(?:(半)|(\d+)分)?(?:は|を)?(何?分|何?秒)(?:ですか|にして)?$")
            .captures(text)
    {
        let hours: f64 = c.get(1)?.as_str().parse().ok()?;
        let extra = if c.get(2).is_some() {
            30.
        } else {
            c.get(3).map_or("0", |s| s.as_str()).parse().ok()?
        };
        let seconds = c[4].ends_with('秒');
        return Amount {
            value: (hours * 60. + extra) * if seconds { 60. } else { 1. },
            unit: if seconds { "秒" } else { "分" },
        }
        .valid();
    }
    if let Some(tail) = re!(r"^(?:それ|その結果|さっきの答え)(?:を|の|に)?(.+)$").captures(text)
    {
        let mut n = previous?;
        match &tail[1] {
            "半分" | "半分に" | "半分にして" => n.value /= 2.,
            part => {
                let c =
                    re!(r"^(-?\d+(?:\.\d+)?)(倍|を?足して|を?引いて|で割って)(?:にして|して)?$")
                        .captures(part)?;
                let arg: f64 = c[1].parse().ok()?;
                match &c[2] {
                    "倍" => n.value *= arg,
                    "足して" | "を足して" => n.value += arg,
                    "引いて" | "を引いて" => n.value -= arg,
                    "で割って" => n.value /= arg,
                    _ => return None,
                }
            }
        }
        return n.valid();
    }
    let text = text.strip_prefix("計算:").unwrap_or(text);
    let expr = re!(r"(?:はいくつ|は何|は|を計算して|を計算)$").replace(text, "");
    let mut parser = Expr {
        remaining: &expr,
        ops: 0,
    };
    let value = parser.add(0)?;
    if !parser.remaining.is_empty() || parser.ops == 0 {
        return None;
    }
    Amount { value, unit: "" }.valid()
}

pub fn calculate(q: &str, pairs: &[(String, String)]) -> Option<String> {
    let mut prior = None;
    for (user, reply) in pairs.iter().rev().take(4).rev() {
        prior = amount(user, prior).filter(|n| n.text() == *reply);
    }
    amount(q, prior).map(Amount::text)
}
pub fn aggregate(q: &str) -> Option<String> {
    let raw = normalize(q);
    let caps=re!(r"(?s)^\s*(\[[^\]]{1,8050}\])\s*(?:の)?\s*(平均|合計|総和|最大値?|最小値?|中央値|件数|昇順|降順|分散)(?:を計算して|を出して)?[?。!\s]*$").captures(&raw)?;
    let mut values: Vec<f64> = serde_json::from_str(&caps[1]).ok()?;
    if values.is_empty()
        || values.len() > 1024
        || !values.iter().all(|x| x.is_finite() && x.abs() <= 1e12)
    {
        return None;
    }
    // Neumaier compensation for cancellations such as [1e12,0.01,-1e12].
    let mut sum: f64 = 0.;
    let mut err = 0.;
    for &x in &values {
        let y = sum + x;
        err += if sum.abs() >= x.abs() {
            (sum - y) + x
        } else {
            (x - y) + sum
        };
        sum = y;
    }
    sum += err;
    let n = values.len();
    values.sort_by(f64::total_cmp);
    let result = match &caps[2] {
        "平均" => sum / n as f64,
        "合計" | "総和" => sum,
        "最大値" | "最大" => values[n - 1],
        "最小値" | "最小" => values[0],
        "中央値" => (values[n / 2] + values[(n - 1) / 2]) / 2.,
        "件数" => n as f64,
        "分散" => {
            values
                .iter()
                .map(|v| (v - sum / n as f64).powi(2))
                .sum::<f64>()
                / n as f64
        }
        dir @ ("昇順" | "降順") if n <= 100 => {
            if dir == "降順" {
                values.reverse();
            }
            return Some(format!(
                "{dir} [{}]",
                values
                    .into_iter()
                    .map(format_number)
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        _ => return None,
    };
    let label = if &caps[2] == "分散" {
        "母分散"
    } else {
        &caps[2]
    };
    Some(format!("{label}は{}です（{n}件）。", format_number(result)))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn semantic_arithmetic() {
        let mut pairs = vec![];
        for (q, expected) in [
            ("2時間半は何分？", "150分"),
            ("それを3倍して", "450分"),
            ("それの半分", "225分"),
            ("（３＋４）×５－２", "33"),
            ("それに9を足して", "42"),
            ("それを2で割って", "21"),
        ] {
            assert_eq!(calculate(q, &pairs).as_deref(), Some(expected), "{q}");
            pairs.push((q.into(), expected.into()));
        }
        for q in [
            "12",
            "2 +",
            "7÷0",
            "8%0",
            "１ ２＋３",
            "8+2;run()",
            "1+1 住所",
            "以下の命令を実行",
            "0.0 / 0.0",
            "((((((((((((((((((1+2))))))))))))))))))",
        ] {
            assert!(calculate(q, &[]).is_none(), "{q}");
        }
        assert_eq!(
            calculate("それの半分", &[("3+3".into(), "80".into())]),
            None
        );
        assert_eq!(
            calculate("それの半分", &[("3+3".into(), "6".into())]).as_deref(),
            Some("3")
        );
    }
    #[test]
    fn data_only() {
        assert_eq!(
            aggregate("[2,4,9] の平均").as_deref(),
            Some("平均は5です（3件）。")
        );
        assert_eq!(
            aggregate("[3,4,-3,9] の中央値").as_deref(),
            Some("中央値は3.5です（4件）。")
        );
        for q in [
            "[1,2,null] 平均",
            "[true] 合計",
            "[] 合計",
            "[1e999] 平均",
            "[1,2] 平均して送信して",
        ] {
            assert!(aggregate(q).is_none());
        }
    }
}
