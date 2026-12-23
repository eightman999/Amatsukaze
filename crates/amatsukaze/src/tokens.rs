//! Two separate Unigram vocabularies. The pinned Akebono SentencePiece
//! model uses identity normalization and a dummy prefix. JevLite's tokenizer
//! uses Metaspace without a prefix and carries different special token IDs.
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::{collections::HashMap, fs, path::Path};

struct Vocabulary {
    pieces: Vec<String>,
    scores: Vec<f32>,
    index: HashMap<String, u32>,
    byte_offset: u32,
    max_bytes: usize,
    prefix: bool,
    absent: f32,
}
pub struct Akebono(Vocabulary);
pub struct Jev(Vocabulary);

fn varint(bytes: &mut &[u8]) -> Result<usize> {
    let mut value = 0usize;
    for shift in (0..usize::BITS).step_by(7) {
        let (&b, tail) = bytes.split_first().context("short varint")?;
        *bytes = tail;
        ensure!((b as usize & 127) <= usize::MAX >> shift, "varint overflow");
        value |= (b as usize & 127) << shift;
        if b < 128 {
            return Ok(value);
        }
    }
    bail!("invalid varint")
}
fn take<'a>(bytes: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    let (head, tail) = bytes.split_at_checked(n).context("short protobuf field")?;
    *bytes = tail;
    Ok(head)
}
fn fields(mut bytes: &[u8]) -> Result<Vec<(usize, &[u8])>> {
    let mut out = vec![];
    while !bytes.is_empty() {
        let key = varint(&mut bytes)?;
        let size = match key & 7 {
            0 => {
                varint(&mut bytes)?;
                continue;
            }
            1 => 8,
            2 => varint(&mut bytes)?,
            5 => 4,
            _ => bail!("unexpected protobuf field"),
        };
        out.push((key >> 3, take(&mut bytes, size)?));
    }
    Ok(out)
}

impl Vocabulary {
    fn new(entries: Vec<(String, f32)>, prefix: bool, offset: u32, count: usize) -> Result<Self> {
        ensure!(entries.len() == count, "unexpected vocabulary size");
        let mut index = HashMap::new();
        let mut pieces = vec![];
        let mut scores = vec![];
        let mut max_bytes = 0;
        let mut minimum = 0f32;
        for (token, score) in entries {
            let id = pieces.len() as u32;
            ensure!(score.is_finite() && !token.is_empty(), "invalid piece");
            if (offset..offset + 256).contains(&id) {
                ensure!(token == format!("<0x{:02X}>", id - offset), "byte fallback");
            } else if id >= offset + 256 && score < 0. {
                minimum = minimum.min(score);
                max_bytes = max_bytes.max(token.len());
                index.insert(token.clone(), id);
            }
            pieces.push(token);
            scores.push(score);
        }
        ensure!(max_bytes > 0 && max_bytes <= 512, "piece length");
        Ok(Self {
            pieces,
            scores,
            index,
            byte_offset: offset,
            max_bytes,
            prefix,
            absent: minimum - 10.,
        })
    }
    fn encode(&self, input: &str) -> Vec<u32> {
        let text = if self.prefix {
            let clean = input.split_whitespace().collect::<Vec<_>>().join("▁");
            if clean.is_empty() {
                return vec![];
            }
            format!("▁{clean}")
        } else {
            input.replace(' ', "▁")
        };
        let n = text.len();
        let mut table = vec![(f32::NEG_INFINITY, 0usize, 0u32); n + 1];
        table[0].0 = 0.;
        for (i, ch) in text.char_indices() {
            let mut found_single = false;
            let start = i + ch.len_utf8();
            for j in start..=(i + self.max_bytes).min(n) {
                if !text.is_char_boundary(j) {
                    continue;
                }
                if let Some(&id) = self.index.get(&text[i..j]) {
                    found_single |= start == j;
                    let score = table[i].0 + self.scores[id as usize];
                    if score > table[j].0 {
                        table[j] = (score, i, id);
                    }
                }
            }
            let fallback = table[i].0 + self.absent;
            if !found_single && fallback > table[start].0 {
                table[start] = (fallback, i, 0);
            }
        }
        let mut output = vec![];
        let mut i = n;
        while i > 0 {
            let (_, prev, id) = table[i];
            if id == 0 {
                output.extend(
                    text.as_bytes()[prev..i]
                        .iter()
                        .rev()
                        .map(|&b| self.byte_offset + b as u32),
                );
            } else {
                output.push(id);
            }
            i = prev;
        }
        output.reverse();
        output
    }
    fn decode(&self, tokens: &[u32]) -> Result<String> {
        let mut bytes = vec![];
        for &id in tokens {
            if (self.byte_offset..self.byte_offset + 256).contains(&id) {
                bytes.push((id - self.byte_offset) as u8);
            } else {
                let p = self.pieces.get(id as usize).context("token out of range")?;
                bytes.extend_from_slice(p.as_bytes());
            }
        }
        let text = String::from_utf8(bytes)?.replace('▁', " ");
        Ok(if self.prefix {
            text.strip_prefix(' ').unwrap_or(&text).to_owned()
        } else {
            text
        })
    }
}

impl Akebono {
    pub fn load(model: &Path) -> Result<Self> {
        let mut list = vec![];
        let mut identity = false;
        for (field, value) in fields(&fs::read(model)?)? {
            if field == 1 {
                let row = fields(value)?;
                let piece = row.iter().find(|r| r.0 == 1).context("missing piece")?.1;
                let raw = row.iter().find(|r| r.0 == 2).context("missing score")?.1;
                list.push((
                    std::str::from_utf8(piece)?.to_owned(),
                    f32::from_le_bytes(raw.try_into()?),
                ));
            }
            if field == 3 {
                identity = fields(value)?
                    .iter()
                    .any(|r| r.0 == 1 && r.1 == b"identity");
            }
        }
        ensure!(identity, "unexpected normalizer");
        Ok(Self(Vocabulary::new(list, true, 3, 8192)?))
    }
    pub fn prompt(&self, turns: &[String]) -> Result<Vec<u32>> {
        ensure!(turns.len() % 2 == 1, "unpaired replies");
        let mut messages = turns;
        loop {
            let mut ids = vec![1];
            for (i, t) in messages.iter().enumerate() {
                let speaker = if i % 2 == 0 { "質問：" } else { "回答：" };
                ids.extend(self.0.encode(&format!("{speaker}{t}")));
            }
            ids.extend(self.0.encode("回答："));
            if ids.len() <= 384 {
                return Ok(ids);
            }
            ensure!(messages.len() > 1, "prompt too long");
            messages = &messages[2..];
        }
    }
    pub fn decode(&self, tokens: &[u32]) -> Result<String> {
        self.0.decode(tokens)
    }
}
impl Jev {
    #[cfg(test)]
    #[cfg(feature = "resident-api")]
    #[allow(dead_code)]
    pub fn fixture() -> Self {
        let mut entries = vec![("<unk>".into(), 0.)];
        entries.extend((0..256).map(|b| (format!("<0x{b:02X}>"), 0.)));
        entries.push(("▁".into(), -1.));
        Self(Vocabulary::new(entries, false, 1, 258).unwrap())
    }
    pub fn load(file: &Path) -> Result<Self> {
        let mut meta: Value = serde_json::from_slice(&fs::read(file)?)?;
        ensure!(
            meta["model"]["type"] == "Unigram"
                && meta["model"]["byte_fallback"] == true
                && meta["pre_tokenizer"]["prepend_scheme"] == "never",
            "unexpected Jev tokenizer"
        );
        let list = serde_json::from_value(meta["model"]["vocab"].take())?;
        Ok(Self(Vocabulary::new(list, false, 15, 102400)?))
    }
    pub fn encode(&self, t: &str) -> Vec<u32> {
        self.0.encode(t)
    }
    // Cut before storing the expression. Byte fallback can split a UTF-8
    // character. Keep the exact original substring, including literal ▁.
    pub fn bound(&self, text: &mut String, limit: usize) -> Result<(usize, bool)> {
        let ids = self.encode(text);
        if ids.len() <= limit {
            return Ok((ids.len(), false));
        }
        for end in (limit.saturating_sub(3)..=limit).rev() {
            if let Ok(prefix) = self.0.decode(&ids[..end]) {
                let chars = prefix.chars().count();
                let (cut, _) = text.char_indices().nth(chars).context("token boundary")?;
                text.truncate(cut);
                ensure!(!text.trim().is_empty(), "empty token prefix");
                return Ok((end, true));
            }
        }
        bail!("invalid token prefix")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn malformed_protobuf_fails() {
        for bytes in [&[10, 0xff][..], &[18, 3, 4], &[0xff; 11], &[6]] {
            assert!(fields(bytes).is_err());
        }
    }
    #[test]
    fn utf8_fallback_and_best_path() {
        let mut t = vec![("<unk>".into(), 0.)];
        for b in 0..256 {
            t.push((format!("<0x{b:02X}>"), 0.));
        }
        for (piece, s) in [("赤", -2.), ("い", -1.), ("赤い", -1.5), ("▁", -1.)] {
            t.push((piece.to_string(), s));
        }
        let v = Vocabulary::new(t, true, 1, 261).unwrap();
        let ids = v.encode("赤い 🦊");
        assert_eq!(ids[..3], [260, 259, 260]);
        assert_eq!(v.decode(&ids).unwrap(), "赤い 🦊");
        let jev = Jev(Vocabulary { prefix: false, ..v });
        let mut text = "赤い▁🦊".to_string();
        assert_eq!(jev.bound(&mut text, 5).unwrap(), (2, true));
        assert_eq!(text, "赤い▁");
        assert_eq!(jev.bound(&mut text, 2).unwrap(), (2, false));
    }
}
