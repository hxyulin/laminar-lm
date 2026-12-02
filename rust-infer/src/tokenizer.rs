use anyhow::{Context, Result};
use base64::Engine;
use fancy_regex::Regex;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Deserialize)]
struct TokenizerMeta {
    pattern: String,
    special_tokens: HashMap<String, u32>,
}

pub struct MultiDomainBpe {
    encoder: HashMap<Vec<u8>, u32>,
    decoder: HashMap<u32, Vec<u8>>,
    special_tokens: HashMap<String, u32>,
    special_decoder: HashMap<u32, String>,
    regex: Regex,
}

impl MultiDomainBpe {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let tiktoken_path = dir.join("tokenizer.tiktoken");
        let meta_path = dir.join("tokenizer_meta.json");

        let meta_str = fs::read_to_string(&meta_path)
            .with_context(|| format!("failed to read {}", meta_path.display()))?;
        let meta: TokenizerMeta = serde_json::from_str(&meta_str)?;
        let regex = Regex::new(&meta.pattern)?;

        let content = fs::read_to_string(&tiktoken_path)
            .with_context(|| format!("failed to read {}", tiktoken_path.display()))?;

        let b64 = base64::engine::general_purpose::STANDARD;
        let mut encoder = HashMap::with_capacity(32768);
        let mut decoder = HashMap::with_capacity(32768);

        for line in content.lines() {
            if line.is_empty() {
                continue;
            }
            let mut parts = line.split_whitespace();
            let tok_b64 = parts.next().context("missing token b64")?;
            let rank: u32 = parts.next().context("missing rank")?.parse()?;
            let bytes = b64.decode(tok_b64)?;
            decoder.insert(rank, bytes.clone());
            encoder.insert(bytes, rank);
        }

        let mut special_decoder = HashMap::new();
        for (tok, &id) in &meta.special_tokens {
            special_decoder.insert(id, tok.clone());
        }

        Ok(Self {
            encoder,
            decoder,
            special_tokens: meta.special_tokens,
            special_decoder,
            regex,
        })
    }

    pub fn special_id(&self, name: &str) -> Option<u32> {
        self.special_tokens.get(name).copied()
    }

    fn bpe_encode_piece(&self, piece: &[u8], out: &mut Vec<u32>) {
        if let Some(&id) = self.encoder.get(piece) {
            out.push(id);
            return;
        }
        // Standard tiktoken lowest-rank adjacent byte-pair merge
        let mut parts: Vec<(usize, usize)> = (0..piece.len()).map(|i| (i, i + 1)).collect();
        while parts.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_idx = None;
            for i in 0..(parts.len() - 1) {
                let slice = &piece[parts[i].0..parts[i + 1].1];
                if let Some(&rank) = self.encoder.get(slice) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = Some(i);
                    }
                }
            }
            match best_idx {
                Some(i) => {
                    parts[i].1 = parts[i + 1].1;
                    parts.remove(i + 1);
                }
                None => break,
            }
        }
        for (s, e) in parts {
            if let Some(&id) = self.encoder.get(&piece[s..e]) {
                out.push(id);
            }
        }
    }

    pub fn encode(&self, text: &str, prepend_bos: bool) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        if prepend_bos {
            if let Some(bos) = self.special_id("<|bos|>") {
                ids.push(bos);
            }
        }
        for m in self.regex.find_iter(text) {
            let m = m?;
            self.bpe_encode_piece(m.as_str().as_bytes(), &mut ids);
        }
        Ok(ids)
    }

    pub fn decode_token(&self, id: u32) -> String {
        if let Some(s) = self.special_decoder.get(&id) {
            return s.clone();
        }
        if let Some(bytes) = self.decoder.get(&id) {
            return String::from_utf8_lossy(bytes).into_owned();
        }
        String::new()
    }

    #[allow(dead_code)]
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut raw = Vec::new();
        let mut out = String::new();
        for &id in ids {
            if let Some(s) = self.special_decoder.get(&id) {
                if !raw.is_empty() {
                    out.push_str(&String::from_utf8_lossy(&raw));
                    raw.clear();
                }
                out.push_str(s);
            } else if let Some(bytes) = self.decoder.get(&id) {
                raw.extend_from_slice(bytes);
            }
        }
        if !raw.is_empty() {
            out.push_str(&String::from_utf8_lossy(&raw));
        }
        out
    }
}
