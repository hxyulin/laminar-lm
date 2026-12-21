//! Rust -> WASM (`wasm32-unknown-unknown`) + Laminar WebGPU/WebGL2 LLM inference engine.

pub mod cpu_backend;
pub mod manifest;
pub mod tokenizer;
#[cfg(target_arch = "wasm32")]
pub mod webgl_backend;
pub mod wgpu_backend;

use cpu_backend::CpuBackend;
#[cfg(target_arch = "wasm32")]
use manifest::Manifest;
#[cfg(target_arch = "wasm32")]
use tokenizer::{BpeTokenizer, ChatMessage};
use wgpu_backend::WgpuBackend;

pub enum ActiveBackend {
    Wgpu(WgpuBackend),
    #[cfg(target_arch = "wasm32")]
    WebGl2(webgl_backend::WebGl2Backend),
    Cpu(CpuBackend),
}

pub fn sample_logits(logits: &[f32], temperature: f32, top_k: usize, top_p: f32, seed: u64) -> u32 {
    if temperature <= 1e-5 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as u32;
    }

    let inv_t = 1.0 / temperature;
    let mut pairs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, v * inv_t))
        .collect();

    let k = top_k.clamp(1, pairs.len());
    if k < pairs.len() {
        pairs.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
        pairs.truncate(k);
    }
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

    let max_v = pairs[0].1;
    let mut probs: Vec<(usize, f32)> = Vec::with_capacity(pairs.len());
    let mut sum = 0.0_f32;
    for (idx, v) in pairs {
        let p = (v - max_v).exp();
        sum += p;
        probs.push((idx, p));
    }

    let mut cum = 0.0_f32;
    let mut keep = probs.len();
    for (i, (_, p)) in probs.iter().enumerate() {
        cum += *p / sum;
        if cum >= top_p && i > 0 {
            keep = i + 1;
            break;
        }
    }
    probs.truncate(keep);
    let kept_sum: f32 = probs.iter().map(|(_, p)| *p).sum();

    // Deterministic SplitMix64 draw
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    let u = ((z ^ (z >> 31)) >> 11) as f64 * (1.0 / ((1_u64 << 53) as f64));
    let mut r = (u as f32) * kept_sum;
    for (idx, p) in &probs {
        r -= *p;
        if r <= 0.0 {
            return *idx as u32;
        }
    }
    probs[0].0 as u32
}

#[cfg(target_arch = "wasm32")]
mod wasm_api {
    use super::*;
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen]
    pub struct LaminarWebEngine {
        backend: ActiveBackend,
        tokenizer: BpeTokenizer,
        backend_label: String,
    }

    #[wasm_bindgen]
    impl LaminarWebEngine {
        #[wasm_bindgen]
        pub async fn create(
            manifest_json: &str,
            tokenizer_json: &str,
            shard0: Vec<u8>,
            shard1: Vec<u8>,
            shard2: Vec<u8>,
            shard3: Vec<u8>,
            preferred_backend: &str,
            max_seq: usize,
        ) -> Result<LaminarWebEngine, JsValue> {
            console_error_panic_hook::set_once();

            let manifest: Manifest = serde_json::from_str(manifest_json)
                .map_err(|e| JsValue::from_str(&format!("manifest parse error: {e}")))?;
            let tokenizer = BpeTokenizer::from_json(tokenizer_json)
                .map_err(|e| JsValue::from_str(&e))?;
            let shards = vec![shard0, shard1, shard2, shard3];
            let pref = preferred_backend.trim().to_ascii_lowercase();

            if pref == "auto" || pref == "webgpu" {
                match WgpuBackend::new(manifest.clone(), &shards, max_seq).await {
                    Ok(gpu) => {
                        let label = format!("WebGPU · Laminar WGSL ({})", gpu.adapter_name);
                        return Ok(Self {
                            backend: ActiveBackend::Wgpu(gpu),
                            tokenizer,
                            backend_label: label,
                        });
                    }
                    Err(e) if pref == "webgpu" => {
                        return Err(JsValue::from_str(&format!("WebGPU init failed: {e}")));
                    }
                    Err(e) => {
                        web_sys::console::warn_1(&JsValue::from_str(&format!(
                            "[laminar-web-infer] WebGPU unavailable ({e}), trying WebGL2..."
                        )));
                    }
                }
            }

            if pref == "auto" || pref == "webgl2" {
                match webgl_backend::WebGl2Backend::new(manifest.clone(), &shards, max_seq) {
                    Ok(gl) => {
                        let label = gl.adapter_name.clone();
                        return Ok(Self {
                            backend: ActiveBackend::WebGl2(gl),
                            tokenizer,
                            backend_label: label,
                        });
                    }
                    Err(e) if pref == "webgl2" => {
                        return Err(JsValue::from_str(&format!("WebGL2 init failed: {e}")));
                    }
                    Err(e) => {
                        web_sys::console::warn_1(&JsValue::from_str(&format!(
                            "[laminar-web-infer] WebGL2 unavailable ({e}), falling back to Rust WASM CPU..."
                        )));
                    }
                }
            }

            let cpu = CpuBackend::new(manifest, shards, max_seq)
                .map_err(|e| JsValue::from_str(&e))?;
            Ok(Self {
                backend: ActiveBackend::Cpu(cpu),
                tokenizer,
                backend_label: "Rust WASM CPU (Q4_0 / Q8_0)".to_owned(),
            })
        }

        #[wasm_bindgen]
        pub fn backend_name(&self) -> String {
            self.backend_label.clone()
        }

        #[wasm_bindgen]
        pub fn reset(&mut self) {
            match &mut self.backend {
                ActiveBackend::Wgpu(b) => b.reset(),
                ActiveBackend::WebGl2(b) => b.reset(),
                ActiveBackend::Cpu(b) => b.reset(),
            }
        }

        #[wasm_bindgen]
        pub fn pos(&self) -> usize {
            match &self.backend {
                ActiveBackend::Wgpu(b) => b.pos(),
                ActiveBackend::WebGl2(b) => b.pos(),
                ActiveBackend::Cpu(b) => b.pos(),
            }
        }

        #[wasm_bindgen]
        pub fn encode_chat_prompt(&self, messages_json: &str, max_prompt_len: usize) -> Result<Vec<u32>, JsValue> {
            let msgs: Vec<ChatMessage> = serde_json::from_str(messages_json)
                .map_err(|e| JsValue::from_str(&format!("messages JSON error: {e}")))?;
            Ok(self.tokenizer.encode_chat_prompt(&msgs, max_prompt_len))
        }

        #[wasm_bindgen]
        pub fn decode_tokens(&self, ids: &[u32]) -> String {
            self.tokenizer.decode_tokens(ids)
        }

        #[wasm_bindgen]
        pub fn stop_token_ids(&self) -> Vec<u32> {
            vec![self.tokenizer.turn_end_id, self.tokenizer.eos_id]
        }

        #[wasm_bindgen]
        pub fn rewind_pos(&mut self, n: usize) {
            if let ActiveBackend::Wgpu(b) = &mut self.backend {
                b.rewind_pos(n);
            }
        }

        #[wasm_bindgen]
        pub fn truncate_pos(&mut self, new_pos: usize) {
            match &mut self.backend {
                ActiveBackend::Wgpu(b) => b.truncate_pos(new_pos),
                ActiveBackend::WebGl2(b) => b.truncate_pos(new_pos),
                ActiveBackend::Cpu(b) => b.truncate_pos(new_pos),
            }
        }

        #[wasm_bindgen]
        pub async fn prefill_tokens(&mut self, tok_ids: &[u32]) -> Result<(), JsValue> {
            match &mut self.backend {
                ActiveBackend::Wgpu(b) => {
                    b.prefill_batch(tok_ids)
                        .map_err(|e| JsValue::from_str(&e))?;
                }
                ActiveBackend::WebGl2(b) => {
                    for &tok in tok_ids {
                        b.forward(tok, false)
                            .map_err(|e| JsValue::from_str(&e))?;
                    }
                }
                ActiveBackend::Cpu(b) => {
                    for &tok in tok_ids {
                        b.forward(tok, false)
                            .map_err(|e| JsValue::from_str(&e))?;
                    }
                }
            }
            Ok(())
        }

        #[wasm_bindgen]
        pub async fn prefill_token(&mut self, tok_id: u32) -> Result<(), JsValue> {
            self.prefill_tokens(&[tok_id]).await
        }

        #[wasm_bindgen]
        pub async fn bench_breakdown(&mut self) -> Result<String, JsValue> {
            fn now_ms() -> f64 {
                js_sys::Date::now()
            }
            match &mut self.backend {
                ActiveBackend::Wgpu(b) => {
                    let (empty_ms, msg) = b
                        .bench_breakdown(now_ms)
                        .await
                        .map_err(|e| JsValue::from_str(&e))?;
                    Ok(format!("{empty_ms:.1}|{msg}"))
                }
                _ => Ok("0.0|diag only available on WebGPU backend".to_owned()),
            }
        }

        #[wasm_bindgen]
        pub async fn step_greedy_chunk(
            &mut self,
            first_tok: u32,
            n_steps: usize,
        ) -> Result<Vec<u32>, JsValue> {
            match &mut self.backend {
                ActiveBackend::Wgpu(b) => b
                    .forward_greedy_chunk(first_tok, n_steps)
                    .await
                    .map_err(|e| JsValue::from_str(&e)),
                _ => {
                    let t = self.step_sample(first_tok, 0.0, 1, 1.0, 0).await?;
                    Ok(vec![t])
                }
            }
        }

        #[wasm_bindgen]
        pub async fn step_sample(
            &mut self,
            tok_id: u32,
            temperature: f32,
            top_k: usize,
            top_p: f32,
            seed: u64,
        ) -> Result<u32, JsValue> {
            let next_id = match &mut self.backend {
                ActiveBackend::Wgpu(b) => {
                    if temperature <= 1e-5 {
                        b.forward_greedy(tok_id)
                            .await
                            .map_err(|e| JsValue::from_str(&e))?
                    } else {
                        let logits = b
                            .forward(tok_id, true)
                            .await
                            .map_err(|e| JsValue::from_str(&e))?;
                        sample_logits(&logits, temperature, top_k, top_p, seed)
                    }
                }
                ActiveBackend::WebGl2(b) => {
                    let logits = b
                        .forward(tok_id, true)
                        .map_err(|e| JsValue::from_str(&e))?;
                    sample_logits(logits, temperature, top_k, top_p, seed)
                }
                ActiveBackend::Cpu(b) => {
                    let logits = b
                        .forward(tok_id, true)
                        .map_err(|e| JsValue::from_str(&e))?;
                    sample_logits(logits, temperature, top_k, top_p, seed)
                }
            };
            Ok(next_id)
        }
    }
}
