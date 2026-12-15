use anyhow::Result;
use candle_core::{DType, Device, IndexOp, Tensor, D};
use candle_nn::{embedding, linear_no_bias, ops, Embedding, Linear, Module, VarBuilder};
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub seq_len: usize,
    pub n_layer: usize,
    pub n_head: usize,
    #[serde(default = "default_n_kv_head")]
    pub n_kv_head: usize,
    #[serde(default = "default_attn_type")]
    pub attn_type: String,
    pub n_embd: usize,
    #[serde(default = "default_mlp_ratio")]
    pub mlp_ratio: usize,
    #[serde(default = "default_true")]
    pub tie_weights: bool,
    #[serde(default = "default_true")]
    pub use_rope: bool,
    #[serde(default = "default_rope_base")]
    pub rope_base: f64,
    #[serde(default = "default_true")]
    pub use_qk_norm: bool,
    #[serde(default = "default_mlp_act")]
    pub mlp_act: String,
    #[serde(default = "default_true")]
    pub use_attn_gate: bool,
    #[serde(default)]
    pub use_branch_scale: bool,
    #[serde(default)]
    pub use_value_residual: bool,
    #[serde(default)]
    pub use_x0_skip: bool,
    #[serde(default)]
    pub use_logit_scale: bool,
}

fn default_n_kv_head() -> usize { 4 }
fn default_attn_type() -> String { "gqa".to_string() }
fn default_mlp_ratio() -> usize { 4 }
fn default_true() -> bool { true }
fn default_rope_base() -> f64 { 100000.0 }
fn default_mlp_act() -> String { "relu2".to_string() }

#[derive(Debug, Deserialize)]
pub struct CheckpointConfig {
    pub model: ModelConfig,
}

/// Parameterless RMSNorm matching PyTorch F.rms_norm(x, (D,), eps=1e-6).
fn rms_norm(x: &Tensor, eps: f64) -> candle_core::Result<Tensor> {
    let dtype = x.dtype();
    let x_f32 = x.to_dtype(DType::F32)?;
    let mean_sq = x_f32.sqr()?.mean_keepdim(D::Minus1)?;
    let inv_rms = (mean_sq + eps)?.sqrt()?.recip()?;
    x_f32.broadcast_mul(&inv_rms)?.to_dtype(dtype)
}

/// Half-split GPT-NeoX RoPE matching model.py::apply_rope on (B, n_head, T, head_dim).
fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> candle_core::Result<Tensor> {
    let head_dim = x.dim(D::Minus1)?;
    let half = head_dim / 2;
    let x1 = x.narrow(D::Minus1, 0, half)?;
    let x2 = x.narrow(D::Minus1, half, half)?;
    let y1 = (x1.broadcast_mul(cos)? - x2.broadcast_mul(sin)?)?;
    let y2 = (x1.broadcast_mul(sin)? + x2.broadcast_mul(cos)?)?;
    Tensor::cat(&[&y1, &y2], D::Minus1)
}

/// Expand GQA KV heads (B, n_kv_head, T, D) -> (B, n_head, T, D).
fn repeat_kv(x: &Tensor, n_rep: usize) -> candle_core::Result<Tensor> {
    if n_rep == 1 {
        return Ok(x.clone());
    }
    let (b, n_kv, t, d) = x.dims4()?;
    x.unsqueeze(2)?
        .expand((b, n_kv, n_rep, t, d))?
        .reshape((b, n_kv * n_rep, t, d))
}

struct CausalSelfAttention {
    c_attn: Linear,
    c_gate: Option<Linear>,
    c_proj: Linear,
    v_lam: Option<Tensor>,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    kv_dim: usize,
    use_qk_norm: bool,
    kv_cache: Option<(Tensor, Tensor)>,
}

impl CausalSelfAttention {
    fn load(cfg: &ModelConfig, layer_idx: usize, vb: VarBuilder) -> Result<Self> {
        let head_dim = cfg.n_embd / cfg.n_head;
        let n_kv_head = if cfg.attn_type == "gqa" {
            cfg.n_kv_head
        } else {
            cfg.n_head
        };
        let kv_dim = n_kv_head * head_dim;
        let c_attn = linear_no_bias(cfg.n_embd, cfg.n_embd + 2 * kv_dim, vb.pp("c_attn"))?;
        let c_gate = if cfg.use_attn_gate {
            Some(linear_no_bias(cfg.n_embd, cfg.n_head, vb.pp("c_gate"))?)
        } else {
            None
        };
        let c_proj = linear_no_bias(cfg.n_embd, cfg.n_embd, vb.pp("c_proj"))?;
        let v_lam = if cfg.use_value_residual && layer_idx > 0 {
            let logit = vb.get((n_kv_head,), "v_lambda_logit")?;
            let lam = ops::sigmoid(&logit)?.reshape((1, n_kv_head, 1, 1))?;
            Some(lam)
        } else {
            None
        };
        Ok(Self {
            c_attn,
            c_gate,
            c_proj,
            v_lam,
            n_head: cfg.n_head,
            n_kv_head,
            head_dim,
            kv_dim,
            use_qk_norm: cfg.use_qk_norm,
            kv_cache: None,
        })
    }

    fn reset_cache(&mut self) {
        self.kv_cache = None;
    }

    fn forward(
        &mut self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        v0: Option<&Tensor>,
        return_v: bool,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let (b, t, c) = x.dims3()?;
        let qkv = self.c_attn.forward(x)?;
        let q = qkv.narrow(2, 0, c)?;
        let k = qkv.narrow(2, c, self.kv_dim)?;
        let v = qkv.narrow(2, c + self.kv_dim, self.kv_dim)?;

        // (B, n_head, T, head_dim)
        let mut q = q.reshape((b, t, self.n_head, self.head_dim))?.transpose(1, 2)?.contiguous()?;
        let mut k = k.reshape((b, t, self.n_kv_head, self.head_dim))?.transpose(1, 2)?.contiguous()?;
        let mut v = v.reshape((b, t, self.n_kv_head, self.head_dim))?.transpose(1, 2)?.contiguous()?;

        q = apply_rope(&q, cos, sin)?;
        k = apply_rope(&k, cos, sin)?;

        if self.use_qk_norm {
            q = rms_norm(&q, 1e-6)?;
            k = rms_norm(&k, 1e-6)?;
        }

        // Value Residual: save raw V on layer 0, or mix with layer-0 V before KV-cache append
        let v_raw = if return_v { Some(v.clone()) } else { None };
        if let (Some(v_lam), Some(v0_t)) = (&self.v_lam, v0) {
            let one_minus = (1.0 - v_lam)?;
            v = (v.broadcast_mul(&one_minus)? + v0_t.broadcast_mul(v_lam)?)?;
        }

        // Incremental KV-cache append
        if let Some((prev_k, prev_v)) = &self.kv_cache {
            k = Tensor::cat(&[prev_k, &k], 2)?;
            v = Tensor::cat(&[prev_v, &v], 2)?;
        }
        self.kv_cache = Some((k.clone(), v.clone()));

        let n_rep = self.n_head / self.n_kv_head;
        let k_exp = repeat_kv(&k, n_rep)?.contiguous()?;
        let v_exp = repeat_kv(&v, n_rep)?.contiguous()?;

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let mut att = (q.matmul(&k_exp.transpose(2, 3)?)? * scale)?;

        // Apply causal mask only when prefilling multiple tokens (T > 1)
        if t > 1 {
            let total_t = k_exp.dim(2)?;
            let past_t = total_t - t;
            let mut mask_vec = vec![0.0f32; t * total_t];
            for i in 0..t {
                for j in (past_t + i + 1)..total_t {
                    mask_vec[i * total_t + j] = f32::NEG_INFINITY;
                }
            }
            let mask = Tensor::from_vec(mask_vec, (1, 1, t, total_t), x.device())?
                .to_dtype(att.dtype())?;
            att = att.broadcast_add(&mask)?;
        }

        let probs = ops::softmax_last_dim(&att)?;
        // (B, n_head, T, head_dim) -> (B, T, n_head, head_dim)
        let mut y = probs.matmul(&v_exp)?.transpose(1, 2)?;

        if let Some(c_gate) = &self.c_gate {
            let gate = (ops::sigmoid(&c_gate.forward(x)?)? * 2.0)?.unsqueeze(D::Minus1)?;
            y = y.broadcast_mul(&gate)?;
        }

        let y = y.contiguous()?.reshape((b, t, c))?;
        Ok((self.c_proj.forward(&y)?, v_raw))
    }
}

struct Mlp {
    c_fc: Linear,
    c_proj: Linear,
    is_relu2: bool,
}

impl Mlp {
    fn load(cfg: &ModelConfig, vb: VarBuilder) -> Result<Self> {
        let hidden = cfg.mlp_ratio * cfg.n_embd;
        let c_fc = linear_no_bias(cfg.n_embd, hidden, vb.pp("c_fc"))?;
        let c_proj = linear_no_bias(hidden, cfg.n_embd, vb.pp("c_proj"))?;
        Ok(Self {
            c_fc,
            c_proj,
            is_relu2: cfg.mlp_act == "relu2",
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.c_fc.forward(x)?;
        let h = if self.is_relu2 {
            h.relu()?.sqr()?
        } else {
            h.gelu()?
        };
        Ok(self.c_proj.forward(&h)?)
    }
}

struct Block {
    attn: CausalSelfAttention,
    mlp: Mlp,
    alpha_attn: Option<f64>,
    alpha_mlp: Option<f64>,
    x0_lambda_r: Option<f64>,
    x0_lambda_0: Option<f64>,
}

fn load_scalar_f64(vb: &VarBuilder, name: &str) -> Result<f64> {
    let t = vb.get((), name)?.to_dtype(DType::F32)?;
    Ok(t.to_scalar::<f32>()? as f64)
}

impl Block {
    fn load(cfg: &ModelConfig, layer_idx: usize, vb: VarBuilder) -> Result<Self> {
        let (alpha_attn, alpha_mlp) = if cfg.use_branch_scale {
            (
                Some(load_scalar_f64(&vb, "alpha_attn")?),
                Some(load_scalar_f64(&vb, "alpha_mlp")?),
            )
        } else {
            (None, None)
        };
        let (x0_lambda_r, x0_lambda_0) = if cfg.use_x0_skip && layer_idx > 0 {
            (
                Some(load_scalar_f64(&vb, "x0_lambda_r")?),
                Some(load_scalar_f64(&vb, "x0_lambda_0")?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            attn: CausalSelfAttention::load(cfg, layer_idx, vb.pp("attn"))?,
            mlp: Mlp::load(cfg, vb.pp("mlp"))?,
            alpha_attn,
            alpha_mlp,
            x0_lambda_r,
            x0_lambda_0,
        })
    }

    fn reset_cache(&mut self) {
        self.attn.reset_cache();
    }

    fn forward(
        &mut self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        x0: Option<&Tensor>,
        v0: Option<&Tensor>,
        return_v: bool,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let x = match (self.x0_lambda_r, self.x0_lambda_0, x0) {
            (Some(lr), Some(l0), Some(x0_t)) => ((x * lr)? + (x0_t * l0)?)?,
            _ => x.clone(),
        };
        let (h_attn, v_out) = self.attn.forward(&rms_norm(&x, 1e-6)?, cos, sin, v0, return_v)?;
        let x = match self.alpha_attn {
            Some(a) => (x + (h_attn * a)?)?,
            None => (x + h_attn)?,
        };
        let h_mlp = self.mlp.forward(&rms_norm(&x, 1e-6)?)?;
        let x = match self.alpha_mlp {
            Some(a) => (x + (h_mlp * a)?)?,
            None => (x + h_mlp)?,
        };
        Ok((x, v_out))
    }
}

pub struct GptModel {
    pub cfg: ModelConfig,
    wte: Embedding,
    lm_head_weight: Tensor,
    logit_scale: Option<f64>,
    blocks: Vec<Block>,
    rope_cos: Tensor,
    rope_sin: Tensor,
}

impl GptModel {
    pub fn load(cfg: ModelConfig, vb: VarBuilder, device: &Device, dtype: DType) -> Result<Self> {
        let wte = embedding(cfg.vocab_size, cfg.n_embd, vb.pp("wte"))?;
        let lm_head_weight = if cfg.tie_weights {
            wte.embeddings().clone()
        } else {
            vb.pp("lm_head").get((cfg.vocab_size, cfg.n_embd), "weight")?
        };
        let logit_scale = if cfg.use_logit_scale {
            Some(load_scalar_f64(&vb, "logit_scale")?)
        } else {
            None
        };

        let mut blocks = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            blocks.push(Block::load(&cfg, i, vb.pp(format!("blocks.{i}")))?);
        }

        let head_dim = cfg.n_embd / cfg.n_head;
        let half = head_dim / 2;
        let mut cos_v = Vec::with_capacity(cfg.seq_len * half);
        let mut sin_v = Vec::with_capacity(cfg.seq_len * half);
        for pos in 0..cfg.seq_len {
            for i in 0..half {
                let inv_freq = 1.0 / cfg.rope_base.powf((2 * i) as f64 / head_dim as f64);
                let angle = (pos as f64) * inv_freq;
                cos_v.push(angle.cos() as f32);
                sin_v.push(angle.sin() as f32);
            }
        }
        // Shape (1, 1, seq_len, half) for direct broadcast against (B, n_head, T, half)
        let rope_cos = Tensor::from_vec(cos_v, (1, 1, cfg.seq_len, half), device)?.to_dtype(dtype)?;
        let rope_sin = Tensor::from_vec(sin_v, (1, 1, cfg.seq_len, half), device)?.to_dtype(dtype)?;

        Ok(Self {
            cfg,
            wte,
            lm_head_weight,
            logit_scale,
            blocks,
            rope_cos,
            rope_sin,
        })
    }

    pub fn reset_cache(&mut self) {
        for blk in &mut self.blocks {
            blk.reset_cache();
        }
    }

    /// Run forward pass for `tokens` starting at KV-cache position `pos_offset`.
    /// Returns logits for the LAST token: shape (vocab_size,) in F32.
    pub fn forward_last_logits(&mut self, tokens: &[u32], pos_offset: usize, device: &Device) -> Result<Tensor> {
        let t = tokens.len();
        let idx = Tensor::new(tokens, device)?.unsqueeze(0)?;
        let mut x = self.wte.forward(&idx)?;
        let x0 = if self.cfg.use_x0_skip { Some(x.clone()) } else { None };
        let mut v0: Option<Tensor> = None;
        let cos = self.rope_cos.narrow(2, pos_offset, t)?;
        let sin = self.rope_sin.narrow(2, pos_offset, t)?;

        for (i, blk) in self.blocks.iter_mut().enumerate() {
            let return_v = self.cfg.use_value_residual && i == 0;
            let (next_x, v_out) = blk.forward(&x, &cos, &sin, x0.as_ref(), v0.as_ref(), return_v)?;
            x = next_x;
            if return_v {
                v0 = v_out;
            }
        }
        let last = rms_norm(&x.i((0, t - 1))?, 1e-6)?.unsqueeze(0)?; // (1, D)
        let mut logits = last.matmul(&self.lm_head_weight.t()?)?.squeeze(0)?.to_dtype(DType::F32)?;
        if let Some(scale) = self.logit_scale {
            logits = (logits * scale)?;
        }
        Ok(logits)
    }
}
