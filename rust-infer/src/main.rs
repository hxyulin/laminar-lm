mod model;
mod tokenizer;

use anyhow::{Context, Result};
use candle_core::{DType, Device};
use candle_nn::VarBuilder;
use clap::Parser;
use model::{CheckpointConfig, GptModel};
use rand::distributions::WeightedIndex;
use rand::prelude::*;
use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;
use std::time::Instant;
use tokenizer::MultiDomainBpe;

#[derive(Parser, Debug)]
#[command(author, version, about = "Native Rust Candle inference engine for Autoresearch Lab v2")]
struct Args {
    /// Checkpoint directory containing config.json, model.safetensors, tokenizer.tiktoken
    #[arg(long, default_value = "../runs/v6_fused_relu2_gqa")]
    ckpt: PathBuf,

    /// Prompt string to complete
    #[arg(long, default_value = "The history of scientific computing began when")]
    prompt: String,

    /// Maximum new tokens to generate
    #[arg(long, default_value_t = 128)]
    max_tokens: usize,

    /// Sampling temperature (0.0 = greedy argmax)
    #[arg(long, default_value_t = 0.7)]
    temperature: f32,

    /// Top-K truncation (0 = disabled)
    #[arg(long, default_value_t = 40)]
    top_k: usize,

    /// Random seed
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Compute dtype: f16, bf16, or f32
    #[arg(long, default_value = "f16")]
    dtype: String,

    /// Force CPU execution even if Metal is enabled
    #[arg(long, default_value_t = false)]
    cpu: bool,

    /// Run an interactive REPL loop (resets KV-cache per prompt)
    #[arg(long, default_value_t = false)]
    interactive: bool,
}

fn pick_device(force_cpu: bool) -> Result<Device> {
    if !force_cpu {
        #[cfg(feature = "metal")]
        {
            if let Ok(dev) = Device::new_metal(0) {
                return Ok(dev);
            }
        }
    }
    Ok(Device::Cpu)
}

fn sample_token(logits: &[f32], temperature: f32, top_k: usize, rng: &mut StdRng) -> u32 {
    if temperature <= 0.0 {
        return logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
    }

    let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    if top_k > 0 && top_k < indexed.len() {
        indexed.select_nth_unstable_by(top_k - 1, |a, b| b.1.total_cmp(&a.1));
        indexed.truncate(top_k);
    }
    let max_l = indexed
        .iter()
        .map(|x| x.1)
        .fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f32> = indexed
        .iter()
        .map(|&(_, l)| ((l - max_l) / temperature).exp())
        .collect();
    let dist = WeightedIndex::new(&weights).expect("valid softmax weights");
    indexed[dist.sample(rng)].0 as u32
}

fn main() -> Result<()> {
    let args = Args::parse();
    let device = pick_device(args.cpu)?;
    let dtype = match args.dtype.as_str() {
        "f16" if !matches!(device, Device::Cpu) => DType::F16,
        "bf16" if !matches!(device, Device::Cpu) => DType::BF16,
        _ => DType::F32,
    };

    let t_load = Instant::now();
    let cfg_path = args.ckpt.join("config.json");
    let ckpt_cfg: CheckpointConfig = serde_json::from_str(
        &fs::read_to_string(&cfg_path)
            .with_context(|| format!("failed to read {}", cfg_path.display()))?,
    )?;
    let tok = MultiDomainBpe::from_dir(&args.ckpt)?;
    let weights_path = args.ckpt.join("model.safetensors");
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[weights_path], dtype, &device)? };
    let mut model = GptModel::load(ckpt_cfg.model, vb, &device, dtype)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

    eprintln!(
        "[autoresearch-infer] device={:?} dtype={:?} layers={} embd={} heads={}/{} load={:.1}ms",
        device,
        dtype,
        model.cfg.n_layer,
        model.cfg.n_embd,
        model.cfg.n_head,
        model.cfg.n_kv_head,
        load_ms
    );

    let bos_id = tok.special_id("<|bos|>").unwrap_or(u32::MAX);
    let eos_id = tok.special_id("<|eos|>").unwrap_or(u32::MAX);
    let mut rng = StdRng::seed_from_u64(args.seed);

    let run_once = |model: &mut GptModel, prompt: &str, rng: &mut StdRng| -> Result<()> {
        model.reset_cache();
        let prompt_ids = tok.encode(prompt, true)?;
        print!("{}", prompt);
        io::stdout().flush()?;

        // 1. Prefill entire prompt in one parallel pass
        let t_prefill = Instant::now();
        let mut logits = model.forward_last_logits(&prompt_ids, 0, &device)?;
        let prefill_s = t_prefill.elapsed().as_secs_f64();

        let mut pos = prompt_ids.len();
        let mut generated = 0usize;
        let t_decode = Instant::now();

        // 2. O(1) KV-cached autoregressive token decoding
        for _ in 0..args.max_tokens {
            let logits_vec: Vec<f32> = logits.to_vec1()?;
            let next_id = sample_token(&logits_vec, args.temperature, args.top_k, rng);
            if next_id == eos_id || next_id == bos_id {
                break;
            }
            print!("{}", tok.decode_token(next_id));
            io::stdout().flush()?;
            generated += 1;

            if pos >= model.cfg.seq_len {
                break;
            }
            logits = model.forward_last_logits(&[next_id], pos, &device)?;
            pos += 1;
        }
        let decode_s = t_decode.elapsed().as_secs_f64();
        println!();
        eprintln!(
            "[bench] prefill={} tok ({:.1} ms, {:.1} tok/s) | decode={} tok ({:.1} ms, {:.1} tok/s)",
            prompt_ids.len(),
            prefill_s * 1e3,
            (prompt_ids.len() as f64) / prefill_s.max(1e-6),
            generated,
            decode_s * 1e3,
            (generated as f64) / decode_s.max(1e-6),
        );
        Ok(())
    };

    if args.interactive {
        let mut line = String::new();
        loop {
            eprint!("\nprompt> ");
            io::stderr().flush()?;
            line.clear();
            if io::stdin().read_line(&mut line)? == 0 {
                break;
            }
            let prompt = line.trim_end();
            if prompt.is_empty() || prompt == "/quit" {
                break;
            }
            run_once(&mut model, prompt, &mut rng)?;
        }
    } else {
        run_once(&mut model, &args.prompt, &mut rng)?;
    }
    Ok(())
}
