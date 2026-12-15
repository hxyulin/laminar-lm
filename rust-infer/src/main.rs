mod model;
mod tokenizer;

use anyhow::{Context, Result};
use candle_core::{DType, Device};
use candle_nn::VarBuilder;
use clap::Parser;
use model::{CheckpointConfig, GptModel};
use rand::distributions::WeightedIndex;
use rand::prelude::*;
use serde::Deserialize;
use std::fs;
use std::io::{self, BufRead, Write};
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

    /// Format prompt using multi-turn chat tokens (<|system|>, <|user|>, <|assistant|>, <|turn_end|>)
    #[arg(long, default_value_t = false)]
    chat: bool,

    /// Optional system prompt when --chat is enabled
    #[arg(long, default_value = "")]
    system: String,

    /// Run a persistent NDJSON streaming server on stdin/stdout (for web UI backends)
    #[arg(long, default_value_t = false)]
    serve_stdio: bool,
}

#[derive(Debug, Deserialize)]
struct ServeReq {
    cmd: String,
    #[serde(default)]
    message: String,
    #[serde(default)]
    system: String,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    max_tokens: Option<usize>,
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
    let system_id = tok.special_id("<|system|>").unwrap_or(u32::MAX);
    let user_id = tok.special_id("<|user|>").unwrap_or(u32::MAX);
    let assistant_id = tok.special_id("<|assistant|>").unwrap_or(u32::MAX);
    let turn_end_id = tok.special_id("<|turn_end|>").unwrap_or(u32::MAX);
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

    // Persistent multi-turn KV-cached chat step (exact match with sft.py chat template)
    let mut chat_pos: usize = 0;
    let run_chat_turn = |model: &mut GptModel, chat_pos: &mut usize, user_msg: &str, rng: &mut StdRng| -> Result<()> {
        let mut turn_ids: Vec<u32> = Vec::new();
        if *chat_pos == 0 {
            if bos_id != u32::MAX {
                turn_ids.push(bos_id);
            }
            if !args.system.trim().is_empty() && system_id != u32::MAX && turn_end_id != u32::MAX {
                turn_ids.push(system_id);
                turn_ids.extend(tok.encode(args.system.trim(), false)?);
                turn_ids.push(turn_end_id);
            }
        }
        if user_id != u32::MAX {
            turn_ids.push(user_id);
        }
        turn_ids.extend(tok.encode(user_msg.trim(), false)?);
        if turn_end_id != u32::MAX {
            turn_ids.push(turn_end_id);
        }
        if assistant_id != u32::MAX {
            turn_ids.push(assistant_id);
        }

        if *chat_pos + turn_ids.len() >= model.cfg.seq_len {
            eprintln!("[chat] context full; resetting KV-cache");
            model.reset_cache();
            *chat_pos = 0;
            if bos_id != u32::MAX && turn_ids.first().copied() != Some(bos_id) {
                turn_ids.insert(0, bos_id);
            }
        }

        let t_prefill = Instant::now();
        let mut logits = model.forward_last_logits(&turn_ids, *chat_pos, &device)?;
        let prefill_s = t_prefill.elapsed().as_secs_f64();
        *chat_pos += turn_ids.len();

        let mut generated = 0usize;
        let t_decode = Instant::now();
        for _ in 0..args.max_tokens {
            let logits_vec: Vec<f32> = logits.to_vec1()?;
            let next_id = sample_token(&logits_vec, args.temperature, args.top_k, rng);
            if next_id == turn_end_id || next_id == eos_id || next_id == bos_id {
                // Feed <|turn_end|> into KV-cache so next turn continues cleanly
                if turn_end_id != u32::MAX && *chat_pos < model.cfg.seq_len {
                    let _ = model.forward_last_logits(&[turn_end_id], *chat_pos, &device)?;
                    *chat_pos += 1;
                }
                break;
            }
            print!("{}", tok.decode_token(next_id));
            io::stdout().flush()?;
            generated += 1;
            if *chat_pos >= model.cfg.seq_len {
                break;
            }
            logits = model.forward_last_logits(&[next_id], *chat_pos, &device)?;
            *chat_pos += 1;
        }
        let decode_s = t_decode.elapsed().as_secs_f64();
        println!();
        eprintln!(
            "[chat] prefill={} tok ({:.1} ms, {:.1} tok/s) | decode={} tok ({:.1} ms, {:.1} tok/s) | ctx={}/{}",
            turn_ids.len(),
            prefill_s * 1e3,
            (turn_ids.len() as f64) / prefill_s.max(1e-6),
            generated,
            decode_s * 1e3,
            (generated as f64) / decode_s.max(1e-6),
            *chat_pos,
            model.cfg.seq_len,
        );
        Ok(())
    };

    if args.serve_stdio {
        let ready = serde_json::json!({
            "type": "ready",
            "device": format!("{:?}", device),
            "dtype": format!("{:?}", dtype),
            "n_layer": model.cfg.n_layer,
            "n_embd": model.cfg.n_embd,
            "n_head": model.cfg.n_head,
            "n_kv_head": model.cfg.n_kv_head,
            "seq_len": model.cfg.seq_len,
            "load_ms": (load_ms * 10.0).round() / 10.0,
        });
        println!("{}", ready);
        io::stdout().flush()?;

        let stdin = io::stdin();
        for line in stdin.lock().lines() {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let req: ServeReq = match serde_json::from_str(trimmed) {
                Ok(r) => r,
                Err(e) => {
                    println!("{}", serde_json::json!({"type": "error", "message": e.to_string()}));
                    io::stdout().flush()?;
                    continue;
                }
            };
            if req.cmd == "reset" {
                model.reset_cache();
                chat_pos = 0;
                println!("{}", serde_json::json!({"type": "reset", "ok": true, "ctx_pos": 0, "ctx_max": model.cfg.seq_len}));
                io::stdout().flush()?;
                continue;
            }
            if req.cmd == "chat" {
                let temp = req.temperature.unwrap_or(args.temperature);
                let top_k = req.top_k.unwrap_or(args.top_k);
                let max_tok = req.max_tokens.unwrap_or(args.max_tokens);
                let sys = if req.system.trim().is_empty() {
                    args.system.trim()
                } else {
                    req.system.trim()
                };

                let mut turn_ids: Vec<u32> = Vec::new();
                if chat_pos == 0 {
                    if bos_id != u32::MAX {
                        turn_ids.push(bos_id);
                    }
                    if !sys.is_empty() && system_id != u32::MAX && turn_end_id != u32::MAX {
                        turn_ids.push(system_id);
                        turn_ids.extend(tok.encode(sys, false)?);
                        turn_ids.push(turn_end_id);
                    }
                }
                if user_id != u32::MAX {
                    turn_ids.push(user_id);
                }
                turn_ids.extend(tok.encode(req.message.trim(), false)?);
                if turn_end_id != u32::MAX {
                    turn_ids.push(turn_end_id);
                }
                if assistant_id != u32::MAX {
                    turn_ids.push(assistant_id);
                }

                let mut ctx_reset = false;
                if chat_pos + turn_ids.len() + 4 >= model.cfg.seq_len {
                    model.reset_cache();
                    chat_pos = 0;
                    ctx_reset = true;
                    turn_ids.clear();
                    if bos_id != u32::MAX {
                        turn_ids.push(bos_id);
                    }
                    if !sys.is_empty() && system_id != u32::MAX && turn_end_id != u32::MAX {
                        turn_ids.push(system_id);
                        turn_ids.extend(tok.encode(sys, false)?);
                        turn_ids.push(turn_end_id);
                    }
                    if user_id != u32::MAX {
                        turn_ids.push(user_id);
                    }
                    turn_ids.extend(tok.encode(req.message.trim(), false)?);
                    if turn_end_id != u32::MAX {
                        turn_ids.push(turn_end_id);
                    }
                    if assistant_id != u32::MAX {
                        turn_ids.push(assistant_id);
                    }
                    if turn_ids.len() >= model.cfg.seq_len {
                        turn_ids.truncate(model.cfg.seq_len - 1);
                    }
                }

                let t_prefill = Instant::now();
                let mut logits = model.forward_last_logits(&turn_ids, chat_pos, &device)?;
                let prefill_s = t_prefill.elapsed().as_secs_f64();
                chat_pos += turn_ids.len();

                let mut generated = 0usize;
                let t_decode = Instant::now();
                for _ in 0..max_tok {
                    let logits_vec: Vec<f32> = logits.to_vec1()?;
                    let next_id = sample_token(&logits_vec, temp, top_k, &mut rng);
                    if next_id == turn_end_id || next_id == eos_id || next_id == bos_id {
                        if turn_end_id != u32::MAX && chat_pos < model.cfg.seq_len {
                            let _ = model.forward_last_logits(&[turn_end_id], chat_pos, &device)?;
                            chat_pos += 1;
                        }
                        break;
                    }
                    let piece = tok.decode_token(next_id);
                    println!("{}", serde_json::json!({"type": "token", "text": piece}));
                    io::stdout().flush()?;
                    generated += 1;
                    if chat_pos >= model.cfg.seq_len {
                        break;
                    }
                    logits = model.forward_last_logits(&[next_id], chat_pos, &device)?;
                    chat_pos += 1;
                }
                let decode_s = t_decode.elapsed().as_secs_f64();
                let tok_per_s = (generated as f64) / decode_s.max(1e-6);
                println!(
                    "{}",
                    serde_json::json!({
                        "type": "done",
                        "prefill_tok": turn_ids.len(),
                        "prefill_ms": (prefill_s * 1e4).round() / 10.0,
                        "decode_tok": generated,
                        "decode_ms": (decode_s * 1e4).round() / 10.0,
                        "tok_per_s": (tok_per_s * 10.0).round() / 10.0,
                        "ctx_pos": chat_pos,
                        "ctx_max": model.cfg.seq_len,
                        "ctx_reset": ctx_reset,
                    })
                );
                io::stdout().flush()?;
            }
        }
        return Ok(());
    }

    if args.chat && args.interactive {
        eprintln!("[chat] multi-turn Metal REPL ready (type /reset to clear context, /quit to exit)");
        let mut line = String::new();
        loop {
            eprint!("\nuser> ");
            io::stderr().flush()?;
            line.clear();
            if io::stdin().read_line(&mut line)? == 0 {
                break;
            }
            let msg = line.trim();
            if msg.is_empty() || msg == "/quit" {
                break;
            }
            if msg == "/reset" {
                model.reset_cache();
                chat_pos = 0;
                eprintln!("[chat] context cleared");
                continue;
            }
            eprint!("assistant> ");
            io::stderr().flush()?;
            run_chat_turn(&mut model, &mut chat_pos, msg, &mut rng)?;
        }
    } else if args.chat {
        run_chat_turn(&mut model, &mut chat_pos, &args.prompt, &mut rng)?;
    } else if args.interactive {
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
