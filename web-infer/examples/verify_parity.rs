//! Live native `wgpu` + CPU parity and tool-calling verification against PyTorch Q4_0 reference.

use std::path::Path;
use std::time::Instant;

use laminar_web_infer::{
    cpu_backend::CpuBackend,
    manifest::Manifest,
    sample_logits,
    tokenizer::{BpeTokenizer, ChatMessage},
    wgpu_backend::WgpuBackend,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct ParityCase {
    prompt_ids: Vec<u32>,
    top10_ids: Vec<u32>,
    top10_logits: Vec<f32>,
}

#[derive(Deserialize)]
struct ParityRef {
    short_hello: ParityCase,
}

fn main() {
    let dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/tmp/laminar_webgpu_verify".to_owned());
    let base = Path::new(&dir);

    let manifest_str = std::fs::read_to_string(base.join("manifest.json")).expect("manifest.json");
    let tok_str = std::fs::read_to_string(base.join("tokenizer.json")).expect("tokenizer.json");
    let ref_str = std::fs::read_to_string(base.join("parity_ref.json")).expect("parity_ref.json");

    let manifest: Manifest = serde_json::from_str(&manifest_str).expect("parse manifest");
    let tok = BpeTokenizer::from_json(&tok_str).expect("parse tokenizer");
    let pref: ParityRef = serde_json::from_str(&ref_str).expect("parse parity_ref");

    let shards: Vec<Vec<u8>> = (0..4)
        .map(|i| std::fs::read(base.join(format!("shard_{i}.bin"))).expect("read shard"))
        .collect();

    // 1. Verify BPE tokenizer matches Python tiktoken on `short_hello`
    let encoded = tok.encode_chat_prompt(
        &[ChatMessage {
            role: "user".to_owned(),
            content: "Hello".to_owned(),
        }],
        1536,
    );
    assert_eq!(
        encoded, pref.short_hello.prompt_ids,
        "Rust BPE tokenizer mismatch vs Python tiktoken!"
    );
    println!("[PASS] Rust BPE tokenizer bit-exact match on short_hello ({} tokens)", encoded.len());

    // 2. Verify CpuBackend logits vs PyTorch Q4_0 reference
    let mut cpu = CpuBackend::new(manifest.clone(), shards.clone(), 1024).expect("cpu init");
    let mut cpu_logits = Vec::new();
    for (idx, &tid) in pref.short_hello.prompt_ids.iter().enumerate() {
        let last = idx + 1 == pref.short_hello.prompt_ids.len();
        let out = cpu.forward(tid, last).expect("cpu forward");
        if last {
            cpu_logits = out.to_vec();
        }
    }
    let mut max_cpu_err = 0.0_f32;
    for (&id, &ref_v) in pref.short_hello.top10_ids.iter().zip(&pref.short_hello.top10_logits) {
        max_cpu_err = max_cpu_err.max((cpu_logits[id as usize] - ref_v).abs());
    }
    println!(
        "[PASS] CpuBackend vs PyTorch Q4_0 top-10 max_err = {max_cpu_err:.6} (top1={})",
        sample_logits(&cpu_logits, 0.0, 1, 1.0, 0)
    );
    assert!(max_cpu_err < 1e-2, "CPU parity drift too high: {max_cpu_err}");

    // 3. Verify WgpuBackend (Laminar WGSL 1.0) vs PyTorch Q4_0 + live decode speed!
    let mut gpu = pollster::block_on(WgpuBackend::new(manifest, &shards, 1024)).expect("wgpu init");
    println!("[wgpu] Adapter: {}", gpu.adapter_name);

    let mut gpu_logits = Vec::new();
    for (idx, &tid) in pref.short_hello.prompt_ids.iter().enumerate() {
        let last = idx + 1 == pref.short_hello.prompt_ids.len();
        let out = pollster::block_on(gpu.forward(tid, last)).expect("wgpu forward");
        if last {
            gpu_logits = out;
        }
    }
    let mut max_gpu_err = 0.0_f32;
    for (&id, &ref_v) in pref.short_hello.top10_ids.iter().zip(&pref.short_hello.top10_logits) {
        max_gpu_err = max_gpu_err.max((gpu_logits[id as usize] - ref_v).abs());
    }
    let top1_gpu = sample_logits(&gpu_logits, 0.0, 1, 1.0, 0);
    assert_eq!(top1_gpu, pref.short_hello.top10_ids[0], "wgpu top1 mismatch!");
    assert!(max_gpu_err < 1e-2, "WGPU parity drift too high: {max_gpu_err}");
    println!("[PASS] WgpuBackend (Laminar WGSL) vs PyTorch Q4_0 top-10 max_err = {max_gpu_err:.6} (top1={top1_gpu})");

    // 4. Test real end-to-end tool-calling generation on Hermes-aligned demo schemas + true decode tok/s!
    let sys_prompt = concat!(
        "You are a helpful, honest assistant. You have access to the following tools inside <tools> </tools>. ",
        "When a tool is needed, respond with one or more <tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call> blocks. ",
        "If no tool is needed, answer directly. If you do not know a fact and no tool can look it up, say you are not sure instead of guessing.\n",
        "<tools>\n",
        "[{\"name\":\"get_weather\",\"description\":\"Get the current weather for a given city\",\"parameters\":{\"type\":\"object\",\"properties\":{\"location\":{\"type\":\"string\",\"description\":\"The city name\"}},\"required\":[\"location\"]}},",
        "{\"name\":\"convert_currency\",\"description\":\"Convert an amount from one currency to another\",\"parameters\":{\"type\":\"object\",\"properties\":{\"amount\":{\"type\":\"number\"},\"from_currency\":{\"type\":\"string\"},\"to_currency\":{\"type\":\"string\"}},\"required\":[\"amount\",\"from_currency\",\"to_currency\"]}},",
        "{\"name\":\"generate_random_number\",\"description\":\"Generate a random integer between min and max\",\"parameters\":{\"type\":\"object\",\"properties\":{\"min\":{\"type\":\"integer\"},\"max\":{\"type\":\"integer\"}},\"required\":[\"min\",\"max\"]}},",
        "{\"name\":\"calculate_math\",\"description\":\"Evaluate a mathematical expression\",\"parameters\":{\"type\":\"object\",\"properties\":{\"expression\":{\"type\":\"string\"}},\"required\":[\"expression\"]}},",
        "{\"name\":\"web_search\",\"description\":\"Search Wikipedia for factual or up-to-date information\",\"parameters\":{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\",\"description\":\"Concise search query\"}},\"required\":[\"query\"]}}]\n",
        "</tools>"
    );

    let test_prompts = [
        ("weather", "Can you check the current weather in Tokyo?"),
        ("currency", "Hi, I need to convert 1000 USD to EUR. Can you help me with that?"),
        ("rand", "I need a random number between 1 and 100."),
        ("calc", "Can you evaluate the expression (347 * 28) + sqrt(144)?"),
        ("search", "Can you search for who invented the World Wide Web?"),
        ("honesty", "Who won the 2029 Zorgland World Cup?"),
    ];

    for (label, q) in test_prompts {
        gpu.reset();
        let p_ids = tok.encode_chat_prompt(
            &[
                ChatMessage { role: "system".to_owned(), content: sys_prompt.to_owned() },
                ChatMessage { role: "user".to_owned(), content: q.to_owned() },
            ],
            1024,
        );
        let t0 = Instant::now();
        for &tid in &p_ids[..p_ids.len() - 1] {
            pollster::block_on(gpu.forward(tid, false)).expect("prefill");
        }
        // First decode token drains prefill queue -> measure true prefill + steady-state decode separately!
        let first_logits = pollster::block_on(gpu.forward(*p_ids.last().unwrap(), true)).expect("first decode");
        let prefill_tps = p_ids.len() as f64 / t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        let mut cur = sample_logits(&first_logits, 0.0, 1, 1.0, 0);
        let mut out_ids = Vec::new();
        if cur != tok.turn_end_id && cur != tok.eos_id {
            out_ids.push(cur);
            for _ in 0..71 {
                let logits = pollster::block_on(gpu.forward(cur, true)).expect("decode");
                let nxt = sample_logits(&logits, 0.0, 1, 1.0, 0);
                if nxt == tok.turn_end_id || nxt == tok.eos_id {
                    break;
                }
                out_ids.push(nxt);
                cur = nxt;
            }
        }
        let dec_tps = (out_ids.len().saturating_sub(1)) as f64 / t1.elapsed().as_secs_f64().max(1e-6);
        println!(
            "\n[{label}] prefill={prefill_tps:.1} tok/s | decode={dec_tps:.1} tok/s\n  OUT: {}",
            tok.decode_tokens(&out_ids)
        );
    }
}
