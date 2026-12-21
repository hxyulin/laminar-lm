use std::time::Instant;
use wgpu::util::DeviceExt;

fn main() {
    pollster::block_on(run());
}

async fn run() {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::PRIMARY,
        ..Default::default()
    });
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        })
        .await
        .expect("no adapter");
    let info = adapter.get_info();
    println!("Adapter: {} ({:?})", info.name, info.backend);

    let lim = adapter.limits();
    let (device, queue) = adapter
        .request_device(
            &wgpu::DeviceDescriptor {
                label: Some("prof"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits {
                    max_storage_buffer_binding_size: lim.max_storage_buffer_binding_size,
                    max_buffer_size: lim.max_buffer_size,
                    max_storage_buffers_per_shader_stage: lim
                        .max_storage_buffers_per_shader_stage
                        .min(8),
                    ..wgpu::Limits::default()
                },
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        )
        .await
        .expect("device");

    let sh = laminar_core::dsl::lower_wgsl::emit_webgpu_llm_shaders();
    let compile = |label: &str, src: &str| {
        let m = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let p = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: None,
            module: &m,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let bgl = p.get_bind_group_layout(0);
        (p, bgl)
    };

    let (q4_p, q4_bgl) = compile("q4f", sh.q4_0_matvec_fused);
    let (q8_p, q8_bgl) = compile("q8", sh.q8_0_matvec);
    let (rms_p, rms_bgl) = compile("rms", sh.rmsnorm);
    let (rope_p, rope_bgl) = compile("rope", sh.rope_qknorm_vres_kv);
    let (attn_p, attn_bgl) = compile("attn", sh.gqa_decode_attn_gate);
    let (arg_p, arg_bgl) = compile("arg", sh.argmax_f32);

    // 256 MB buffer so nothing stays in L2 cache across 24 layers!
    let shard_bytes = vec![0x55u8; 256 * 1024 * 1024];
    let shard = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("shard"),
        contents: &shard_bytes,
        usage: wgpu::BufferUsages::STORAGE,
    });
    let mk = |n_f32: usize| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (n_f32 * 4).max(16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    };
    let u32_u = |vals: &[u32]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(vals),
            usage: wgpu::BufferUsages::UNIFORM,
        })
    };
    let mk_bg = |bgl: &wgpu::BindGroupLayout, res: &[wgpu::BindingResource<'_>]| {
        let e: Vec<_> = res
            .iter()
            .enumerate()
            .map(|(i, r)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: r.clone(),
            })
            .collect();
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: bgl,
            entries: &e,
        })
    };

    let x = mk(5120);
    let y = mk(32768);
    let qkv = mk(1920);
    let v0 = mk(320);
    let kc = mk(24 * 1536 * 320);
    let vc = mk(24 * 1536 * 320);
    let arg_out = mk(4);

    // Submit N=20 tokens in ONE batch to divide out submit+wait overhead and measure TRUE GPU kernel time!
    let bench_batch = |name: &str,
                       pipe: &wgpu::ComputePipeline,
                       bgs: &[wgpu::BindGroup],
                       gx: u32,
                       bytes_per_tok: usize| {
        let batch = 20usize;
        // warmup
        {
            let mut enc = device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipe);
                for bg in bgs {
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(gx, 1, 1);
                }
            }
            queue.submit(Some(enc.finish()));
            device.poll(wgpu::Maintain::Wait);
        }
        let t0 = Instant::now();
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipe);
            for _ in 0..batch {
                for bg in bgs {
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(gx, 1, 1);
                }
            }
        }
        queue.submit(Some(enc.finish()));
        device.poll(wgpu::Maintain::Wait);
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / batch as f64;
        let bw = (bytes_per_tok as f64 / 1e9) / (ms / 1000.0);
        println!(
            "{:<24} {:>2}x/tok | {:>6.3} ms/tok | {:>6.1} GB/s",
            name,
            bgs.len(),
            ms,
            bw
        );
    };

    let make_q4_bgs = |m: u32, k: u32, mode: u32| -> Vec<wgpu::BindGroup> {
        let q_words = m * (k / 8);
        let s_words = m * (k / 64);
        let stride = q_words + s_words;
        (0..24u32)
            .map(|i| {
                let base = i * stride;
                let u = u32_u(&[m, k, base, base + q_words, mode, 0, 0, 1.0f32.to_bits()]);
                mk_bg(&q4_bgl, &[shard.as_entire_binding(), x.as_entire_binding(), y.as_entire_binding(), u.as_entire_binding()])
            })
            .collect()
    };

    let ca_bgs = make_q4_bgs(1920, 1280, 0);
    bench_batch("c_attn (1920x1280)", &q4_p, &ca_bgs, 1920u32.div_ceil(4), 24 * 1920 * 1280 * 9 / 16);

    let cp_bgs = make_q4_bgs(1280, 1280, 2);
    bench_batch("c_proj (1280x1280)", &q4_p, &cp_bgs, 1280u32.div_ceil(4), 24 * 1280 * 1280 * 9 / 16);

    let fc_bgs = make_q4_bgs(5120, 1280, 1);
    bench_batch("c_fc (5120x1280)", &q4_p, &fc_bgs, 5120u32.div_ceil(4), 24 * 5120 * 1280 * 9 / 16);

    let mp_bgs = make_q4_bgs(1280, 5120, 2);
    bench_batch("mlp_proj (1280x5120)", &q4_p, &mp_bgs, 1280u32.div_ceil(4), 24 * 1280 * 5120 * 9 / 16);

    let lm_u = u32_u(&[32768, 1280, 40_000_000, 51_000_000]);
    let lm_bg = vec![mk_bg(&q8_bgl, &[shard.as_entire_binding(), x.as_entire_binding(), y.as_entire_binding(), lm_u.as_entire_binding()])];
    bench_batch("lm_head Q8 (32kx1280)", &q8_p, &lm_bg, 32768u32.div_ceil(4), 32768 * 1280 * 17 / 16);

    let rms_u = u32_u(&[1280, 0, 0, 1e-6f32.to_bits()]);
    let rms_bg: Vec<_> = (0..49).map(|_| mk_bg(&rms_bgl, &[x.as_entire_binding(), y.as_entire_binding(), rms_u.as_entire_binding()])).collect();
    bench_batch("rmsnorm", &rms_p, &rms_bg, 1, 49 * 1280 * 8);

    let rope_bgs: Vec<_> = (0..24u32).map(|i| {
        let u = u32_u(&[256, i, 1536, 20, 5, 64, 0, 10000.0f32.to_bits()]);
        mk_bg(&rope_bgl, &[qkv.as_entire_binding(), v0.as_entire_binding(), kc.as_entire_binding(), vc.as_entire_binding(), shard.as_entire_binding(), u.as_entire_binding()])
    }).collect();
    bench_batch("rope_qknorm_vres", &rope_p, &rope_bgs, 25, 24 * 1920 * 8);

    let attn_bgs: Vec<_> = (0..24u32).map(|i| {
        let u = u32_u(&[256, i, 1536, 20, 5, 64, 1280, 0]);
        mk_bg(&attn_bgl, &[qkv.as_entire_binding(), kc.as_entire_binding(), vc.as_entire_binding(), x.as_entire_binding(), shard.as_entire_binding(), y.as_entire_binding(), u.as_entire_binding()])
    }).collect();
    bench_batch("gqa_attn (pos=256)", &attn_p, &attn_bgs, 20, 24 * (256 * 320 * 8 + 20 * 1280 * 4));

    let arg_u = u32_u(&[32768, 0, 0, 0]);
    let arg_bg = vec![mk_bg(&arg_bgl, &[y.as_entire_binding(), arg_out.as_entire_binding(), arg_u.as_entire_binding()])];
    bench_batch("argmax_f32", &arg_p, &arg_bg, 1, 32768 * 4);
}
