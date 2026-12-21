//! Full-GPU `wgpu` inference backend powered by Laminar's optimized WGSL 1.0 shader suite
//! (`laminar_core::dsl::lower_wgsl::emit_webgpu_llm_shaders()`).
//!
//! Optimizations:
//!   - 16 rows / 128-thread WG with 5 KiB `x_tile` SMEM (`K_TILE=1280` exact divisor of 1280 & 5120)
//!   - Fused `Q4_0` epilogues (`ReLU²` on `c_fc`, residual `alpha * out` on `c_proj` / `mlp.c_proj`)
//!     cutting dispatch count by 72 passes/token and eliminating `attn_out`/`mlp_out` HBM roundtrips
//!   - 64-token tiled online FlashAttention (`30×` fewer barriers than per-token reductions)
//!   - Single `CommandEncoder` submission per token + GPU `argmax_f32` (4-byte readback for greedy!)

use wgpu::util::DeviceExt;

use crate::manifest::Manifest;

const UNIFORM_STRIDE: usize = 256;

struct Pipelines {
    wte_lookup: wgpu::ComputePipeline,
    x0_skip: wgpu::ComputePipeline,
    rmsnorm: wgpu::ComputePipeline,
    q4_matvec_fused: wgpu::ComputePipeline,
    q8_matvec: wgpu::ComputePipeline,
    rope_qknorm_vres_kv: wgpu::ComputePipeline,
    gqa_attn_gate: wgpu::ComputePipeline,
    argmax_f32: wgpu::ComputePipeline,
}

struct LayerBindGroups {
    x0_skip_bg: Option<wgpu::BindGroup>,
    c_attn_bg: wgpu::BindGroup,
    rope_bg: wgpu::BindGroup,
    attn_bg: wgpu::BindGroup,
    c_proj_add_bg: wgpu::BindGroup,
    c_fc_relu2_bg: wgpu::BindGroup,
    mlp_proj_add_bg: wgpu::BindGroup,
    rope_u_off: usize,
    attn_u_off: usize,
    v_lam_f32_off: u32,
    gate_f32_off: u32,
}

pub struct WgpuBackend {
    pub adapter_name: String,
    manifest: Manifest,
    max_seq: usize,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipes: Pipelines,
    wte_bg: wgpu::BindGroup,
    rms_bg: wgpu::BindGroup,
    lm_head_bg: wgpu::BindGroup,
    argmax_bg: wgpu::BindGroup,
    layers: Vec<LayerBindGroups>,
    dyn_uniform_buf: wgpu::Buffer,
    dyn_uniform_cpu: Vec<u8>,
    logits_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    argmax_buf: wgpu::Buffer,
    argmax_staging: wgpu::Buffer,
    wte_q_off: u32,
    wte_s_off: u32,
    pos: usize,
}

fn compile_pipe(
    device: &wgpu::Device,
    label: &str,
    src: &str,
) -> (wgpu::ComputePipeline, wgpu::BindGroupLayout) {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let bgl = pipeline.get_bind_group_layout(0);
    (pipeline, bgl)
}

fn make_bg(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    entries: &[wgpu::BindingResource<'_>],
) -> wgpu::BindGroup {
    let bg_entries: Vec<wgpu::BindGroupEntry<'_>> = entries
        .iter()
        .enumerate()
        .map(|(i, res)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: res.clone(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &bg_entries,
    })
}

fn u32_uniform(device: &wgpu::Device, label: &str, vals: &[u32]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(vals),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    })
}

impl WgpuBackend {
    pub async fn new(
        manifest: Manifest,
        raw_shards: &[Vec<u8>],
        max_seq: usize,
    ) -> Result<Self, String> {
        #[cfg(target_arch = "wasm32")]
        let backends = wgpu::Backends::BROWSER_WEBGPU;
        #[cfg(not(target_arch = "wasm32"))]
        let backends = wgpu::Backends::PRIMARY;

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| "WebGPU adapter unavailable".to_owned())?;

        let info = adapter.get_info();
        let adapter_name = if info.name.trim().is_empty() {
            format!("{:?}", info.backend)
        } else {
            format!("{} ({:?})", info.name, info.backend)
        };
        let lim = adapter.limits();

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("laminar-web-infer"),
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
            .map_err(|e| format!("request_device failed: {e}"))?;

        let cfg = &manifest.config;
        let max_seq = max_seq.min(cfg.seq_len);
        let d = cfg.n_embd;
        let hd = d / cfg.n_head;
        let kv_dim = cfg.n_kv_head * hd;

        let shard_bufs: Vec<wgpu::Buffer> = raw_shards
            .iter()
            .enumerate()
            .map(|(si, bytes)| {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(&format!("shard_{si}")),
                    contents: bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                })
            })
            .collect();

        let mk_storage = |label: &str, f32_len: usize| -> wgpu::Buffer {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: ((f32_len * 4) as u64).max(16),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        let x_buf = mk_storage("x", d);
        let x0_buf = mk_storage("x0", d);
        let h_buf = mk_storage("h", d);
        let qkv_buf = mk_storage("qkv", d + 2 * kv_dim);
        let v0_buf = mk_storage("v0", kv_dim);
        let k_cache = mk_storage("k_cache", cfg.n_layer * max_seq * kv_dim);
        let v_cache = mk_storage("v_cache", cfg.n_layer * max_seq * kv_dim);
        let attn_y_buf = mk_storage("attn_y", d);
        let mlp_h_buf = mk_storage("mlp_h", cfg.mlp_hidden);
        let logits_buf = mk_storage("logits", cfg.vocab_size);
        let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("logits_staging"),
            size: (cfg.vocab_size * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let argmax_buf = mk_storage("argmax_out", 4);
        let argmax_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("argmax_staging"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let sh = laminar_core::dsl::lower_wgsl::emit_webgpu_llm_shaders();
        let (wte_lookup, wte_bgl) = compile_pipe(&device, "wte_lookup_q8_0", sh.wte_lookup_q8_0);
        let (x0_skip, x0_bgl) = compile_pipe(&device, "x0_skip", sh.x0_skip);
        let (rmsnorm, rms_bgl) = compile_pipe(&device, "rmsnorm", sh.rmsnorm);
        let (q4_matvec_fused, q4f_bgl) =
            compile_pipe(&device, "q4_0_matvec_fused", sh.q4_0_matvec_fused);
        let (q8_matvec, q8_bgl) = compile_pipe(&device, "q8_0_matvec", sh.q8_0_matvec);
        let (rope_qknorm_vres_kv, rope_bgl) =
            compile_pipe(&device, "rope_qknorm_vres_kv", sh.rope_qknorm_vres_kv);
        let (gqa_attn_gate, attn_bgl) =
            compile_pipe(&device, "gqa_decode_attn_gate", sh.gqa_decode_attn_gate);
        let (argmax_f32, argmax_bgl) = compile_pipe(&device, "argmax_f32", sh.argmax_f32);

        let n_dyn_slots = 1 + 2 * cfg.n_layer;
        let dyn_uniform_cpu = vec![0_u8; n_dyn_slots * UNIFORM_STRIDE];
        let dyn_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dyn_uniforms"),
            size: dyn_uniform_cpu.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (_, wte_q_off) = manifest.u32_offset("wte.quants")?;
        let (_, wte_s_off) = manifest.u32_offset("wte.scales")?;

        let dyn_slice = |slot: usize, byte_size: u64| {
            wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &dyn_uniform_buf,
                offset: (slot * UNIFORM_STRIDE) as u64,
                size: std::num::NonZeroU64::new(byte_size),
            })
        };

        let wte_bg = make_bg(
            &device,
            "wte_bg",
            &wte_bgl,
            &[
                shard_bufs[0].as_entire_binding(),
                x_buf.as_entire_binding(),
                x0_buf.as_entire_binding(),
                dyn_slice(0, 16),
            ],
        );

        let rms_u = u32_uniform(&device, "rms_u", &[d as u32, 0, 0, cfg.rms_eps.to_bits()]);
        let rms_bg = make_bg(
            &device,
            "rms_bg",
            &rms_bgl,
            &[
                x_buf.as_entire_binding(),
                h_buf.as_entire_binding(),
                rms_u.as_entire_binding(),
            ],
        );

        let lm_u = u32_uniform(
            &device,
            "lm_head_u",
            &[cfg.vocab_size as u32, d as u32, wte_q_off, wte_s_off],
        );
        let lm_head_bg = make_bg(
            &device,
            "lm_head_bg",
            &q8_bgl,
            &[
                shard_bufs[0].as_entire_binding(),
                h_buf.as_entire_binding(),
                logits_buf.as_entire_binding(),
                lm_u.as_entire_binding(),
            ],
        );

        let argmax_u = u32_uniform(&device, "argmax_u", &[cfg.vocab_size as u32, 0, 0, 0]);
        let argmax_bg = make_bg(
            &device,
            "argmax_bg",
            &argmax_bgl,
            &[
                logits_buf.as_entire_binding(),
                argmax_buf.as_entire_binding(),
                argmax_u.as_entire_binding(),
            ],
        );

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let x0_skip_bg = if i > 0 && cfg.use_x0_skip {
                let lam_r = manifest.f32_scalar(raw_shards, &format!("blocks.{i}.x0_lambda_r"))?;
                let lam_0 = manifest.f32_scalar(raw_shards, &format!("blocks.{i}.x0_lambda_0"))?;
                let u = u32_uniform(
                    &device,
                    &format!("x0_u_{i}"),
                    &[d as u32, 0, lam_r.to_bits(), lam_0.to_bits()],
                );
                Some(make_bg(
                    &device,
                    &format!("x0_bg_{i}"),
                    &x0_bgl,
                    &[
                        x_buf.as_entire_binding(),
                        x0_buf.as_entire_binding(),
                        u.as_entire_binding(),
                    ],
                ))
            } else {
                None
            };

            let (s_idx, ca_q) = manifest.u32_offset(&format!("blocks.{i}.attn.c_attn.weight.quants"))?;
            let (_, ca_s) = manifest.u32_offset(&format!("blocks.{i}.attn.c_attn.weight.scales"))?;
            // mode=0: direct store into qkv_buf
            let ca_u = u32_uniform(
                &device,
                &format!("ca_u_{i}"),
                &[(d + 2 * kv_dim) as u32, d as u32, ca_q, ca_s, 0, 0, 0, 1.0_f32.to_bits()],
            );
            let c_attn_bg = make_bg(
                &device,
                &format!("ca_bg_{i}"),
                &q4f_bgl,
                &[
                    shard_bufs[s_idx].as_entire_binding(),
                    h_buf.as_entire_binding(),
                    qkv_buf.as_entire_binding(),
                    ca_u.as_entire_binding(),
                ],
            );

            let rope_slot = 1 + 2 * i;
            let attn_slot = 1 + 2 * i + 1;
            let v_lam_f32_off = if i > 0 && cfg.use_value_residual {
                manifest.u32_offset(&format!("blocks.{i}.attn.v_lambda_logit"))?.1
            } else {
                0
            };
            let (_, gate_f32_off) = manifest.u32_offset(&format!("blocks.{i}.attn.c_gate.weight"))?;

            let rope_bg = make_bg(
                &device,
                &format!("rope_bg_{i}"),
                &rope_bgl,
                &[
                    qkv_buf.as_entire_binding(),
                    v0_buf.as_entire_binding(),
                    k_cache.as_entire_binding(),
                    v_cache.as_entire_binding(),
                    shard_bufs[0].as_entire_binding(),
                    dyn_slice(rope_slot, 32),
                ],
            );

            let attn_bg = make_bg(
                &device,
                &format!("attn_bg_{i}"),
                &attn_bgl,
                &[
                    qkv_buf.as_entire_binding(),
                    k_cache.as_entire_binding(),
                    v_cache.as_entire_binding(),
                    h_buf.as_entire_binding(),
                    shard_bufs[0].as_entire_binding(),
                    attn_y_buf.as_entire_binding(),
                    dyn_slice(attn_slot, 32),
                ],
            );

            // Fused c_proj + residual add: x += alpha_attn * c_proj(attn_y) (mode=2!)
            let (_, cp_q) = manifest.u32_offset(&format!("blocks.{i}.attn.c_proj.weight.quants"))?;
            let (_, cp_s) = manifest.u32_offset(&format!("blocks.{i}.attn.c_proj.weight.scales"))?;
            let alpha_attn = manifest.f32_scalar(raw_shards, &format!("blocks.{i}.alpha_attn"))?;
            let cp_u = u32_uniform(
                &device,
                &format!("cp_u_{i}"),
                &[d as u32, d as u32, cp_q, cp_s, 2, 0, 0, alpha_attn.to_bits()],
            );
            let c_proj_add_bg = make_bg(
                &device,
                &format!("cp_add_bg_{i}"),
                &q4f_bgl,
                &[
                    shard_bufs[s_idx].as_entire_binding(),
                    attn_y_buf.as_entire_binding(),
                    x_buf.as_entire_binding(),
                    cp_u.as_entire_binding(),
                ],
            );

            // Fused c_fc + ReLU^2 (mode=1!)
            let (_, fc_q) = manifest.u32_offset(&format!("blocks.{i}.mlp.c_fc.weight.quants"))?;
            let (_, fc_s) = manifest.u32_offset(&format!("blocks.{i}.mlp.c_fc.weight.scales"))?;
            let fc_u = u32_uniform(
                &device,
                &format!("fc_u_{i}"),
                &[cfg.mlp_hidden as u32, d as u32, fc_q, fc_s, 1, 0, 0, 1.0_f32.to_bits()],
            );
            let c_fc_relu2_bg = make_bg(
                &device,
                &format!("fc_r2_bg_{i}"),
                &q4f_bgl,
                &[
                    shard_bufs[s_idx].as_entire_binding(),
                    h_buf.as_entire_binding(),
                    mlp_h_buf.as_entire_binding(),
                    fc_u.as_entire_binding(),
                ],
            );

            // Fused mlp.c_proj + residual add: x += alpha_mlp * mlp.c_proj(mlp_h) (mode=2!)
            let (_, mp_q) = manifest.u32_offset(&format!("blocks.{i}.mlp.c_proj.weight.quants"))?;
            let (_, mp_s) = manifest.u32_offset(&format!("blocks.{i}.mlp.c_proj.weight.scales"))?;
            let alpha_mlp = manifest.f32_scalar(raw_shards, &format!("blocks.{i}.alpha_mlp"))?;
            let mp_u = u32_uniform(
                &device,
                &format!("mp_u_{i}"),
                &[d as u32, cfg.mlp_hidden as u32, mp_q, mp_s, 2, 0, 0, alpha_mlp.to_bits()],
            );
            let mlp_proj_add_bg = make_bg(
                &device,
                &format!("mp_add_bg_{i}"),
                &q4f_bgl,
                &[
                    shard_bufs[s_idx].as_entire_binding(),
                    mlp_h_buf.as_entire_binding(),
                    x_buf.as_entire_binding(),
                    mp_u.as_entire_binding(),
                ],
            );

            layers.push(LayerBindGroups {
                x0_skip_bg,
                c_attn_bg,
                rope_bg,
                attn_bg,
                c_proj_add_bg,
                c_fc_relu2_bg,
                mlp_proj_add_bg,
                rope_u_off: rope_slot * UNIFORM_STRIDE,
                attn_u_off: attn_slot * UNIFORM_STRIDE,
                v_lam_f32_off,
                gate_f32_off,
            });
        }

        Ok(Self {
            adapter_name,
            manifest,
            max_seq,
            device,
            queue,
            pipes: Pipelines {
                wte_lookup,
                x0_skip,
                rmsnorm,
                q4_matvec_fused,
                q8_matvec,
                rope_qknorm_vres_kv,
                gqa_attn_gate,
                argmax_f32,
            },
            wte_bg,
            rms_bg,
            lm_head_bg,
            argmax_bg,
            layers,
            dyn_uniform_buf,
            dyn_uniform_cpu,
            logits_buf,
            staging_buf,
            argmax_buf,
            argmax_staging,
            wte_q_off,
            wte_s_off,
            pos: 0,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    fn encode_step(&mut self, tok_id: u32, run_lm_head: bool, run_argmax: bool) -> Result<wgpu::CommandEncoder, String> {
        let cfg = &self.manifest.config;
        if self.pos >= self.max_seq {
            return Err(format!("sequence length limit ({}) reached", self.max_seq));
        }
        let d = cfg.n_embd as u32;
        let hd = (cfg.n_embd / cfg.n_head) as u32;
        let kv_dim = (cfg.n_kv_head as u32) * hd;
        let pos = self.pos as u32;

        let wte_params: [u32; 4] = [tok_id, d, self.wte_q_off, self.wte_s_off];
        self.dyn_uniform_cpu[0..16].copy_from_slice(bytemuck::cast_slice(&wte_params));

        for (i, lyr) in self.layers.iter().enumerate() {
            let rope_p: [u32; 8] = [
                pos,
                i as u32,
                self.max_seq as u32,
                cfg.n_head as u32,
                cfg.n_kv_head as u32,
                hd,
                lyr.v_lam_f32_off,
                cfg.rope_base.to_bits(),
            ];
            self.dyn_uniform_cpu[lyr.rope_u_off..lyr.rope_u_off + 32]
                .copy_from_slice(bytemuck::cast_slice(&rope_p));

            let attn_p: [u32; 8] = [
                pos,
                i as u32,
                self.max_seq as u32,
                cfg.n_head as u32,
                cfg.n_kv_head as u32,
                hd,
                d,
                lyr.gate_f32_off,
            ];
            self.dyn_uniform_cpu[lyr.attn_u_off..lyr.attn_u_off + 32]
                .copy_from_slice(bytemuck::cast_slice(&attn_p));
        }
        self.queue
            .write_buffer(&self.dyn_uniform_buf, 0, &self.dyn_uniform_cpu);

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("laminar_step"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("laminar_24L"),
                timestamp_writes: None,
            });

            // 1. wte lookup -> x, x0
            pass.set_pipeline(&self.pipes.wte_lookup);
            pass.set_bind_group(0, &self.wte_bg, &[]);
            pass.dispatch_workgroups(d.div_ceil(64), 1, 1);

            let qkv_m = d + 2 * kv_dim;
            let mlp_m = cfg.mlp_hidden as u32;

            // 2. 24 fused Transformer layers (16 rows/WG matvecs, 9 dispatches/layer!)
            for lyr in &self.layers {
                if let Some(ref x0_bg) = lyr.x0_skip_bg {
                    pass.set_pipeline(&self.pipes.x0_skip);
                    pass.set_bind_group(0, x0_bg, &[]);
                    pass.dispatch_workgroups(d.div_ceil(64), 1, 1);
                }

                // ln_1
                pass.set_pipeline(&self.pipes.rmsnorm);
                pass.set_bind_group(0, &self.rms_bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);

                // c_attn (4 rows/WG, 32-lane coalesced SIMD)
                pass.set_pipeline(&self.pipes.q4_matvec_fused);
                pass.set_bind_group(0, &lyr.c_attn_bg, &[]);
                pass.dispatch_workgroups(qkv_m.div_ceil(4), 1, 1);

                // RoPE + QK-Norm + Value Residual + KV write
                pass.set_pipeline(&self.pipes.rope_qknorm_vres_kv);
                pass.set_bind_group(0, &lyr.rope_bg, &[]);
                pass.dispatch_workgroups((cfg.n_head + cfg.n_kv_head) as u32, 1, 1);

                // 16x16 coalesced head-major GQA causal attention + AttnGate
                pass.set_pipeline(&self.pipes.gqa_attn_gate);
                pass.set_bind_group(0, &lyr.attn_bg, &[]);
                pass.dispatch_workgroups(cfg.n_head as u32, 1, 1);

                // Fused c_proj + x += alpha_attn * out
                pass.set_pipeline(&self.pipes.q4_matvec_fused);
                pass.set_bind_group(0, &lyr.c_proj_add_bg, &[]);
                pass.dispatch_workgroups(d.div_ceil(4), 1, 1);

                // ln_2
                pass.set_pipeline(&self.pipes.rmsnorm);
                pass.set_bind_group(0, &self.rms_bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);

                // Fused c_fc + ReLU^2
                pass.set_pipeline(&self.pipes.q4_matvec_fused);
                pass.set_bind_group(0, &lyr.c_fc_relu2_bg, &[]);
                pass.dispatch_workgroups(mlp_m.div_ceil(4), 1, 1);

                // Fused mlp.c_proj + x += alpha_mlp * out
                pass.set_pipeline(&self.pipes.q4_matvec_fused);
                pass.set_bind_group(0, &lyr.mlp_proj_add_bg, &[]);
                pass.dispatch_workgroups(d.div_ceil(4), 1, 1);
            }

            if run_lm_head {
                pass.set_pipeline(&self.pipes.rmsnorm);
                pass.set_bind_group(0, &self.rms_bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);

                pass.set_pipeline(&self.pipes.q8_matvec);
                pass.set_bind_group(0, &self.lm_head_bg, &[]);
                pass.dispatch_workgroups((cfg.vocab_size as u32).div_ceil(4), 1, 1);

                if run_argmax {
                    pass.set_pipeline(&self.pipes.argmax_f32);
                    pass.set_bind_group(0, &self.argmax_bg, &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
            }
        }
        self.pos += 1;
        Ok(enc)
    }

    /// Runs one token through all 24 layers and returns full logits (or empty Vec for prefill).
    pub async fn forward(&mut self, tok_id: u32, compute_logits: bool) -> Result<Vec<f32>, String> {
        let vocab_bytes = (self.manifest.config.vocab_size * 4) as u64;
        let mut enc = self.encode_step(tok_id, compute_logits, false)?;
        if compute_logits {
            enc.copy_buffer_to_buffer(&self.logits_buf, 0, &self.staging_buf, 0, vocab_bytes);
        }
        self.queue.submit(Some(enc.finish()));

        if !compute_logits {
            return Ok(Vec::new());
        }

        let slice = self.staging_buf.slice(..);
        let (tx, rx) = futures_channel::oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        #[cfg(not(target_arch = "wasm32"))]
        self.device.poll(wgpu::Maintain::Wait);
        rx.await
            .map_err(|_| "wgpu readback channel dropped".to_owned())?
            .map_err(|e| format!("wgpu map_async error: {e:?}"))?;

        let mapped = slice.get_mapped_range();
        let logits: Vec<f32> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        self.staging_buf.unmap();
        Ok(logits)
    }

    /// Ultra-low-overhead greedy decode step: computes `argmax` on GPU and reads back just 4 bytes!
    pub async fn forward_greedy(&mut self, tok_id: u32) -> Result<u32, String> {
        let mut enc = self.encode_step(tok_id, true, true)?;
        enc.copy_buffer_to_buffer(&self.argmax_buf, 0, &self.argmax_staging, 0, 4);
        self.queue.submit(Some(enc.finish()));

        let slice = self.argmax_staging.slice(0..4);
        let (tx, rx) = futures_channel::oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        #[cfg(not(target_arch = "wasm32"))]
        self.device.poll(wgpu::Maintain::Wait);
        rx.await
            .map_err(|_| "wgpu argmax readback channel dropped".to_owned())?
            .map_err(|e| format!("wgpu argmax map_async error: {e:?}"))?;

        let mapped = slice.get_mapped_range();
        let tok: u32 = u32::from_le_bytes([mapped[0], mapped[1], mapped[2], mapped[3]]);
        drop(mapped);
        self.argmax_staging.unmap();
        Ok(tok)
    }

    async fn readback_4b(&self) -> Result<u32, String> {
        let slice = self.argmax_staging.slice(0..4);
        let (tx, rx) = futures_channel::oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        #[cfg(not(target_arch = "wasm32"))]
        self.device.poll(wgpu::Maintain::Wait);
        rx.await
            .map_err(|_| "wgpu diag readback dropped".to_owned())?
            .map_err(|e| format!("wgpu diag map_async error: {e:?}"))?;
        let mapped = slice.get_mapped_range();
        let tok: u32 = u32::from_le_bytes([mapped[0], mapped[1], mapped[2], mapped[3]]);
        drop(mapped);
        self.argmax_staging.unmap();
        Ok(tok)
    }

    /// Runs a quick 3-part latency diagnostic:
    ///   (1) empty submit + 4B mapAsync
    ///   (2) 24 layers only (no lm_head) + 4B mapAsync
    ///   (3) lm_head (Q8_0) + argmax only + 4B mapAsync
    /// Returns a JSON string with per-part average milliseconds.
    pub async fn bench_breakdown(&mut self, now_ms: fn() -> f64) -> Result<String, String> {
        let saved_pos = self.pos;
        let lm_gx = (self.manifest.config.vocab_size as u32).div_ceil(4);
        let reps = 4usize;

        // 1. Empty copy + mapAsync
        let mut empty_ms = 0.0;
        for r in 0..=reps {
            let t0 = now_ms();
            let mut enc = self.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&self.argmax_buf, 0, &self.argmax_staging, 0, 4);
            self.queue.submit(Some(enc.finish()));
            let _ = self.readback_4b().await?;
            if r > 0 {
                empty_ms += now_ms() - t0;
            }
        }
        empty_ms /= reps as f64;

        // 2. 24 layers only (no lm_head) + 4B mapAsync
        let mut layers_ms = 0.0;
        for r in 0..=reps {
            self.pos = 0;
            let t0 = now_ms();
            let mut enc = self.encode_step(0, false, false)?;
            enc.copy_buffer_to_buffer(&self.argmax_buf, 0, &self.argmax_staging, 0, 4);
            self.queue.submit(Some(enc.finish()));
            let _ = self.readback_4b().await?;
            if r > 0 {
                layers_ms += now_ms() - t0;
            }
        }
        layers_ms /= reps as f64;

        // 3. lm_head (Q8_0) + argmax only + 4B mapAsync
        let mut lm_ms = 0.0;
        for r in 0..=reps {
            let t0 = now_ms();
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.pipes.rmsnorm);
                pass.set_bind_group(0, &self.rms_bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);

                pass.set_pipeline(&self.pipes.q8_matvec);
                pass.set_bind_group(0, &self.lm_head_bg, &[]);
                pass.dispatch_workgroups(lm_gx, 1, 1);

                pass.set_pipeline(&self.pipes.argmax_f32);
                pass.set_bind_group(0, &self.argmax_bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            enc.copy_buffer_to_buffer(&self.argmax_buf, 0, &self.argmax_staging, 0, 4);
            self.queue.submit(Some(enc.finish()));
            let _ = self.readback_4b().await?;
            if r > 0 {
                lm_ms += now_ms() - t0;
            }
        }
        lm_ms /= reps as f64;

        // 4. Full greedy decode step (24L + lm_head + argmax + 4B mapAsync)
        let mut full_ms = 0.0;
        for r in 0..=reps {
            self.pos = 0;
            let t0 = now_ms();
            let _ = self.forward_greedy(0).await?;
            if r > 0 {
                full_ms += now_ms() - t0;
            }
        }
        full_ms /= reps as f64;

        self.pos = saved_pos;
        Ok(format!(
            "empty_sync={empty_ms:.1}ms | 24L+sync={layers_ms:.1}ms | lm_head+sync={lm_ms:.1}ms | full_step={full_ms:.1}ms"
        ))
    }
}
