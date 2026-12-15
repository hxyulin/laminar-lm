"""
1-Stage Byte-Level H-Net (End-to-End Learned Dynamic Chunking, Cartesia 2025).

Tokenizer-free byte-level language model evaluated on the EXACT SAME 6 validation domains
and exact Bits-Per-Byte (`BPB = nats / ln(2)`) as our 32k BPE & SuperBPE models!

Architecture (~98M total params, iso-capacity with v34 12L/768d):
  Raw UTF-8 bytes (B, L=4096, vocab=257 [0..255 + BOS])
    -> 2L Byte Encoder (D_enc=384, SWA-128, QK-Norm, ReLU^2)
    -> Cosine Boundary Router: p_t = 0.5 * (1 - cos(q_t, k_{t-1})), Ratio Loss (N=4.5)
    -> Dynamic Chunk Gather -> Project (384 -> 768)
    -> 10L Heavy Main Backbone (D_main=768, 3:1 SWA-512, QK-Norm, ReLU^2, AttnGate)
    -> Project (768 -> 384) -> Causal Smooth Upsampler + Confidence STE
    -> Residual Skip + 2L Byte Decoder (D_enc=384, SWA-128)
    -> 257-way Byte LM Head (direct exact BPB = CE / ln(2)!)

Usage:
    python hnet.py --run-name v44_hnet_byte_iso --max-steps 600 --batch-bytes 1048576
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.mix_config import (
    CACHE_ROOT,
    PRETRAIN_DOMAINS,
    STAGE1_WEIGHTS,
    STAGE2_WEIGHTS,
    TOKENIZER_DIR,
    TOKENS_DIR,
    VAL_COMPOSITE_WEIGHTS,
    VAL_DOMAINS,
)
from data.tokenizer import MultiDomainTokenizer
from model import Block, GPTConfig, precompute_rope_cache
from optim import build_muon_adamw

BYTE_BOS = 256
BYTE_VOCAB = 257


class DynamicChunkRouter(nn.Module):
    """Cartesia H-Net cosine-similarity dynamic boundary router with exact Ratio Loss."""

    def __init__(self, d_enc: int, target_ratio: float = 4.5):
        super().__init__()
        self.target_ratio = target_ratio
        self.w_q = nn.Linear(d_enc, d_enc, bias=False)
        self.w_k = nn.Linear(d_enc, d_enc, bias=False)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            h: (B, L, D_enc)
        Returns:
            p:          (B, L) boundary probabilities in [0, 1] (p[:, 0] == 1.0)
            b:          (B, L) boolean boundary mask (b[:, 0] == True)
            ratio_loss: scalar auxiliary load-balancing loss targeting compression ratio N
        """
        B, L, _ = h.shape
        q = F.normalize(self.w_q(h).float(), p=2.0, dim=-1, eps=1e-6)
        k = F.normalize(self.w_k(h).float(), p=2.0, dim=-1, eps=1e-6)
        cos_sim = (q[:, 1:] * k[:, :-1]).sum(dim=-1)  # (B, L-1) in [-1, 1]
        p_rest = 0.5 * (1.0 - cos_sim)                # (B, L-1) in [0, 1]
        p = torch.cat((torch.ones((B, 1), device=h.device, dtype=torch.float32), p_rest), dim=1)
        b = p >= 0.5
        b[:, 0] = True

        # Exact Cartesia H-Net Ratio Loss (minimized when F == G == 1 / N)
        N = self.target_ratio
        F_frac = b.float().mean()
        G_prob = p.mean()
        ratio_loss = (N / (N - 1.0)) * ((N - 1.0) * F_frac * G_prob + (1.0 - F_frac) * (1.0 - G_prob))
        return p, b, ratio_loss


class ByteHNet(nn.Module):
    """1-Stage Byte-Level H-Net matching our v34 3:1 SWA-512 backbone capacity."""

    def __init__(
        self,
        seq_len_bytes: int = 4096,
        d_enc: int = 384,
        n_enc_layers: int = 2,
        n_dec_layers: int = 2,
        d_main: int = 768,
        n_main_layers: int = 10,
        target_ratio: float = 4.5,
        ratio_loss_weight: float = 0.03,
        max_chunks: int = 1536,
    ):
        super().__init__()
        self.seq_len_bytes = seq_len_bytes
        self.d_enc = d_enc
        self.d_main = d_main
        self.target_ratio = target_ratio
        self.ratio_loss_weight = ratio_loss_weight
        self.max_chunks = max_chunks

        self.byte_emb = nn.Embedding(BYTE_VOCAB, d_enc)

        n_head_enc = max(2, d_enc // 64)
        n_head_main = max(4, d_main // 64)
        enc_cfg = GPTConfig(
            vocab_size=BYTE_VOCAB,
            seq_len=seq_len_bytes,
            n_layer=n_enc_layers,
            n_head=n_head_enc,
            n_kv_head=max(1, n_head_enc // 3),
            n_embd=d_enc,
            use_rope=True,
            use_qk_norm=True,
            use_attn_gate=True,
            use_doc_mask=False,
            swa_window=128,
            swa_global_every=99,  # all local SWA-128 for O(L) byte encoder/decoder
            use_fp8=False,
            use_fused_ce=False,
        )
        main_cfg = GPTConfig(
            vocab_size=BYTE_VOCAB,
            seq_len=max_chunks,
            n_layer=n_main_layers,
            n_head=n_head_main,
            n_kv_head=max(1, n_head_main // 3),
            n_embd=d_main,
            use_rope=True,
            use_qk_norm=True,
            use_attn_gate=True,
            use_doc_mask=False,
            use_branch_scale=True,
            swa_window=512,
            swa_global_every=4,  # exact 3:1 SWA-512 main latent backbone!
            use_fp8=False,
            use_fused_ce=False,
        )

        self.enc_blocks = nn.ModuleList([Block(enc_cfg, layer_idx=i) for i in range(n_enc_layers)])
        self.router = DynamicChunkRouter(d_enc, target_ratio=target_ratio)
        self.enc_to_main = nn.Linear(d_enc, d_main, bias=False)
        self.main_blocks = nn.ModuleList([Block(main_cfg, layer_idx=i) for i in range(n_main_layers)])
        self.main_ln = nn.RMSNorm(d_main)
        self.main_to_dec = nn.Linear(d_main, d_enc, bias=False)
        self.resid_proj = nn.Linear(d_enc, d_enc, bias=False)
        self.dec_blocks = nn.ModuleList([Block(enc_cfg, layer_idx=i) for i in range(n_dec_layers)])
        self.ln_f = nn.RMSNorm(d_enc)
        self.lm_head = nn.Linear(d_enc, BYTE_VOCAB, bias=False)

        cos_e, sin_e = precompute_rope_cache(seq_len_bytes, d_enc // n_head_enc, base=10000.0)
        self.register_buffer("rope_cos_enc", cos_e, persistent=False)
        self.register_buffer("rope_sin_enc", sin_e, persistent=False)
        cos_m, sin_m = precompute_rope_cache(max_chunks, d_main // n_head_main, base=100000.0)
        self.register_buffer("rope_cos_main", cos_m, persistent=False)
        self.register_buffer("rope_sin_main", sin_m, persistent=False)

        self.apply(self._init_weights)
        # Near-zero residual bridge at init so early byte predictions stabilize immediately
        nn.init.normal_(self.main_to_dec.weight, std=0.01)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        B, L = idx.shape
        dev = idx.device
        x = self.byte_emb(idx)
        if dev.type == "cuda" and torch.is_autocast_enabled("cuda"):
            x = x.to(torch.get_autocast_dtype("cuda"))

        cos_e = self.rope_cos_enc[:L].unsqueeze(0).to(x.dtype)
        sin_e = self.rope_sin_enc[:L].unsqueeze(0).to(x.dtype)

        # 1. Byte Encoder
        for blk in self.enc_blocks:
            x = blk(x, cos=cos_e, sin=sin_e)
        h_enc = x

        # 2. Learned Dynamic Chunking Router
        p, b, ratio_loss = self.router(h_enc)
        # Chunk index per byte: 0 .. num_chunks_b - 1 (monotone increasing!)
        chunk_id = b.long().cumsum(dim=1) - 1  # (B, L)
        n_chunks_per_b = chunk_id[:, -1] + 1
        M = int(min(self.max_chunks, max(1, int(n_chunks_per_b.max().item()))))
        # Clamp rare overflow chunks safely into slot M-1
        chunk_id_c = chunk_id.clamp(max=M - 1)

        # Gather boundary representations into padded (B, M, D_enc)
        h_chunks = torch.zeros((B, M, self.d_enc), device=dev, dtype=h_enc.dtype)
        p_chunks = torch.ones((B, M), device=dev, dtype=torch.float32)
        for bi in range(B):
            pos_b = torch.nonzero(b[bi], as_tuple=False).squeeze(-1)[:M]
            k_b = pos_b.numel()
            h_chunks[bi, :k_b] = h_enc[bi, pos_b]
            p_chunks[bi, :k_b] = p[bi, pos_b]

        # 3. Heavy Main Latent Backbone over compressed chunks (4.5x shorter sequence!)
        z = self.enc_to_main(h_chunks)
        cos_m = self.rope_cos_main[:M].unsqueeze(0).to(z.dtype)
        sin_m = self.rope_sin_main[:M].unsqueeze(0).to(z.dtype)
        for blk in self.main_blocks:
            z = blk(z, cos=cos_m, sin=sin_m)
        z = self.main_to_dec(self.main_ln(z))

        # 4. Smooth Upsampler: causal 1-step boundary-weighted smoothing + scatter back to bytes + STE
        # z_smooth[k] = p_k * z[k] + (1 - p_k) * z[k-1] (fast parallel vectorized 2-tap smoothing!)
        z_prev = torch.cat((z[:, :1, :], z[:, :-1, :]), dim=1)
        pw = p_chunks.unsqueeze(-1).to(z.dtype)
        z_smooth = pw * z + (1.0 - pw) * z_prev

        gather_idx = chunk_id_c.unsqueeze(-1).expand(-1, -1, self.d_enc)
        z_up = torch.gather(z_smooth, dim=1, index=gather_idx)

        # Confidence-weighted Straight-Through Estimator so gradients train the boundary router!
        c = torch.where(b, p, 1.0 - p).unsqueeze(-1).to(z_up.dtype)
        ste = c + (1.0 - c).detach()
        h_dec = self.resid_proj(h_enc) + z_up * ste

        # 5. Byte Decoder + 257-way next-byte prediction
        for blk in self.dec_blocks:
            h_dec = blk(h_dec, cos=cos_e, sin=sin_e)
        logits = self.lm_head(self.ln_f(h_dec))

        metrics = {
            "ratio": float(L / max(n_chunks_per_b.float().mean().item(), 1.0)),
            "ratio_loss": float(ratio_loss.item()),
            "M": M,
        }
        if targets is None:
            return logits, metrics

        # Ignore BYTE_BOS targets so BPB is exact over UTF-8 content bytes only!
        tgt = torch.where(targets.eq(BYTE_BOS), torch.full_like(targets, -100), targets)
        ce_loss = F.cross_entropy(logits.float().reshape(-1, BYTE_VOCAB), tgt.reshape(-1), ignore_index=-100)
        metrics["ce_nats"] = float(ce_loss.item())
        metrics["bpb"] = float(ce_loss.item() / math.log(2.0))
        total_loss = ce_loss + (self.ratio_loss_weight * ratio_loss if self.training else 0.0)
        return total_loss, metrics


class ByteStreamLoader:
    """Streams raw UTF-8 byte windows (0..255 + BYTE_BOS=256) decoded directly from existing token shards."""

    def __init__(self, weights: Dict[str, float], batch_size: int, seq_len: int, seed: int = 42):
        self.weights = dict(weights)
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.rng = random.Random(seed)
        self.tok = MultiDomainTokenizer.from_directory(TOKENIZER_DIR)
        self.shards: Dict[str, List[np.memmap]] = {}
        for dom in PRETRAIN_DOMAINS:
            d_dir = os.path.join(TOKENS_DIR, dom)
            if os.path.isdir(d_dir):
                files = sorted(f for f in os.listdir(d_dir) if f.startswith("train_") and f.endswith(".bin"))
                self.shards[dom] = [np.memmap(os.path.join(d_dir, f), dtype=np.uint16, mode="r") for f in files]

    def set_weights(self, weights: Dict[str, float]) -> None:
        self.weights = dict(weights)

    def _sample_window(self, dom: str) -> np.ndarray:
        arr = self.rng.choice(self.shards[dom])
        n = len(arr)
        need = self.seq_len + 1
        out: List[int] = []
        pos = self.rng.randrange(0, max(1, n - 1600))
        while len(out) < need:
            sl = arr[pos : min(n, pos + 1400)]
            if len(sl) == 0:
                pos = 0
                continue
            pos += len(sl)
            # Decode chunk preserving BOS boundaries as BYTE_BOS
            cur_ids: List[int] = []
            for tid in sl.tolist():
                if tid == self.tok.bos_id:
                    if cur_ids:
                        out.extend(self.tok.enc.decode(cur_ids).encode("utf-8"))
                        cur_ids = []
                    out.append(BYTE_BOS)
                elif tid < 32752:
                    cur_ids.append(tid)
            if cur_ids:
                out.extend(self.tok.enc.decode(cur_ids).encode("utf-8"))
        return np.array(out[:need], dtype=np.int64)

    def next_batch(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        doms = list(self.weights.keys())
        probs = [self.weights[d] for d in doms]
        rows = [self._sample_window(self.rng.choices(doms, weights=probs, k=1)[0]) for _ in range(self.batch_size)]
        mat = torch.from_numpy(np.stack(rows, axis=0)).to(device, non_blocking=True)
        return mat[:, :-1].contiguous(), mat[:, 1:].contiguous()


@torch.no_grad()
def evaluate_hnet_bpb(model: ByteHNet, device: torch.device, batch_size: int = 8, eval_bytes_per_domain: int = 1_048_576) -> dict:
    """Exact UTF-8 Bits-Per-Byte across all 6 pinned validation domains (directly comparable to BPE!)."""
    model.eval()
    tok = MultiDomainTokenizer.from_directory(TOKENIZER_DIR)
    L = model.seq_len_bytes
    domain_bpb: Dict[str, float] = {}
    ratios: List[float] = []

    for dom in VAL_DOMAINS:
        val_p = os.path.join(TOKENS_DIR, dom, "val_0000.bin")
        arr = np.memmap(val_p, dtype=np.uint16, mode="r")
        # Decode first ~eval_bytes_per_domain bytes cleanly
        buf: List[int] = []
        cur_ids: List[int] = []
        for tid in arr[: min(len(arr), eval_bytes_per_domain // 2)].tolist():
            if tid == tok.bos_id:
                if cur_ids:
                    buf.extend(tok.enc.decode(cur_ids).encode("utf-8"))
                    cur_ids = []
                buf.append(BYTE_BOS)
            elif tid < 32752:
                cur_ids.append(tid)
            if len(buf) >= eval_bytes_per_domain + L + 1:
                break
        if cur_ids:
            buf.extend(tok.enc.decode(cur_ids).encode("utf-8"))

        n_win = min(len(buf) // (L + 1), eval_bytes_per_domain // L)
        total_nats = 0.0
        total_bytes = 0
        for s in range(0, n_win, batch_size):
            e = min(n_win, s + batch_size)
            rows = [buf[i * (L + 1) : (i + 1) * (L + 1)] for i in range(s, e)]
            mat = torch.tensor(rows, dtype=torch.long, device=device)
            x, y = mat[:, :-1], mat[:, 1:]
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss, m = model(x, y)
            valid_b = int(y.ne(BYTE_BOS).sum().item())
            total_nats += m["ce_nats"] * valid_b
            total_bytes += valid_b
            ratios.append(m["ratio"])
        domain_bpb[dom] = round(total_nats / (math.log(2.0) * max(total_bytes, 1)), 6)

    w_sum = sum(VAL_COMPOSITE_WEIGHTS[d] for d in VAL_DOMAINS)
    comp = sum(domain_bpb[d] * VAL_COMPOSITE_WEIGHTS[d] for d in VAL_DOMAINS) / w_sum
    model.train()
    return {
        "composite_bpb": round(comp, 6),
        "domain_bpb": domain_bpb,
        "mean_chunk_ratio": round(sum(ratios) / max(len(ratios), 1), 3),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="1-Stage Byte-Level H-Net Pretraining Probe")
    p.add_argument("--run-name", type=str, default="v44_hnet_byte_iso600")
    p.add_argument("--out-dir", type=str, default="runs")
    p.add_argument("--seq-len-bytes", type=int, default=4096)
    p.add_argument("--micro-batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=32)  # 8 * 32 * 4096 = 1.048M bytes/step (~262k BPE tok eq!)
    p.add_argument("--max-steps", type=int, default=600)
    p.add_argument("--muon-lr", type=float, default=0.025)
    p.add_argument("--target-ratio", type=float, default=4.5)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.set_float32_matmul_precision("high")

    model = ByteHNet(seq_len_bytes=args.seq_len_bytes, target_ratio=args.target_ratio).to(dev)
    print(
        f"=== Byte H-Net: {args.run_name} | params={model.num_parameters()/1e6:.2f}M | "
        f"batch={args.micro_batch_size*args.grad_accum*args.seq_len_bytes/1e6:.2f}MB/step ===",
        flush=True,
    )

    opt = build_muon_adamw(
        model,
        muon_lr=args.muon_lr,
        muon_wd=0.0,
        embed_lr=0.008,
        scalar_lr=0.003,
        use_compile=(dev.type == "cuda"),
        hyperball=True,
    )
    loader = ByteStreamLoader(STAGE1_WEIGHTS, args.micro_batch_size, args.seq_len_bytes, seed=args.seed)
    in_s2 = False
    t0 = time.time()
    bytes_per_step = args.micro_batch_size * args.grad_accum * args.seq_len_bytes

    for step in range(1, args.max_steps + 1):
        prog = step / args.max_steps
        if not in_s2 and prog >= 0.8:
            loader.set_weights(STAGE2_WEIGHTS)
            in_s2 = True
            print(f"[step {step:4d}] Entering Stage 2 cooldown", flush=True)
        lr_mult = min(1.0, step / max(1, int(0.05 * args.max_steps))) * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * lr_mult

        opt.zero_grad(set_to_none=True)
        bpb_acc = 0.0
        rat_acc = 0.0
        for _ in range(args.grad_accum):
            x, y = loader.next_batch(dev)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                loss, m = model(x, y)
            (loss / args.grad_accum).backward()
            bpb_acc += m["bpb"] / args.grad_accum
            rat_acc += m["ratio"] / args.grad_accum
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()

        if step == 1 or step % 20 == 0 or step == args.max_steps:
            elapsed = time.time() - t0
            bps = (step * bytes_per_step) / max(elapsed, 1e-6)
            print(
                f"step {step:4d}/{args.max_steps} | {'S2' if in_s2 else 'S1'} | bpb {bpb_acc:.4f} | "
                f"chunk_ratio {rat_acc:.2f} | gnorm {gnorm:.2f} | {bps/1e6:.2f} MB/s | {elapsed:.1f}s",
                flush=True,
            )

    res = evaluate_hnet_bpb(model, dev)
    print(f"=== Byte H-Net Validation BPB ===", flush=True)
    print(f"  composite_bpb    : {res['composite_bpb']:.6f}", flush=True)
    print(f"  mean_chunk_ratio : {res['mean_chunk_ratio']:.3f} bytes/chunk", flush=True)
    for d, v in res["domain_bpb"].items():
        print(f"  val_{d:8s}     : {v:.6f}", flush=True)

    save_dir = os.path.join(args.out_dir, args.run_name)
    os.makedirs(save_dir, exist_ok=True)
    json.dump({"args": vars(args), "eval": res, "elapsed_s": round(time.time() - t0, 1)}, open(os.path.join(save_dir, "summary.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
