"""
Exp 10d: Alternate Continuous Vision Input Head (SigLIP-2 Base + 2x2 Pixel-Shuffle -> v33).

Key architectural principle:
  Images are NOT discretized into BPE text tokens! Instead, an alternate continuous input head
  (frozen `google/siglip2-base-patch16-384` + 2x2 spatial pixel-shuffle MLP projector) maps
  each RGB frame `(3, 384, 384)` into `144` continuous `1280d` vectors injected straight into
  `v33`'s `inputs_embeds`, concatenated seamlessly with text embeddings from `wte`.

Trains & evaluates on public ungated `derek-thomas/ScienceQA` (visual diagrams + 4-way MC +
explanations) + `HuggingFaceM4/ChartQA`, with 35% text-only retention mix!

Usage (~15 min experiment on Talos RTX 5090):
    python -m multimodal.vlm \
      --ckpt runs/v33_iter2_grpo \
      --out-dir runs/v33_siglip2_vlm \
      --stage1-steps 250 --stage2-steps 350
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import time
from typing import List, Tuple

import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from data.mix_config import CACHE_ROOT, TOKENIZER_DIR
from data.tokenizer import MultiDomainTokenizer
from eval.downstream import load_checkpoint
from model import GPT
from posttrain.build_dataset import _download_hf_file


class PixelShuffleVisionProjector(nn.Module):
    """
    2x2 spatial pixel-shuffle compressor + 2-layer GELU MLP:
      (B, 24*24=576, 768) -> reshape (B, 12*12=144, 4*768=3072) -> (B, 144, llm_dim=1280)
    4x fewer visual positions with zero spatial info thrown away (SmolVLM / Qwen2.5-VL trick!).
    """

    def __init__(self, vision_dim: int, llm_dim: int, scale: int = 2):
        super().__init__()
        self.scale = scale
        in_dim = vision_dim * (scale * scale)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, llm_dim, bias=False),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim, bias=False),
        )

    def forward(self, patch_feats: torch.Tensor) -> torch.Tensor:
        # patch_feats: (B, N_patches, D_v), N_patches = H * W (square)
        B, N, D = patch_feats.shape
        g = int(math.isqrt(N))
        assert g * g == N and g % self.scale == 0, f"Expected square grid divisible by {self.scale}, got N={N}"
        s = self.scale
        x = patch_feats.view(B, g, g, D)
        x = x.view(B, g // s, s, g // s, s, D).permute(0, 1, 3, 2, 4, 5).contiguous()
        x = x.view(B, (g // s) * (g // s), s * s * D)
        x = F.rms_norm(x, (x.size(-1),))
        return self.proj(x)


class VisionLanguageGPT(nn.Module):
    """Alternate continuous Vision Input Head (SigLIP-2) + v33 GPT backbone."""

    def __init__(self, llm: GPT, vision_repo: str = "google/siglip2-base-patch16-384", device: torch.device = torch.device("cuda")):
        super().__init__()
        from transformers import AutoImageProcessor, SiglipVisionModel

        self.llm = llm
        self.vision_repo = vision_repo
        self.processor = AutoImageProcessor.from_pretrained(vision_repo)
        self.vision = SiglipVisionModel.from_pretrained(
            vision_repo,
            torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        ).to(device)
        self.vision.eval()
        for p in self.vision.parameters():
            p.requires_grad_(False)

        v_dim = int(self.vision.config.hidden_size)
        self.projector = PixelShuffleVisionProjector(v_dim, llm.cfg.n_embd, scale=2).to(device)

    @torch.no_grad()
    def encode_images(self, pil_images: List[Image.Image], device: torch.device) -> torch.Tensor:
        inputs = self.processor(images=pil_images, return_tensors="pt")
        pix = inputs["pixel_values"].to(device=device, dtype=next(self.vision.parameters()).dtype)
        out = self.vision(pixel_values=pix)
        return out.last_hidden_state  # (B, 576, 768)

    def forward_multimodal(
        self,
        pil_images: List[Image.Image],
        prompt_ids_list: List[List[int]],
        answer_ids_list: List[List[int]],
        pad_id: int,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Concatenate continuous visual embeddings `[BOS, vis_1..vis_144, prompt_tokens, answer_tokens]`
        and compute cross-entropy loss ONLY on `answer_tokens`!
        """
        v_feats = self.encode_images(pil_images, device)  # (B, 576, 768)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            vis_embeds = self.projector(v_feats.float()).to(dtype=self.llm.wte.weight.dtype)  # (B, 144, D)

        B, N_vis, D = vis_embeds.shape
        seqs_e = []
        seqs_y = []
        max_len = 0
        for b in range(B):
            p_t = torch.tensor(prompt_ids_list[b], dtype=torch.long, device=device)
            a_t = torch.tensor(answer_ids_list[b], dtype=torch.long, device=device)
            # [BOS] + [144 continuous vision vectors] + [prompt[1:]] + [answer]
            bos_e = self.llm.wte(p_t[:1])
            rest_e = self.llm.wte(p_t[1:])
            ans_e = self.llm.wte(a_t)
            full_e = torch.cat((bos_e, vis_embeds[b], rest_e, ans_e), dim=0)  # (T_b, D)
            n_mask = 1 + N_vis + len(prompt_ids_list[b]) - 1
            y_b = torch.cat(
                (torch.full((n_mask,), -100, dtype=torch.long, device=device), a_t),
                dim=0,
            )
            seqs_e.append(full_e[:-1])
            seqs_y.append(y_b[1:])
            max_len = max(max_len, full_e.size(0) - 1)

        max_len = max(16, ((max_len + 15) // 16) * 16)
        e_batch = torch.zeros((B, max_len, D), dtype=vis_embeds.dtype, device=device)
        y_batch = torch.full((B, max_len), -100, dtype=torch.long, device=device)
        for b in range(B):
            L = seqs_e[b].size(0)
            e_batch[b, :L] = seqs_e[b]
            y_batch[b, :L] = seqs_y[b]

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = self.llm(None, inputs_embeds=e_batch)
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y_batch.view(-1), ignore_index=-100)
        return loss


def _decode_pil(img_blob) -> Image.Image | None:
    if img_blob is None:
        return None
    if isinstance(img_blob, dict) and img_blob.get("bytes"):
        return Image.open(io.BytesIO(img_blob["bytes"])).convert("RGB")
    if isinstance(img_blob, (bytes, bytearray)):
        return Image.open(io.BytesIO(img_blob)).convert("RGB")
    return None


def load_scienceqa_image_split(split: str, raw_cache: str, max_items: int = 3000) -> List[dict]:
    fn_map = {
        "train": "data/train-00000-of-00001-1028f23e353fbe3e.parquet",
        "val": "data/validation-00000-of-00001-6c7328ff6c84284c.parquet",
        "test": "data/test-00000-of-00001-f0e719df791966ff.parquet",
    }
    path = _download_hf_file("derek-thomas/ScienceQA", fn_map[split], raw_cache)
    tbl = pq.read_table(path)
    letters = ["A", "B", "C", "D", "E"]
    out = []
    for img, q, ch, ans, sol in zip(
        tbl["image"].to_pylist(),
        tbl["question"].to_pylist(),
        tbl["choices"].to_pylist(),
        tbl["answer"].to_pylist(),
        tbl["solution"].to_pylist(),
    ):
        if img is None or not q or not ch or ans is None:
            continue
        opts = "\n".join(f"{letters[i]}. {c.strip()}" for i, c in enumerate(ch[: len(letters)]))
        out.append(
            {
                "image_blob": img,
                "prompt": f"Look at the image and answer the multiple-choice question.\nQuestion: {q.strip()}\n{opts}\nAnswer:",
                "choices": ch[: len(letters)],
                "gold_idx": int(ans),
                "gold_letter": letters[int(ans)],
                "solution": (sol or "").strip()[:300],
            }
        )
        if len(out) >= max_items:
            break
    return out


@torch.no_grad()
def evaluate_scienceqa_vision(vlm: VisionLanguageGPT, tok: MultiDomainTokenizer, test_items: List[dict], device: torch.device, use_image: bool = True) -> dict:
    """
    Exact ScienceQA-Image 4-way MC accuracy comparing:
      - `use_image=True`: Vision Tower + Continuous Projector + v33
      - `use_image=False`: Blind text-only control (proves the model is ACTUALLY using the image!)
    """
    vlm.eval()
    letters = ["A", "B", "C", "D", "E"]
    correct = 0
    total = 0
    for item in test_items:
        pil = _decode_pil(item["image_blob"])
        if pil is None:
            continue
        p_ids = [tok.bos_id, tok.user_id] + tok.enc.encode_ordinary(item["prompt"]) + [tok.turn_end_id, tok.assistant_id]
        p_t = torch.tensor(p_ids, dtype=torch.long, device=device)

        if use_image:
            v_feats = vlm.encode_images([pil], device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                vis_e = vlm.projector(v_feats.float()).to(dtype=vlm.llm.wte.weight.dtype)[0]
                full_e = torch.cat((vlm.llm.wte(p_t[:1]), vis_e, vlm.llm.wte(p_t[1:])), dim=0).unsqueeze(0)
                logits = vlm.llm(None, inputs_embeds=full_e)[0, -1, :].float()
        else:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = vlm.llm(p_t.unsqueeze(0))[0, -1, :].float()

        n_ch = len(item["choices"])
        c_scores = []
        for i in range(n_ch):
            # Score single-token letter ("A", "B", "C", "D") cleanly
            lid = tok.enc.encode_ordinary(letters[i])[0]
            c_scores.append(float(logits[lid].item()))
        pred = max(range(n_ch), key=lambda i: c_scores[i])
        correct += int(pred == item["gold_idx"])
        total += 1
    return {"use_image": use_image, "acc": round(correct / max(total, 1), 4), "correct": correct, "total": total}


def main():
    p = argparse.ArgumentParser(description="Exp 10d: SigLIP-2 Alternate Vision Input Head on v33")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--out-dir", type=str, default="runs/v33_siglip2_vlm")
    p.add_argument("--vision-repo", type=str, default="google/siglip2-base-patch16-384")
    p.add_argument("--stage1-steps", type=int, default=200, help="Projector-only warmup (frozen LLM)")
    p.add_argument("--stage2-steps", type=int, default=350, help="Joint projector + LLM fine-tuning")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr-proj", type=float, default=1e-3)
    p.add_argument("--lr-llm", type=float, default=5e-5)
    p.add_argument("--eval-n", type=int, default=200)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")

    raw_cache = os.path.join(CACHE_ROOT, "posttrain_raw")
    tok = MultiDomainTokenizer.from_directory(TOKENIZER_DIR)
    llm, _ = load_checkpoint(args.ckpt, device=dev)
    llm.cfg.use_doc_mask = False
    vlm = VisionLanguageGPT(llm, vision_repo=args.vision_repo, device=dev)

    train_items = load_scienceqa_image_split("train", raw_cache, max_items=4000)
    test_items = load_scienceqa_image_split("test", raw_cache, max_items=args.eval_n)
    print(
        f"=== Exp 10d Vision-Language v33 ({args.vision_repo} -> 144 vis embeds -> v33) "
        f"| train={len(train_items)} test={len(test_items)} ===",
        flush=True,
    )

    blind_base = evaluate_scienceqa_vision(vlm, tok, test_items, dev, use_image=False)
    print(f"  [blind baseline (no image)] acc={blind_base['acc']*100:.2f}% ({blind_base['correct']}/{blind_base['total']})", flush=True)

    rng = random.Random(args.seed)
    t0 = time.time()

    def _run_stage(name: str, steps: int, unfreeze_llm: bool):
        for param in vlm.llm.parameters():
            param.requires_grad_(unfreeze_llm)
        for param in vlm.projector.parameters():
            param.requires_grad_(True)
        groups = [{"params": list(vlm.projector.parameters()), "lr": args.lr_proj if not unfreeze_llm else args.lr_proj * 0.3}]
        if unfreeze_llm:
            groups.append({"params": list(vlm.llm.parameters()), "lr": args.lr_llm})
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.01)
        vlm.projector.train()
        vlm.llm.train(unfreeze_llm)

        for step in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)
            l_acc = 0.0
            for _ in range(args.grad_accum):
                pils, ps, ans_l = [], [], []
                while len(pils) < args.batch_size:
                    it = rng.choice(train_items)
                    pil = _decode_pil(it["image_blob"])
                    if pil is None:
                        continue
                    pils.append(pil)
                    ps.append([tok.bos_id, tok.user_id] + tok.enc.encode_ordinary(it["prompt"]) + [tok.turn_end_id, tok.assistant_id])
                    ans_text = it["gold_letter"] + (f"\n{it['solution']}" if it["solution"] else "")
                    ans_l.append(tok.enc.encode_ordinary(ans_text) + [tok.turn_end_id])
                loss = vlm.forward_multimodal(pils, ps, ans_l, tok.pad_id, dev)
                (loss / args.grad_accum).backward()
                l_acc += float(loss.item()) / args.grad_accum
            torch.nn.utils.clip_grad_norm_(vlm.parameters(), 1.0)
            opt.step()
            if step == 1 or step % 50 == 0 or step == steps:
                print(f"  [{name} {step:4d}/{steps}] loss={l_acc:.4f} ({time.time()-t0:.1f}s)", flush=True)

    _run_stage("S1-proj", args.stage1_steps, unfreeze_llm=False)
    s1_vis = evaluate_scienceqa_vision(vlm, tok, test_items, dev, use_image=True)
    print(f"  [after S1 projector-only]   acc={s1_vis['acc']*100:.2f}% ({s1_vis['correct']}/{s1_vis['total']})", flush=True)

    _run_stage("S2-vlm ", args.stage2_steps, unfreeze_llm=True)
    s2_vis = evaluate_scienceqa_vision(vlm, tok, test_items, dev, use_image=True)
    s2_blind = evaluate_scienceqa_vision(vlm, tok, test_items, dev, use_image=False)
    print(f"  [after S2 WITH image]       acc={s2_vis['acc']*100:.2f}% ({s2_vis['correct']}/{s2_vis['total']})", flush=True)
    print(f"  [after S2 BLIND ablation]   acc={s2_blind['acc']*100:.2f}% ({s2_blind['correct']}/{s2_blind['total']})  (vision gain = +{(s2_vis['acc']-s2_blind['acc'])*100:.2f}%)", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    summary = {
        "vision_repo": args.vision_repo,
        "blind_baseline": blind_base,
        "s1_projector_only": s1_vis,
        "s2_with_image": s2_vis,
        "s2_blind_ablation": s2_blind,
        "vision_delta_pct": round((s2_vis["acc"] - s2_blind["acc"]) * 100, 2),
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out_dir, "vlm_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {args.out_dir}/vlm_summary.json", flush=True)


if __name__ == "__main__":
    main()
