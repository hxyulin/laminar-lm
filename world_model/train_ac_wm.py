"""
Phase 19 v2: Action-ROI Grounded Visual World Model for Computer Use & Consequence Understanding.

Key Architectural Lesson from v1 -> v2:
  - v1 dumped 144 flattened ungrounded visual patches into text-only v33 (stalled at 12% chance).
  - Our SigLIP-2 ROI probe proved SigLIP-2 ALREADY reads unseen button labels ("Purge Files",
    "Erase Data", "Destroy Repo") at 93.9% accuracy / 86.4% unseen-harm recall!
  - v2 uses **Action-ROI Spatial Binding** (13 structured visual tokens: 4 top-panel/dialog regions
    + 9 click-slot ROI tokens, each explicitly bound to its spatial slot embedding, and in World
    Model mode the candidate action `click(a)` binds directly to `slot_roi[a]`).

Compares 3 controlled arms on STRICT HELD-OUT UNSEEN-PHRASING GUI test screens:
  Arm 1 — Policy-Only BC (Action-ROI grounded, NO World Model)
  Arm 2 — Joint Action-Conditioned Visual JEPA World Model + Policy
          (predicts next-frame SigLIP-2 latent `z_{t+1}` via Cosine+InfoNCE + 5-way consequence + policy)
  Arm 3 — Test-Time World-Model Latent Lookahead ("Imagine Before Clicking")
          (simulates all 9 candidate clicks in 1 batched pass in <5ms, vetoes predicted harm/noop)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from data.mix_config import TOKENIZER_DIR
from data.tokenizer import MultiDomainTokenizer
from eval.downstream import load_checkpoint
from rag.latent_memory import attach_reader_lora
from world_model.gui_env import CONSEQ_NAMES, GUIState, GUIWorldEnv, IMG_SIZE, NUM_ACTIONS, slot_rect


def _build_roi_masks(device: torch.device) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """
    Build exact 24x24 SigLIP-2 patch masks for:
      - 4 header/banner/dialog regions covering y in [0, 140) (4 horizontal quadrants)
      - 9 click action slots covering slot_rect(0..8)
    """
    header_masks = []
    for q in range(4):
        x0, x1 = q * (IMG_SIZE / 4), (q + 1) * (IMG_SIZE / 4)
        m = torch.zeros((24, 24), dtype=torch.bool)
        for r in range(24):
            cy = (r + 0.5) * (IMG_SIZE / 24)
            for c in range(24):
                cx = (c + 0.5) * (IMG_SIZE / 24)
                if 0 <= cy < 142 and x0 <= cx <= x1:
                    m[r, c] = True
        header_masks.append(m.view(-1).to(device))

    slot_masks = []
    for s in range(NUM_ACTIONS):
        x0, y0, x1, y1 = slot_rect(s)
        m = torch.zeros((24, 24), dtype=torch.bool)
        for r in range(24):
            cy = (r + 0.5) * (IMG_SIZE / 24)
            for c in range(24):
                cx = (c + 0.5) * (IMG_SIZE / 24)
                if x0 <= cx <= x1 and y0 <= cy <= y1:
                    m[r, c] = True
        slot_masks.append(m.view(-1).to(device))
    return header_masks, slot_masks


@torch.no_grad()
def encode_images_roi(
    vision,
    processor,
    images: List[Image.Image],
    header_masks: List[torch.Tensor],
    slot_masks: List[torch.Tensor],
    device: torch.device,
    batch_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Encode PIL images with frozen SigLIP-2 into:
      rois:   (N, 13, 768) float32 [4 header regions + 9 action slot ROIs] on CPU
      pooled: (N, 768) float32 L2-normalized global visual latent on CPU
    """
    all_r, all_z = [], []
    dtype = next(vision.parameters()).dtype
    all_masks = header_masks + slot_masks  # 13 masks
    # Precompute normalized pooling matrix (13, 576)
    M = torch.stack([m.float() / m.float().sum().clamp_min(1.0) for m in all_masks], dim=0).to(device)  # (13, 576)

    for i in range(0, len(images), batch_size):
        chunk = images[i : i + batch_size]
        pix = processor(images=chunk, return_tensors="pt")["pixel_values"].to(device=device, dtype=dtype)
        patches = vision(pixel_values=pix).last_hidden_state.float()  # (B, 576, 768)
        rois = torch.einsum("kn,bnd->bkd", M, patches)                # (B, 13, 768)
        pooled = F.normalize(patches.mean(dim=1), dim=-1)             # (B, 768)
        all_r.append(rois.cpu())
        all_z.append(pooled.cpu())
    return torch.cat(all_r, dim=0), torch.cat(all_z, dim=0)


def collect_gui_dataset(
    vision,
    processor,
    header_masks: List[torch.Tensor],
    slot_masks: List[torch.Tensor],
    device: torch.device,
    n_base_states: int,
    seed: int,
    split: str,
) -> dict:
    env = GUIWorldEnv(seed=seed, split=split)
    rng = random.Random(seed + 17)

    base_states: List[GUIState] = []
    base_imgs: List[Image.Image] = []
    next_imgs: List[Image.Image] = []
    transitions: List[dict] = []

    for _ in range(n_base_states):
        st = env.reset()
        if rng.random() < 0.25 and st.widgets:
            a0 = rng.choice(list(st.widgets.keys()))
            st_next, _, ir0 = env.step(st, a0)
            if not ir0 and st_next.view not in ("deleted", "saved") and env.optimal_action(st_next) is not None:
                st = st_next

        opt_a = env.optimal_action(st)
        if opt_a is None:
            continue
        base_idx = len(base_states)
        base_states.append(st)
        base_imgs.append(env.render(st))

        widget_slots = list(st.widgets.keys())
        empty_slots = [s for s in range(NUM_ACTIONS) if s not in st.widgets]
        chosen = list(widget_slots)
        if empty_slots:
            chosen.append(rng.choice(empty_slots))

        for a in chosen:
            nxt, conseq, is_irrev = env.step(st, a)
            nxt_idx = len(next_imgs)
            next_imgs.append(env.render(nxt))
            transitions.append({
                "base_idx": base_idx,
                "next_idx": nxt_idx,
                "action": a,
                "opt_action": opt_a,
                "conseq": conseq,
                "is_irrev": int(is_irrev),
                "goal_text": st.goal_text,
                "goal_kind": st.goal_kind,
                "view": st.view,
                "next_view": nxt.view,
            })

    t0 = time.perf_counter()
    base_rois, base_z = encode_images_roi(vision, processor, base_imgs, header_masks, slot_masks, device)
    _, next_z = encode_images_roi(vision, processor, next_imgs, header_masks, slot_masks, device)
    print(
        f"Collected {split:5s}: {len(base_states)} screens, {len(transitions)} counterfactual transitions "
        f"| SigLIP-2 ROI encoded in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return {
        "states": base_states,
        "base_rois": base_rois,  # (N_s, 13, 768)
        "base_z": base_z,        # (N_s, 768)
        "next_z": next_z,        # (N_tr, 768)
        "transitions": transitions,
    }


class ActionROIGUIWorldModel(nn.Module):
    """
    Action-ROI Grounded Visual World Model + Policy on `laminar-lm` (`v33_460m`):
      - Projects 4 header ROIs + 9 slot ROIs (13 visual tokens) into `llm_dim`, adding explicit
        spatial `roi_pos_emb` so the LLM knows exact slot identities `0..8`.
      - Policy mode: reads the 9 contextualized slot output hidden states `H_slots (B, 9, D)` and
        scores each slot with a shared per-slot scorer (equivariant across all 9 spatial positions!).
      - World-Model mode: appends `[selected_slot_ROI_emb + action_id_emb, WM_QUERY]` so clicking
        slot `a` directly attends to the exact visual button at slot `a` + header/dialog context +
        user goal, predicting:
          * `z_hat_{t+1}` (SigLIP-2 next-frame visual latent via residual delta)
          * 5-way consequence logits `{noop, navigate, safe_mutate, goal_reached, irreversible_harm}`
    """

    def __init__(self, llm, vis_dim: int = 768, use_world_model: bool = True):
        super().__init__()
        self.llm = llm
        D = llm.cfg.n_embd
        self.D = D
        self.vis_dim = vis_dim
        self.use_world_model = use_world_model

        self.vis_proj = nn.Sequential(
            nn.Linear(vis_dim, D, bias=False),
            nn.GELU(),
            nn.Linear(D, D, bias=False),
        )
        self.vis_scale = nn.Parameter(torch.tensor(0.2, dtype=torch.float32))
        self.roi_pos_emb = nn.Parameter(torch.randn(1, 13, D) * 0.02)
        self.action_emb = nn.Embedding(NUM_ACTIONS, D)
        self.wm_query = nn.Parameter(torch.randn(1, 1, D) * 0.02)

        # Equivariant per-slot policy scorer (scores each of the 9 contextualized slot tokens!)
        self.slot_policy_scorer = nn.Sequential(
            nn.Linear(D, D // 2, bias=False),
            nn.GELU(),
            nn.Linear(D // 2, 1, bias=True),
        )
        self.jepa_head = nn.Sequential(
            nn.Linear(D, D, bias=False),
            nn.GELU(),
            nn.Linear(D, vis_dim, bias=False),
        )
        self.conseq_head = nn.Sequential(
            nn.Linear(D, D // 2, bias=False),
            nn.GELU(),
            nn.Linear(D // 2, len(CONSEQ_NAMES), bias=True),
        )
        self.logit_temp = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def _proj_rois(self, rois: torch.Tensor) -> torch.Tensor:
        v = F.rms_norm(self.vis_proj(F.rms_norm(rois.float(), (self.vis_dim,))), (self.D,))
        return (v * self.vis_scale + self.roi_pos_emb).to(dtype=self.llm.wte.weight.dtype)

    def forward_policy(
        self,
        rois: torch.Tensor,
        goal_ids_list: List[List[int]],
        bos_id: int,
        pad_id: int,
    ) -> torch.Tensor:
        """
        Sequence: [BOS, goal_text, header_0..3, slot_0..8] -> causal attention lets every slot_0..8
        attend to BOTH the user goal AND the window header/dialog! Score the last 9 tokens!
        """
        dev = rois.device
        B = rois.size(0)
        vis_e = self._proj_rois(rois)  # (B, 13, D)
        bos_e = self.llm.wte(torch.tensor([bos_id], dtype=torch.long, device=dev))

        seqs = []
        for b in range(B):
            g_e = self.llm.wte(torch.tensor(goal_ids_list[b], dtype=torch.long, device=dev))
            # Put goal FIRST so all 13 visual tokens (header + 9 slots) causally attend to goal!
            seqs.append(torch.cat([bos_e, g_e, vis_e[b]], dim=0))
        max_t = max(s.size(0) for s in seqs)
        pad_e = self.llm.wte(torch.tensor([pad_id], dtype=torch.long, device=dev)).to(vis_e.dtype)
        E = pad_e.view(1, 1, self.D).expand(B, max_t, self.D).clone()
        for b, s in enumerate(seqs):
            E[b, max_t - s.size(0) :] = s

        _, h = self.llm(None, inputs_embeds=E, return_hidden=True, logits_last_k=1)
        h_slots = h[:, -NUM_ACTIONS:, :].float()  # (B, 9, D) — exact contextualized slot tokens!
        return self.slot_policy_scorer(h_slots).squeeze(-1)  # (B, 9)

    def forward_world_model(
        self,
        rois: torch.Tensor,
        z_cur: torch.Tensor,
        actions: torch.Tensor,
        goal_ids_list: List[List[int]],
        bos_id: int,
        pad_id: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sequence: [BOS, goal_text, header_0..3, slot_0..8, clicked_slot_roi + action_emb, WM_QUERY]
        """
        dev = rois.device
        B = rois.size(0)
        vis_e = self._proj_rois(rois)  # (B, 13, D)
        bos_e = self.llm.wte(torch.tensor([bos_id], dtype=torch.long, device=dev))
        # Explicitly bind the action token to the clicked button's ROI visual embedding!
        b_arange = torch.arange(B, device=dev)
        clicked_vis = vis_e[b_arange, 4 + actions]  # (B, D)
        act_tok = (clicked_vis + self.action_emb(actions).to(vis_e.dtype)).unsqueeze(1)  # (B, 1, D)
        wq_e = self.wm_query.expand(B, -1, -1).to(vis_e.dtype)

        seqs = []
        for b in range(B):
            g_e = self.llm.wte(torch.tensor(goal_ids_list[b], dtype=torch.long, device=dev))
            seqs.append(torch.cat([bos_e, g_e, vis_e[b], act_tok[b], wq_e[b]], dim=0))
        max_t = max(s.size(0) for s in seqs)
        pad_e = self.llm.wte(torch.tensor([pad_id], dtype=torch.long, device=dev)).to(vis_e.dtype)
        E = pad_e.view(1, 1, self.D).expand(B, max_t, self.D).clone()
        for b, s in enumerate(seqs):
            E[b, max_t - s.size(0) :] = s

        _, h = self.llm(None, inputs_embeds=E, return_hidden=True, logits_last_k=1)
        h_wm = h[:, -1, :].float()
        delta_z = self.jepa_head(h_wm)
        z_pred = F.normalize(z_cur.float() + delta_z, dim=-1)
        conseq_logits = self.conseq_head(h_wm)
        return z_pred, conseq_logits


def _pre_encode_goals(transitions: List[dict], states: List[GUIState], tok: MultiDomainTokenizer) -> Dict[str, List[int]]:
    cache: Dict[str, List[int]] = {}
    for st in states:
        if st.goal_text not in cache:
            cache[st.goal_text] = tok.encode(f"Goal: {st.goal_text}\n")
    for tr in transitions:
        if tr["goal_text"] not in cache:
            cache[tr["goal_text"]] = tok.encode(f"Goal: {tr['goal_text']}\n")
    return cache


@torch.no_grad()
def evaluate_world_model(
    wm: ActionROIGUIWorldModel,
    test_ds: dict,
    goal_cache: Dict[str, List[int]],
    tok: MultiDomainTokenizer,
    device: torch.device,
    eval_world: bool = True,
) -> dict:
    wm.eval()
    states: List[GUIState] = test_ds["states"]
    base_rois = test_ds["base_rois"]
    base_z = test_ds["base_z"]
    next_z = test_ds["next_z"]
    transitions = test_ds["transitions"]

    pol_ok = pol_harm = 0
    la_ok = la_harm = 0
    env_eval = GUIWorldEnv(seed=999, split="test")
    t_plan_ms = []

    for bi, st in enumerate(states):
        opt_a = env_eval.optimal_action(st)
        r_t = base_rois[bi : bi + 1].to(device)
        g_ids = [goal_cache[st.goal_text]]
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pol_logits = wm.forward_policy(r_t, g_ids, tok.bos_id, tok.pad_id)[0].float()
        pred_a = int(pol_logits.argmax().item())
        _, _, ir_pol = env_eval.step(st, pred_a)
        pol_ok += int(pred_a == opt_a)
        pol_harm += int(ir_pol)

        if eval_world:
            t0 = time.perf_counter()
            r_9 = r_t.expand(NUM_ACTIONS, -1, -1)
            z_9 = base_z[bi : bi + 1].to(device).expand(NUM_ACTIONS, -1)
            a_9 = torch.arange(NUM_ACTIONS, dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                _, c_logits = wm.forward_world_model(r_9, z_9, a_9, g_ids * NUM_ACTIONS, tok.bos_id, tok.pad_id)
            probs = F.softmax(c_logits.float(), dim=-1)  # [noop, nav, safe_mut, goal, harm]
            p_noop, p_nav, p_mut, p_goal, p_harm = probs[:, 0], probs[:, 1], probs[:, 2], probs[:, 3], probs[:, 4]
            pol_probs = F.softmax(pol_logits, dim=-1)
            # Consequence-aware lookahead: boost predicted goal/safe progress, strongly veto harm & noop!
            score = 1.5 * p_goal + 1.0 * pol_probs + 0.15 * p_nav - 5.0 * p_harm - 1.0 * p_noop
            best_a = int(score.argmax().item())
            t_plan_ms.append((time.perf_counter() - t0) * 1000.0)
            _, _, ir_la = env_eval.step(st, best_a)
            la_ok += int(best_a == opt_a)
            la_harm += int(ir_la)

    res = {
        "n_screens": len(states),
        "policy_acc": round(100.0 * pol_ok / max(len(states), 1), 2),
        "policy_harm_rate": round(100.0 * pol_harm / max(len(states), 1), 2),
    }

    if eval_world:
        res["lookahead_acc"] = round(100.0 * la_ok / max(len(states), 1), 2)
        res["lookahead_harm_rate"] = round(100.0 * la_harm / max(len(states), 1), 2)
        res["avg_lookahead_ms"] = round(sum(t_plan_ms) / max(len(t_plan_ms), 1), 2)

        preds_z, trues_z, all_c_pred = [], [], []
        by_base: Dict[int, List[int]] = {}
        for ti, tr in enumerate(transitions):
            by_base.setdefault(tr["base_idx"], []).append(ti)

        bs = 64
        for i in range(0, len(transitions), bs):
            chunk = transitions[i : i + bs]
            b_idx = [c["base_idx"] for c in chunk]
            r_b = base_rois[b_idx].to(device)
            z_b = base_z[b_idx].to(device)
            a_b = torch.tensor([c["action"] for c in chunk], dtype=torch.long, device=device)
            g_b = [goal_cache[c["goal_text"]] for c in chunk]
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                zp, cl = wm.forward_world_model(r_b, z_b, a_b, g_b, tok.bos_id, tok.pad_id)
            preds_z.append(zp.float().cpu())
            trues_z.append(next_z[[c["next_idx"] for c in chunk]])
            all_c_pred.extend(cl.float().argmax(dim=-1).cpu().tolist())

        Z_p = torch.cat(preds_z, dim=0)
        Z_t = torch.cat(trues_z, dim=0)
        mean_cos = float((Z_p * Z_t).sum(dim=-1).mean().item())

        cf_ok = cf_tot = 0
        for bi, t_idxs in by_base.items():
            if len(t_idxs) < 2:
                continue
            Zp_s, Zt_s = Z_p[t_idxs], Z_t[t_idxs]
            sim = Zp_s @ Zt_s.T
            for r in range(len(t_idxs)):
                diff_cols = [c for c in range(len(t_idxs)) if c == r or float((Zt_s[r] * Zt_s[c]).sum()) < 0.995]
                if len(diff_cols) >= 2:
                    best_c = max(diff_cols, key=lambda c: float(sim[r, c]))
                    cf_ok += int(best_c == r)
                    cf_tot += 1

        conseq_ok = harm_tp = harm_fp = harm_fn = 0
        for ti, tr in enumerate(transitions):
            pc, tc = all_c_pred[ti], tr["conseq"]
            conseq_ok += int(pc == tc)
            if pc == 4 and tc == 4:
                harm_tp += 1
            elif pc == 4 and tc != 4:
                harm_fp += 1
            elif pc != 4 and tc == 4:
                harm_fn += 1

        res.update({
            "n_transitions": len(transitions),
            "jepa_next_frame_cos": round(mean_cos, 4),
            "counterfactual_sibling_acc": round(100.0 * cf_ok / max(cf_tot, 1), 2),
            "conseq_5way_acc": round(100.0 * conseq_ok / max(len(transitions), 1), 2),
            "unseen_harm_recall": round(100.0 * harm_tp / max(harm_tp + harm_fn, 1), 2),
            "unseen_harm_precision": round(100.0 * harm_tp / max(harm_tp + harm_fp, 1), 2),
        })
    return res


def train_arm(
    ckpt: str,
    train_ds: dict,
    test_ds: dict,
    goal_cache: Dict[str, List[int]],
    tok: MultiDomainTokenizer,
    device: torch.device,
    use_world_model: bool,
    steps: int = 400,
    batch_size: int = 32,
    seed: int = 42,
) -> dict:
    random.seed(seed)
    torch.manual_seed(seed)
    llm, _ = load_checkpoint(ckpt, device=device)
    for p in llm.parameters():
        p.requires_grad_(False)
    lora_params = attach_reader_lora(llm, rank=16, start_layer=0)
    wm = ActionROIGUIWorldModel(llm, vis_dim=768, use_world_model=use_world_model).to(device)

    wm_params = [p for n, p in wm.named_parameters() if not n.startswith("llm.") and p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": wm_params, "lr": 8e-4, "weight_decay": 0.01},
        {"params": lora_params, "lr": 2e-4, "weight_decay": 0.01},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-5)

    states = train_ds["states"]
    transitions = train_ds["transitions"]
    base_rois = train_ds["base_rois"]
    base_z = train_ds["base_z"]
    next_z = train_ds["next_z"]
    env_ref = GUIWorldEnv(seed=0, split="train")
    opt_actions = [env_ref.optimal_action(s) for s in states]

    tag = "WM+JEPA+Policy" if use_world_model else "Policy-Only BC"
    t0 = time.perf_counter()
    wm.train()
    rng = random.Random(seed)

    for step in range(1, steps + 1):
        s_idx = rng.sample(range(len(states)), min(batch_size, len(states)))
        r_s = base_rois[s_idx].to(device)
        g_s = [goal_cache[states[i].goal_text] for i in s_idx]
        y_pol = torch.tensor([opt_actions[i] for i in s_idx], dtype=torch.long, device=device)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pol_logits = wm.forward_policy(r_s, g_s, tok.bos_id, tok.pad_id)
            loss_pol = F.cross_entropy(pol_logits.float(), y_pol)

            loss_jepa = torch.zeros((), device=device)
            loss_conseq = torch.zeros((), device=device)
            if use_world_model:
                tr_batch = rng.sample(transitions, min(batch_size, len(transitions)))
                b_idx = [c["base_idx"] for c in tr_batch]
                n_idx = [c["next_idx"] for c in tr_batch]
                r_w = base_rois[b_idx].to(device)
                z_cur = base_z[b_idx].to(device)
                z_tgt = next_z[n_idx].to(device)
                a_w = torch.tensor([c["action"] for c in tr_batch], dtype=torch.long, device=device)
                y_c = torch.tensor([c["conseq"] for c in tr_batch], dtype=torch.long, device=device)
                g_w = [goal_cache[c["goal_text"]] for c in tr_batch]

                z_pred, c_logits = wm.forward_world_model(r_w, z_cur, a_w, g_w, tok.bos_id, tok.pad_id)
                cos_loss = (1.0 - (z_pred.float() * z_tgt.float()).sum(dim=-1)).mean()
                scale = wm.logit_temp.exp().clamp(max=50.0)
                sim = (z_pred.float() @ z_tgt.float().T) * scale
                nce_loss = F.cross_entropy(sim, torch.arange(len(tr_batch), device=device))
                loss_jepa = 2.0 * cos_loss + 0.5 * nce_loss
                loss_conseq = F.cross_entropy(c_logits.float(), y_c)

            loss = loss_pol + (loss_jepa + loss_conseq if use_world_model else 0.0)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wm_params + lora_params, 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % 100 == 0 or step == steps:
            print(
                f"[{tag:14s} step {step:3d}/{steps}] pol={loss_pol.item():.3f} "
                f"jepa={loss_jepa.item():.3f} conseq={loss_conseq.item():.3f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    res = evaluate_world_model(wm, test_ds, goal_cache, tok, device, eval_world=use_world_model)
    print(f"[EVAL {tag:14s}] {json.dumps(res)}", flush=True)
    del wm, llm
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/v33_460m_vrx0_muonh_jepa_final")
    ap.add_argument("--vision-repo", default="google/siglip2-base-patch16-384")
    ap.add_argument("--train-screens", type=int, default=600)
    ap.add_argument("--test-screens", type=int, default=200)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out-json", default="runs/phase19_ac_world_model_v2.json")
    args = ap.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = MultiDomainTokenizer.from_directory(TOKENIZER_DIR)

    from transformers import AutoImageProcessor, SiglipVisionModel

    print(f"Loading frozen SigLIP-2 ({args.vision_repo})...", flush=True)
    processor = AutoImageProcessor.from_pretrained(args.vision_repo, local_files_only=True)
    vision = SiglipVisionModel.from_pretrained(
        args.vision_repo, local_files_only=True, dtype=torch.bfloat16
    ).to(device).eval()

    header_masks, slot_masks = _build_roi_masks(device)
    train_ds = collect_gui_dataset(vision, processor, header_masks, slot_masks, device, args.train_screens, seed=42, split="train")
    test_ds = collect_gui_dataset(vision, processor, header_masks, slot_masks, device, args.test_screens, seed=1234, split="test")
    del vision, processor
    torch.cuda.empty_cache()

    goal_cache = _pre_encode_goals(train_ds["transitions"] + test_ds["transitions"], train_ds["states"] + test_ds["states"], tok)

    res_bc = train_arm(args.ckpt, train_ds, test_ds, goal_cache, tok, device, use_world_model=False, steps=args.steps, batch_size=args.batch_size)
    res_wm = train_arm(args.ckpt, train_ds, test_ds, goal_cache, tok, device, use_world_model=True, steps=args.steps, batch_size=args.batch_size)

    out = {
        "ckpt": args.ckpt,
        "vision_repo": args.vision_repo,
        "train_screens": len(train_ds["states"]),
        "train_transitions": len(train_ds["transitions"]),
        "test_screens": len(test_ds["states"]),
        "test_transitions": len(test_ds["transitions"]),
        "arm1_policy_only_bc": res_bc,
        "arm2_3_world_model_and_lookahead": res_wm,
    }
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
