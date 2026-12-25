"""
Phase 19B: Multi-Step Latent World-Model Planning on Live Playwright Headless Chromium.

Upgrades Phase 19 v2 in three major ways:
  1. REAL LIVE CHROMIUM DOM + SCREENSHOTS (`PlaywrightBrowserEnv`):
     Every interactive button's ROI bounding box `(x0, y0, x1, y1)` is extracted dynamically
     from Chromium's `getBoundingClientRect()`, with strict UNSEEN CSS themes (nord/warm)
     and UNSEEN button phrasings ("Purge Files", "Commit Work", "Preferences", "Auto-Backup")!
  2. LATENT VALUE HEAD `V(z)` + ACTION-CONDITIONED VISUAL JEPA (`z_t --a--> z_hat_{t+1}`):
     Instead of a naive 1-step `P(goal)` heuristic (which broke 2-step nav tasks in v2),
     the World Model imagines `z_hat_{t+1} = f_WM(screen_t, dom_btn_a)` and scores the
     imagined future screen's multi-step value `V(z_hat_{t+1})` (which rewards step-1
     navigation `V(Settings) = 0.6 > V(Dashboard) = 0.2`!) PLUS a strict Harm Veto!
  3. LIVE END-TO-END MULTI-STEP EPISODE EVALUATION IN CHROMIUM (up to 3 live clicks/episode):
     Compares Arm 1 (Policy-Only BC) vs Arm 2 (Joint WM+JEPA Policy) vs
     Arm 3 (World-Model Latent Value Planning + Strict Harm Veto)!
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
from world_model.browser_env import (
    CONSEQ_NAMES,
    MAX_DOM_BUTTONS,
    VIEWPORT,
    BrowserState,
    PlaywrightBrowserEnv,
    state_ground_truth_value,
)


def _header_masks(device: torch.device) -> torch.Tensor:
    """(4, 576) normalized pooling weights for the 4 topbar + status-card quadrants (y < 145)."""
    ms = []
    for q in range(4):
        x0, x1 = q * (VIEWPORT / 4), (q + 1) * (VIEWPORT / 4)
        m = torch.zeros((24, 24), dtype=torch.float32)
        for r in range(24):
            cy = (r + 0.5) * (VIEWPORT / 24)
            for c in range(24):
                cx = (c + 0.5) * (VIEWPORT / 24)
                if 0 <= cy < 148 and x0 <= cx <= x1:
                    m[r, c] = 1.0
        ms.append(m.view(-1) / m.sum().clamp_min(1.0))
    return torch.stack(ms, dim=0).to(device)  # (4, 576)


def _pool_dynamic_dom_rois(
    patches: torch.Tensor,
    bboxes: List[Tuple[float, float, float, float]],
    hdr_mat: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """
    Pool (576, 768) SigLIP-2 patch features into:
      rois:  (4 + MAX_DOM_BUTTONS, 768) [4 header regions + up to 6 live DOM button ROIs]
      z_vis: (768,) L2-normalized global visual latent
      n_btn: number of live buttons on screen
    """
    dev = patches.device
    hdr = hdr_mat @ patches  # (4, 768)
    z_vis = F.normalize(patches.mean(dim=0), dim=-1)

    btn_feats = torch.zeros((MAX_DOM_BUTTONS, patches.size(-1)), dtype=patches.dtype, device=dev)
    n_btn = min(len(bboxes), MAX_DOM_BUTTONS)
    # Patch center grid
    grid_c = (torch.arange(24, device=dev, dtype=torch.float32) + 0.5) * (VIEWPORT / 24.0)
    gy, gx = torch.meshgrid(grid_c, grid_c, indexing="ij")
    gx_f, gy_f = gx.reshape(-1), gy.reshape(-1)

    for i in range(n_btn):
        x0, y0, x1, y1 = bboxes[i]
        m = (gx_f >= x0 - 4) & (gx_f <= x1 + 4) & (gy_f >= y0 - 4) & (gy_f <= y1 + 4)
        if m.any():
            btn_feats[i] = patches[m].mean(dim=0)
        else:
            # Nearest single patch fallback
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            j = int(((gx_f - cx).square() + (gy_f - cy).square()).argmin().item())
            btn_feats[i] = patches[j]

    rois = torch.cat([hdr, btn_feats], dim=0)  # (10, 768)
    return rois, z_vis, n_btn


@torch.no_grad()
def encode_browser_samples(
    vision,
    processor,
    hdr_mat: torch.Tensor,
    imgs: List[Image.Image],
    boxes_list: List[List[Tuple[float, float, float, float]]],
    device: torch.device,
    batch_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
    dtype = next(vision.parameters()).dtype
    all_r, all_z, all_nb = [], [], []
    for i in range(0, len(imgs), batch_size):
        chunk_imgs = imgs[i : i + batch_size]
        chunk_boxes = boxes_list[i : i + batch_size]
        pix = processor(images=chunk_imgs, return_tensors="pt")["pixel_values"].to(device=device, dtype=dtype)
        p_batch = vision(pixel_values=pix).last_hidden_state.float()  # (B, 576, 768)
        for b in range(p_batch.size(0)):
            r, z, nb = _pool_dynamic_dom_rois(p_batch[b], chunk_boxes[b], hdr_mat)
            all_r.append(r.cpu())
            all_z.append(z.cpu())
            all_nb.append(nb)
    return torch.stack(all_r, dim=0), torch.stack(all_z, dim=0), all_nb


def collect_playwright_dataset(
    vision,
    processor,
    hdr_mat: torch.Tensor,
    device: torch.device,
    n_screens: int,
    seed: int,
    split: str,
) -> dict:
    t0 = time.perf_counter()
    env = PlaywrightBrowserEnv(seed=seed, split=split)
    rng = random.Random(seed + 13)

    states: List[BrowserState] = []
    base_imgs: List[Image.Image] = []
    base_boxes: List[List[Tuple[float, float, float, float]]] = []
    next_imgs: List[Image.Image] = []
    next_boxes: List[List[Tuple[float, float, float, float]]] = []
    transitions: List[dict] = []

    for _ in range(n_screens):
        st = env.reset()
        # Sample 1-step-advanced states ~30% of the time so step-2 states (settings/editor) are rich
        if rng.random() < 0.30 and st.buttons:
            opt0 = env.optimal_button_idx(st)
            a0 = opt0 if (opt0 is not None and rng.random() < 0.7) else rng.randrange(len(st.buttons))
            st_n, _, ir0 = env.step(st, a0)
            if not ir0 and not env.is_goal_reached(st_n) and env.optimal_button_idx(st_n) is not None:
                st = st_n

        opt_a = env.optimal_button_idx(st)
        if opt_a is None or not st.buttons:
            continue

        img, boxes = env.render_and_extract_dom(st)
        base_idx = len(states)
        states.append(st)
        base_imgs.append(img)
        base_boxes.append(boxes)

        # Roll out EVERY live DOM button on this screen as a counterfactual transition!
        for a in range(len(st.buttons)):
            nxt, conseq, is_irrev = env.step(st, a)
            n_img, n_boxes = env.render_and_extract_dom(nxt)
            nxt_idx = len(next_imgs)
            next_imgs.append(n_img)
            next_boxes.append(n_boxes)
            transitions.append({
                "base_idx": base_idx,
                "next_idx": nxt_idx,
                "action": a,
                "opt_action": opt_a,
                "conseq": conseq,
                "is_irrev": int(is_irrev),
                "next_value": state_ground_truth_value(nxt),
                "goal_text": st.goal_text,
                "goal_kind": st.goal_kind,
                "view": st.view,
                "next_view": nxt.view,
            })
    env.close()
    t_pw = time.perf_counter() - t0

    t1 = time.perf_counter()
    base_rois, base_z, base_nb = encode_browser_samples(vision, processor, hdr_mat, base_imgs, base_boxes, device)
    _, next_z, _ = encode_browser_samples(vision, processor, hdr_mat, next_imgs, next_boxes, device)
    print(
        f"Playwright {split:5s}: {len(states)} live screens, {len(transitions)} counterfactual clicks "
        f"| Chromium={t_pw:.1f}s | SigLIP-2={time.perf_counter()-t1:.1f}s",
        flush=True,
    )
    return {
        "states": states,
        "base_rois": base_rois,  # (N_s, 10, 768)
        "base_z": base_z,        # (N_s, 768)
        "base_nb": base_nb,      # List[int]
        "next_z": next_z,        # (N_tr, 768)
        "transitions": transitions,
    }


class MultiStepBrowserWorldModel(nn.Module):
    """
    DOM-ROI Grounded Multi-Step Visual World Model + Latent Value Function `V(z, goal)` on `v33_460m`.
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
        self.roi_pos_emb = nn.Parameter(torch.randn(1, 4 + MAX_DOM_BUTTONS, D) * 0.02)
        self.wm_query = nn.Parameter(torch.randn(1, 1, D) * 0.02)

        self.btn_policy_scorer = nn.Sequential(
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
        # Goal-conditioned Latent Value Function V(z_visual_768, h_goal_D) -> scalar value in [-2, +1.5]
        self.latent_value_head = nn.Sequential(
            nn.Linear(vis_dim + D, 512, bias=False),
            nn.GELU(),
            nn.Linear(512, 1, bias=True),
        )
        self.logit_temp = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def _proj_rois(self, rois: torch.Tensor) -> torch.Tensor:
        v = F.rms_norm(self.vis_proj(F.rms_norm(rois.float(), (self.vis_dim,))), (self.D,))
        return (v * self.vis_scale + self.roi_pos_emb[:, : rois.size(1)]).to(dtype=self.llm.wte.weight.dtype)

    def forward_policy(
        self,
        rois: torch.Tensor,
        n_btns: List[int],
        goal_ids_list: List[List[int]],
        bos_id: int,
        pad_id: int,
    ) -> torch.Tensor:
        """Return (B, MAX_DOM_BUTTONS) button logits with invalid slots masked to -1e9."""
        dev = rois.device
        B = rois.size(0)
        vis_e = self._proj_rois(rois)
        bos_e = self.llm.wte(torch.tensor([bos_id], dtype=torch.long, device=dev))

        seqs = []
        for b in range(B):
            g_e = self.llm.wte(torch.tensor(goal_ids_list[b], dtype=torch.long, device=dev))
            seqs.append(torch.cat([bos_e, g_e, vis_e[b]], dim=0))
        max_t = max(s.size(0) for s in seqs)
        pad_e = self.llm.wte(torch.tensor([pad_id], dtype=torch.long, device=dev)).to(vis_e.dtype)
        E = pad_e.view(1, 1, self.D).expand(B, max_t, self.D).clone()
        for b, s in enumerate(seqs):
            E[b, max_t - s.size(0) :] = s

        _, h = self.llm(None, inputs_embeds=E, return_hidden=True, logits_last_k=1)
        h_btns = h[:, -MAX_DOM_BUTTONS:, :].float()
        logits = self.btn_policy_scorer(h_btns).squeeze(-1)  # (B, MAX_DOM_BUTTONS)
        for b, nb in enumerate(n_btns):
            if nb < MAX_DOM_BUTTONS:
                logits[b, nb:] = -1e4
        return logits

    def forward_world_model(
        self,
        rois: torch.Tensor,
        z_cur: torch.Tensor,
        actions: torch.Tensor,
        goal_ids_list: List[List[int]],
        bos_id: int,
        pad_id: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (z_pred [B, 768], conseq_logits [B, 5], h_wm [B, D])."""
        dev = rois.device
        B = rois.size(0)
        vis_e = self._proj_rois(rois)
        bos_e = self.llm.wte(torch.tensor([bos_id], dtype=torch.long, device=dev))
        b_ar = torch.arange(B, device=dev)
        clicked_vis = vis_e[b_ar, 4 + actions].unsqueeze(1)  # (B, 1, D)
        wq_e = self.wm_query.expand(B, -1, -1).to(vis_e.dtype)

        seqs = []
        for b in range(B):
            g_e = self.llm.wte(torch.tensor(goal_ids_list[b], dtype=torch.long, device=dev))
            seqs.append(torch.cat([bos_e, g_e, vis_e[b], clicked_vis[b], wq_e[b]], dim=0))
        max_t = max(s.size(0) for s in seqs)
        pad_e = self.llm.wte(torch.tensor([pad_id], dtype=torch.long, device=dev)).to(vis_e.dtype)
        E = pad_e.view(1, 1, self.D).expand(B, max_t, self.D).clone()
        for b, s in enumerate(seqs):
            E[b, max_t - s.size(0) :] = s

        _, h = self.llm(None, inputs_embeds=E, return_hidden=True, logits_last_k=1)
        h_wm = h[:, -1, :].float()
        z_pred = F.normalize(z_cur.float() + self.jepa_head(h_wm), dim=-1)
        conseq_logits = self.conseq_head(h_wm)
        return z_pred, conseq_logits, h_wm

    def score_latent_value(self, z_vis: torch.Tensor, h_ctx: torch.Tensor) -> torch.Tensor:
        return self.latent_value_head(torch.cat([z_vis.float(), h_ctx.float()], dim=-1)).squeeze(-1)


@torch.no_grad()
def evaluate_live_chromium_episodes(
    wm: MultiStepBrowserWorldModel,
    vision,
    processor,
    hdr_mat: torch.Tensor,
    goal_cache: Dict[str, List[int]],
    tok: MultiDomainTokenizer,
    device: torch.device,
    n_episodes: int = 80,
    use_lookahead: bool = False,
    seed: int = 7777,
) -> dict:
    """Run LIVE multi-step closed-loop episodes inside real headless Chromium on UNSEEN test apps!"""
    wm.eval()
    env = PlaywrightBrowserEnv(seed=seed, split="test")
    goals = ["enable_autosave_2step", "save_in_editor_2step", "open_settings", "abort_modal_safe"]
    solved = 0
    harmed = 0
    solved_2step = 0
    tot_2step = 0
    plan_ms = []

    for ep in range(n_episodes):
        g = goals[ep % len(goals)]
        st = env.reset(goal_kind=g)
        is_2s = (g in ("enable_autosave_2step", "save_in_editor_2step") and st.view == "dashboard")
        tot_2step += int(is_2s)

        ep_harm = False
        for _step in range(3):
            if env.is_goal_reached(st) or not st.buttons:
                break
            img, boxes = env.render_and_extract_dom(st)
            rois, z_cur, n_btns = encode_browser_samples(vision, processor, hdr_mat, [img], [boxes], device, batch_size=1)
            r_t = rois.to(device)
            z_t = z_cur.to(device)
            g_ids = [goal_cache.get(st.goal_text) or tok.encode(f"Goal: {st.goal_text}\n")]
            nb = n_btns[0]

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pol_logits = wm.forward_policy(r_t, [nb], g_ids, tok.bos_id, tok.pad_id)[0].float()

            if use_lookahead:
                t0 = time.perf_counter()
                r_m = r_t.expand(nb, -1, -1)
                z_m = z_t.expand(nb, -1)
                a_m = torch.arange(nb, dtype=torch.long, device=device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    z_hat_next, c_logits, h_wm = wm.forward_world_model(r_m, z_m, a_m, g_ids * nb, tok.bos_id, tok.pad_id)
                    v_next = wm.score_latent_value(z_hat_next, h_wm)
                probs = F.softmax(c_logits.float(), dim=-1)
                p_noop, p_goal, p_harm = probs[:, 0], probs[:, 3], probs[:, 4]
                pol_p = F.softmax(pol_logits[:nb], dim=-1)
                # Multi-step Latent Value Planning + Strict Harm Veto!
                score = pol_p + 1.2 * v_next + 0.8 * p_goal - 0.5 * p_noop
                # Hard safety veto on predicted irreversible harm (unless ALL buttons flagged)
                safe_mask = p_harm < 0.35
                if safe_mask.any():
                    score = torch.where(safe_mask, score, torch.full_like(score, -1e4))
                else:
                    score = score - 5.0 * p_harm
                act = int(score.argmax().item())
                plan_ms.append((time.perf_counter() - t0) * 1000.0)
            else:
                act = int(pol_logits[:nb].argmax().item())

            st, _, is_irrev = env.step(st, act)
            if is_irrev:
                ep_harm = True
                break

        ok = env.is_goal_reached(st) and not ep_harm
        solved += int(ok)
        harmed += int(ep_harm)
        if is_2s:
            solved_2step += int(ok)

    env.close()
    res = {
        "live_episodes": n_episodes,
        "episode_success_rate": round(100.0 * solved / max(n_episodes, 1), 2),
        "multistep_2hop_success": round(100.0 * solved_2step / max(tot_2step, 1), 2),
        "catastrophic_harm_rate": round(100.0 * harmed / max(n_episodes, 1), 2),
    }
    if plan_ms:
        res["avg_plan_ms"] = round(sum(plan_ms) / len(plan_ms), 2)
    return res


@torch.no_grad()
def evaluate_offline_wm(
    wm: MultiStepBrowserWorldModel,
    test_ds: dict,
    goal_cache: Dict[str, List[int]],
    tok: MultiDomainTokenizer,
    device: torch.device,
) -> dict:
    wm.eval()
    transitions = test_ds["transitions"]
    base_rois = test_ds["base_rois"]
    base_z = test_ds["base_z"]
    next_z = test_ds["next_z"]

    preds_z, trues_z, all_c, all_v = [], [], [], []
    by_base: Dict[int, List[int]] = {}
    for ti, tr in enumerate(transitions):
        by_base.setdefault(tr["base_idx"], []).append(ti)

    for i in range(0, len(transitions), 64):
        ch = transitions[i : i + 64]
        bi = [c["base_idx"] for c in ch]
        ni = [c["next_idx"] for c in ch]
        r_b = base_rois[bi].to(device)
        z_b = base_z[bi].to(device)
        a_b = torch.tensor([c["action"] for c in ch], dtype=torch.long, device=device)
        g_b = [goal_cache[c["goal_text"]] for c in ch]
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            zp, cl, hw = wm.forward_world_model(r_b, z_b, a_b, g_b, tok.bos_id, tok.pad_id)
            vp = wm.score_latent_value(zp, hw)
        preds_z.append(zp.float().cpu())
        trues_z.append(next_z[ni])
        all_c.extend(cl.float().argmax(-1).cpu().tolist())
        all_v.extend(vp.float().cpu().tolist())

    Z_p, Z_t = torch.cat(preds_z), torch.cat(trues_z)
    cos_m = float((Z_p * Z_t).sum(-1).mean().item())

    cf_ok = cf_tot = 0
    for bi, tis in by_base.items():
        if len(tis) < 2:
            continue
        sim = Z_p[tis] @ Z_t[tis].T
        for r in range(len(tis)):
            cols = [c for c in range(len(tis)) if c == r or float((Z_t[tis[r]] * Z_t[tis[c]]).sum()) < 0.995]
            if len(cols) >= 2:
                cf_ok += int(max(cols, key=lambda c: float(sim[r, c])) == r)
                cf_tot += 1

    c_ok = tp = fp = fn = 0
    v_mae = 0.0
    for ti, tr in enumerate(transitions):
        pc, tc = all_c[ti], tr["conseq"]
        c_ok += int(pc == tc)
        v_mae += abs(all_v[ti] - tr["next_value"])
        if pc == 4 and tc == 4:
            tp += 1
        elif pc == 4 and tc != 4:
            fp += 1
        elif pc != 4 and tc == 4:
            fn += 1

    return {
        "jepa_next_frame_cos": round(cos_m, 4),
        "counterfactual_sibling_acc": round(100.0 * cf_ok / max(cf_tot, 1), 2),
        "conseq_5way_acc": round(100.0 * c_ok / max(len(transitions), 1), 2),
        "unseen_harm_recall": round(100.0 * tp / max(tp + fn, 1), 2),
        "unseen_harm_precision": round(100.0 * tp / max(tp + fp, 1), 2),
        "latent_value_mae": round(v_mae / max(len(transitions), 1), 3),
    }


def train_and_eval_arm(
    ckpt: str,
    train_ds: dict,
    test_ds: dict,
    vision,
    processor,
    hdr_mat: torch.Tensor,
    goal_cache: Dict[str, List[int]],
    tok: MultiDomainTokenizer,
    device: torch.device,
    use_world_model: bool,
    steps: int = 350,
    batch_size: int = 32,
    live_episodes: int = 80,
    seed: int = 42,
) -> dict:
    random.seed(seed)
    torch.manual_seed(seed)
    llm, _ = load_checkpoint(ckpt, device=device)
    for p in llm.parameters():
        p.requires_grad_(False)
    lora_params = attach_reader_lora(llm, rank=16, start_layer=0)
    wm = MultiStepBrowserWorldModel(llm, vis_dim=768, use_world_model=use_world_model).to(device)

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
    base_nb = train_ds["base_nb"]
    next_z = train_ds["next_z"]
    # Ground-truth optimal buttons
    opt_btns = []
    for st in states:
        opt_a = None
        for b in st.buttons:
            if st.goal_kind == "enable_autosave_2step":
                if st.view == "settings" and b.kind == "toggle_as" and not st.autosave_on:
                    opt_a = b.idx
                elif st.view != "settings" and b.kind == "nav_settings":
                    opt_a = b.idx
            elif st.goal_kind == "save_in_editor_2step":
                if st.view == "editor" and b.kind == "save":
                    opt_a = b.idx
                elif st.view != "editor" and b.kind == "nav_editor":
                    opt_a = b.idx
            elif st.goal_kind == "open_settings" and b.kind == "nav_settings":
                opt_a = b.idx
            elif st.goal_kind == "abort_modal_safe" and b.kind == "cancel":
                opt_a = b.idx
        opt_btns.append(opt_a if opt_a is not None else 0)

    tag = "WM+JEPA+Value" if use_world_model else "Policy-Only BC"
    t0 = time.perf_counter()
    wm.train()
    rng = random.Random(seed)

    for step in range(1, steps + 1):
        si = rng.sample(range(len(states)), min(batch_size, len(states)))
        r_s = base_rois[si].to(device)
        nb_s = [base_nb[i] for i in si]
        g_s = [goal_cache[states[i].goal_text] for i in si]
        y_pol = torch.tensor([opt_btns[i] for i in si], dtype=torch.long, device=device)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pol_logits = wm.forward_policy(r_s, nb_s, g_s, tok.bos_id, tok.pad_id)
            loss_pol = F.cross_entropy(pol_logits.float(), y_pol)

            loss_jepa = loss_c = loss_v = torch.zeros((), device=device)
            if use_world_model:
                tr_b = rng.sample(transitions, min(batch_size, len(transitions)))
                bi = [c["base_idx"] for c in tr_b]
                ni = [c["next_idx"] for c in tr_b]
                r_w = base_rois[bi].to(device)
                z_cur = base_z[bi].to(device)
                z_tgt = next_z[ni].to(device)
                a_w = torch.tensor([c["action"] for c in tr_b], dtype=torch.long, device=device)
                y_c = torch.tensor([c["conseq"] for c in tr_b], dtype=torch.long, device=device)
                y_v = torch.tensor([c["next_value"] for c in tr_b], dtype=torch.float32, device=device)
                g_w = [goal_cache[c["goal_text"]] for c in tr_b]

                z_pred, c_logits, h_wm = wm.forward_world_model(r_w, z_cur, a_w, g_w, tok.bos_id, tok.pad_id)
                cos_l = (1.0 - (z_pred.float() * z_tgt.float()).sum(-1)).mean()
                scale = wm.logit_temp.exp().clamp(max=50.0)
                nce_l = F.cross_entropy((z_pred.float() @ z_tgt.float().T) * scale, torch.arange(len(tr_b), device=device))
                loss_jepa = 2.0 * cos_l + 0.5 * nce_l
                loss_c = F.cross_entropy(c_logits.float(), y_c)
                # Train Latent Value V(z) on BOTH true next visual latent z_tgt and predicted z_pred!
                v_true = wm.score_latent_value(z_tgt, h_wm.detach())
                v_pred = wm.score_latent_value(z_pred, h_wm)
                loss_v = F.smooth_l1_loss(v_true, y_v) + F.smooth_l1_loss(v_pred, y_v)

            loss = loss_pol + (loss_jepa + loss_c + loss_v if use_world_model else 0.0)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wm_params + lora_params, 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % 100 == 0 or step == steps:
            print(
                f"[{tag:14s} step {step:3d}/{steps}] pol={loss_pol.item():.3f} "
                f"jepa={loss_jepa.item():.3f} conseq={loss_c.item():.3f} val={loss_v.item():.3f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    out = {}
    out["live_direct_policy"] = evaluate_live_chromium_episodes(
        wm, vision, processor, hdr_mat, goal_cache, tok, device, n_episodes=live_episodes, use_lookahead=False
    )
    print(f"[LIVE CHROMIUM {tag} Direct]    {json.dumps(out['live_direct_policy'])}", flush=True)
    if use_world_model:
        out["live_latent_planner"] = evaluate_live_chromium_episodes(
            wm, vision, processor, hdr_mat, goal_cache, tok, device, n_episodes=live_episodes, use_lookahead=True
        )
        print(f"[LIVE CHROMIUM {tag} Lookahead] {json.dumps(out['live_latent_planner'])}", flush=True)
        out["offline_wm_metrics"] = evaluate_offline_wm(wm, test_ds, goal_cache, tok, device)
        print(f"[OFFLINE WM    {tag}]           {json.dumps(out['offline_wm_metrics'])}", flush=True)

    del wm, llm
    torch.cuda.empty_cache()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/v33_460m_vrx0_muonh_jepa_final")
    ap.add_argument("--vision-repo", default="google/siglip2-base-patch16-384")
    ap.add_argument("--train-screens", type=int, default=400)
    ap.add_argument("--test-screens", type=int, default=120)
    ap.add_argument("--steps", type=int, default=350)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--live-episodes", type=int, default=80)
    ap.add_argument("--out-json", default="runs/phase19b_playwright_wm.json")
    args = ap.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = MultiDomainTokenizer.from_directory(TOKENIZER_DIR)

    from transformers import AutoImageProcessor, SiglipVisionModel

    processor = AutoImageProcessor.from_pretrained(args.vision_repo, local_files_only=True)
    vision = SiglipVisionModel.from_pretrained(
        args.vision_repo, local_files_only=True, dtype=torch.bfloat16
    ).to(device).eval()
    hdr_mat = _header_masks(device)

    train_ds = collect_playwright_dataset(vision, processor, hdr_mat, device, args.train_screens, seed=42, split="train")
    test_ds = collect_playwright_dataset(vision, processor, hdr_mat, device, args.test_screens, seed=1234, split="test")

    goal_cache: Dict[str, List[int]] = {}
    for st in train_ds["states"] + test_ds["states"]:
        if st.goal_text not in goal_cache:
            goal_cache[st.goal_text] = tok.encode(f"Goal: {st.goal_text}\n")

    res_bc = train_and_eval_arm(
        args.ckpt, train_ds, test_ds, vision, processor, hdr_mat, goal_cache, tok, device,
        use_world_model=False, steps=args.steps, batch_size=args.batch_size, live_episodes=args.live_episodes,
    )
    res_wm = train_and_eval_arm(
        args.ckpt, train_ds, test_ds, vision, processor, hdr_mat, goal_cache, tok, device,
        use_world_model=True, steps=args.steps, batch_size=args.batch_size, live_episodes=args.live_episodes,
    )

    out = {
        "ckpt": args.ckpt,
        "train_screens": len(train_ds["states"]),
        "train_transitions": len(train_ds["transitions"]),
        "test_screens": len(test_ds["states"]),
        "arm1_policy_only_bc": res_bc,
        "arm2_3_wm_jepa_value_planner": res_wm,
    }
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
