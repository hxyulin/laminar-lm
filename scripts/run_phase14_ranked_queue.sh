#!/usr/bin/env bash
# Phase 14 Ranked Iso-600 Queue (Most Promising -> Least Promising)
# Ready to launch via:
#   gpu-lock -t talos -x phase14-ranked-queue --check-remote -- ssh hxyulin_talos 'bash ~/dev/projects/autoresearch-v2/scripts/run_phase14_ranked_queue.sh'
# Optional: pass START_AT=1..12 or STOP_AFTER=1..12 via env to run a slice (e.g. Tier 1 only: STOP_AFTER=5).
set -euo pipefail
trap '' PIPE HUP
cd ~/dev/projects/autoresearch-v2

PY="env PYTHONUNBUFFERED=1 ~/dev/projects/autoresearch-lab/.venv/bin/python -u"
LOG="runs/phase14_ranked_queue.log"
START_AT="${START_AT:-1}"
STOP_AFTER="${STOP_AFTER:-12}"
mkdir -p runs

COMMON_BASE="--n-layer 12 --n-head 12 --n-kv-head 4 --n-embd 768 --total-batch-tokens 262144 --max-steps 600 --time-budget-s 0 --optimizer muon --muon-lr 0.025 --muon-hyperball --lr-schedule cosine --min-lr-ratio 0.05 --branch-scale --value-residual --x0-skip --swa-window 512 --swa-global-every 4 --jepa --jepa-weight 0.6 --jepa-horizons 1,2,4 --backend laminar-inductor --laminar-ce --no-wandb"

should_run() {
  local idx="$1"
  (( idx >= START_AT && idx <= STOP_AFTER ))
}

log_hdr() {
  echo "================================================================================" | tee -a "$LOG"
  echo "$1" | tee -a "$LOG"
  echo "================================================================================" | tee -a "$LOG"
}

if should_run 1; then
  log_hdr "[1/12 | Instant 60s Eval] v44_superbpe_iso600 (32k SuperBPE already trained — open the envelope!)"
  AUTORESEARCH_V2_CACHE="$HOME/.cache/autoresearch_v2_superbpe" eval $PY -m eval.downstream --ckpt runs/v44_superbpe_iso600 --eval-bpb 2>&1 | tee -a "$LOG"
fi

if should_run 2; then
  log_hdr "[2/12 | Tier 1 #1] v47_mini_engram_iso600 (Trainable From-Scratch 67M GPU Hashed 2/3-Gram Engram @ L1)"
  eval $PY train.py --run-name v47_mini_engram_iso600 --micro-batch-size 32 --jepa-reg-weight 0.05 --mini-engram --engram-rows 262144 --engram-dim 256 --engram-heads 4 --engram-layer 1 $COMMON_BASE 2>&1 | tee -a "$LOG"
  eval $PY -m eval.downstream --ckpt runs/v47_mini_engram_iso600 2>&1 | tee -a "$LOG"
fi

if should_run 3; then
  log_hdr "[3/12 | Tier 1 #2] v46_perhead_muon_iso600 (Kimi K3.1 Pro Per-Head Muon on Q/K/V/O, 0 infer cost)"
  eval $PY train.py --run-name v46_perhead_muon_iso600 --micro-batch-size 32 --jepa-reg-weight 0.05 --per-head-muon $COMMON_BASE 2>&1 | tee -a "$LOG"
  eval $PY -m eval.downstream --ckpt runs/v46_perhead_muon_iso600 2>&1 | tee -a "$LOG"
fi

if should_run 4; then
  log_hdr "[4/12 | Tier 1 #3] v30b_sandwich_moe_v34_iso600 (Rescue: Sandwich MoE L0,1,11 stacked on v34 SWA+VR+x0)"
  eval $PY train.py --run-name v30b_sandwich_moe_v34_iso600 --micro-batch-size 16 --jepa-reg-weight 0.05 --moe --moe-layers 0,1,11 --moe-experts 8 --moe-top-k 2 --moe-expert-dim 1024 --moe-shared-dim 1024 $COMMON_BASE 2>&1 | tee -a "$LOG"
  eval $PY -m eval.downstream --ckpt runs/v30b_sandwich_moe_v34_iso600 2>&1 | tee -a "$LOG"
fi

if should_run 5; then
  log_hdr "[5/12 | Tier 1 #4] v8c_mhc2_v34_iso600 (Rescue: 2-Stream DeepSeek mHC w/ fixed VR+BranchScale+SWA)"
  eval $PY train.py --run-name v8c_mhc2_v34_iso600 --micro-batch-size 16 --jepa-reg-weight 0.05 --resid-type mhc --mhc-streams 2 $COMMON_BASE 2>&1 | tee -a "$LOG"
  eval $PY -m eval.downstream --ckpt runs/v8c_mhc2_v34_iso600 2>&1 | tee -a "$LOG"
fi

if should_run 6; then
  log_hdr "[6/12 | Tier 2 #1] v45_hnet_byte_iso600 (Cartesia 1-Stage Byte-Level H-Net, zero tokenizer, 629MB UTF-8)"
  eval $PY hnet.py --run-name v45_hnet_byte_iso600 --max-steps 600 --micro-batch-size 8 --grad-accum 32 --seq-len-bytes 4096 --muon-lr 0.025 --target-ratio 4.5 2>&1 | tee -a "$LOG"
fi

if should_run 7; then
  log_hdr "[7/12 | Tier 2 #2] v8d_attnres_v34_iso600 (Rescue: Kimi Block AttnRes w/ fixed VR+BranchScale+SWA)"
  eval $PY train.py --run-name v8d_attnres_v34_iso600 --micro-batch-size 16 --jepa-reg-weight 0.05 --resid-type attnres --attnres-blocks 4 $COMMON_BASE 2>&1 | tee -a "$LOG"
  eval $PY -m eval.downstream --ckpt runs/v8d_attnres_v34_iso600 2>&1 | tee -a "$LOG"
fi

if should_run 8; then
  log_hdr "[8/12 | Tier 2 #3] v10b_mtp_jepa_iso600 (Rescue: DeepSeek-V3 MTP t+2 w=0.3 stacked with JEPA on v34)"
  eval $PY train.py --run-name v10b_mtp_jepa_iso600 --micro-batch-size 32 --jepa-reg-weight 0.05 --mtp --mtp-weight 0.3 $COMMON_BASE 2>&1 | tee -a "$LOG"
  eval $PY -m eval.downstream --ckpt runs/v10b_mtp_jepa_iso600 2>&1 | tee -a "$LOG"
fi

if should_run 9; then
  log_hdr "[9/12 | Tier 3 #1] v37b_loop_isoparam_iso600 (Rescue: Fair Iso-Param Wide 8L/896d Looped 2x -> 12L eff)"
  eval $PY train.py --run-name v37b_loop_isoparam_iso600 --n-layer 8 --n-head 14 --n-kv-head 7 --n-embd 896 --micro-batch-size 16 --total-batch-tokens 262144 --max-steps 600 --time-budget-s 0 --optimizer muon --muon-lr 0.025 --muon-hyperball --lr-schedule cosine --min-lr-ratio 0.05 --branch-scale --value-residual --x0-skip --swa-window 512 --swa-global-every 4 --recur-loops 2 --recur-prelude 2 --recur-coda 2 --jepa --jepa-weight 0.6 --jepa-horizons 1,2,4 --jepa-reg-weight 0.05 --backend laminar-inductor --laminar-ce --no-wandb 2>&1 | tee -a "$LOG"
  eval $PY -m eval.downstream --ckpt runs/v37b_loop_isoparam_iso600 2>&1 | tee -a "$LOG"
fi

if should_run 10; then
  log_hdr "[10/12 | Tier 3 #2] v40b_jepa_salience_iso600 (Rescue of v40: Target-Only Residual-Deviation Saliency JEPA)"
  eval $PY train.py --run-name v40b_jepa_salience_iso600 --micro-batch-size 32 --jepa-reg-weight 0.05 --jepa-pool salience $COMMON_BASE 2>&1 | tee -a "$LOG"
  eval $PY -m eval.downstream --ckpt runs/v40b_jepa_salience_iso600 2>&1 | tee -a "$LOG"
fi

if should_run 11; then
  log_hdr "[11/12 | Tier 3 #3] v40c_jepa_bpeidf_iso600 (Rescue of v40: Target-Only BPE Merge-Rarity JEPA)"
  eval $PY train.py --run-name v40c_jepa_bpeidf_iso600 --micro-batch-size 32 --jepa-reg-weight 0.05 --jepa-pool bpe_idf $COMMON_BASE 2>&1 | tee -a "$LOG"
  eval $PY -m eval.downstream --ckpt runs/v40c_jepa_bpeidf_iso600 2>&1 | tee -a "$LOG"
fi

if should_run 12; then
  log_hdr "[12/12 | Tier 3 #4] v41b_jepa_ema2_fast_iso600 (Rescue of v41: Fast EMA-2 tau=0.98 + clean reg=0.05)"
  eval $PY train.py --run-name v41b_jepa_ema2_fast_iso600 --micro-batch-size 32 --jepa-ema-layers 2 --jepa-ema-decay 0.98 --jepa-reg-weight 0.05 $COMMON_BASE 2>&1 | tee -a "$LOG"
  eval $PY -m eval.downstream --ckpt runs/v41b_jepa_ema2_fast_iso600 2>&1 | tee -a "$LOG"
fi

log_hdr "=== PHASE 14 RANKED QUEUE COMPLETE ==="
