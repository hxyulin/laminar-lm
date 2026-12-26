#!/usr/bin/env python3
"""
Fast (<100 ms) model & Hugging Face cache inventory using os.scandir + os.stat.
Replaces slow recursive `du -sh ~/models/* ~/.cache/huggingface/hub/models--*` scans.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Optional, Tuple


WEIGHT_EXTS = (".safetensors", ".bin", ".pt", ".pth", ".gguf", ".npz")


def _fmt_gib(nbytes: int) -> str:
    return f"{nbytes / (1024 ** 3):.2f} GiB"


def _read_config_meta(dir_path: str) -> Dict[str, object]:
    cfg_path = os.path.join(dir_path, "config.json")
    if not os.path.isfile(cfg_path):
        return {}
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        meta: Dict[str, object] = {}
        for k in ("model_type", "num_hidden_layers", "hidden_size", "vocab_size", "max_position_embeddings"):
            if k in cfg:
                meta[k] = cfg[k]
        return meta
    except Exception:
        return {}


def _stat_dir_shallow(path: str) -> Tuple[int, int, Dict[str, object]]:
    """Stat weight files in a model directory or its latest HF snapshot without full tree walks."""
    total_bytes = 0
    weight_files = 0
    cfg_dir = path

    snapshots_dir = os.path.join(path, "snapshots")
    blobs_dir = os.path.join(path, "blobs")
    if os.path.isdir(blobs_dir):
        try:
            with os.scandir(blobs_dir) as it:
                for entry in it:
                    try:
                        st = entry.stat(follow_symlinks=False)
                        if entry.is_file(follow_symlinks=False):
                            total_bytes += st.st_size
                            if st.st_size >= 10 * 1024 * 1024:
                                weight_files += 1
                    except OSError:
                        pass
        except OSError:
            pass
        if os.path.isdir(snapshots_dir):
            try:
                snaps = [e.path for e in os.scandir(snapshots_dir) if e.is_dir()]
                if snaps:
                    cfg_dir = max(snaps, key=lambda p: os.stat(p).st_mtime)
            except OSError:
                pass
        return total_bytes, weight_files, _read_config_meta(cfg_dir)

    try:
        with os.scandir(path) as it:
            for entry in it:
                try:
                    if entry.is_file(follow_symlinks=True):
                        st = entry.stat(follow_symlinks=True)
                        total_bytes += st.st_size
                        if entry.name.endswith(WEIGHT_EXTS):
                            weight_files += 1
                except OSError:
                    pass
    except OSError:
        pass
    return total_bytes, weight_files, _read_config_meta(cfg_dir)


def scan_roots(roots: List[str]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for root in roots:
        expanded = os.path.expanduser(root)
        if not os.path.isdir(expanded):
            continue
        try:
            entries = sorted(os.scandir(expanded), key=lambda e: e.name)
        except OSError:
            continue
        for entry in entries:
            if not entry.is_dir(follow_symlinks=False):
                continue
            if os.path.basename(expanded) == "hub" and not entry.name.startswith("models--"):
                continue
            nbytes, nweights, meta = _stat_dir_shallow(entry.path)
            rows.append({
                "root": expanded,
                "name": entry.name,
                "path": entry.path,
                "bytes": nbytes,
                "gib": round(nbytes / (1024 ** 3), 2),
                "weight_files": nweights,
                "meta": meta,
            })
    rows.sort(key=lambda r: int(r["bytes"]), reverse=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Fast stat-based local model and HF cache inventory")
    ap.add_argument(
        "--dirs",
        nargs="+",
        default=["~/models", "~/.cache/huggingface/hub"],
        help="Directories to inspect",
    )
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    ap.add_argument("--min-gib", type=float, default=0.0, help="Only show entries >= min GiB")
    args = ap.parse_args()

    t0 = time.perf_counter()
    rows = [r for r in scan_roots(args.dirs) if float(r["gib"]) >= args.min_gib]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if args.json:
        print(json.dumps({"elapsed_ms": round(elapsed_ms, 2), "count": len(rows), "models": rows}, indent=2))
        return

    total_bytes = sum(int(r["bytes"]) for r in rows)
    print(f"Models: {len(rows)} entries | Total: {_fmt_gib(total_bytes)} | Scan: {elapsed_ms:.1f} ms")
    for r in rows:
        meta = r["meta"]
        info = ""
        if isinstance(meta, dict) and meta:
            parts = []
            if "model_type" in meta:
                parts.append(str(meta["model_type"]))
            if "num_hidden_layers" in meta:
                parts.append(f"{meta['num_hidden_layers']}L")
            if "hidden_size" in meta:
                parts.append(f"{meta['hidden_size']}d")
            info = " [" + ", ".join(parts) + "]"
        print(f"  {float(r['gib']):7.2f} GiB  ({int(r['weight_files']):2d} files)  {r['name']}{info}")


if __name__ == "__main__":
    main()
