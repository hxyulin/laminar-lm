#!/usr/bin/env python3
"""
Generate a compact digest of logs/phase*.json -> logs/summary.json so review and
audit agents can inspect experiment outcomes in 1-2 reads instead of paging through
dozens of raw JSON logs.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import tempfile
from datetime import datetime, timezone
from typing import Any, Dict


def _compact_value(val: Any, depth: int = 0) -> Any:
    if isinstance(val, (int, float, bool)) or val is None:
        return val
    if isinstance(val, str):
        return val if len(val) <= 90 else val[:87] + "..."
    if isinstance(val, list):
        if not val:
            return []
        if all(isinstance(x, (int, float)) for x in val):
            if len(val) <= 4:
                return val
            return {
                "n": len(val),
                "min": round(min(val), 4),
                "max": round(max(val), 4),
                "mean": round(sum(val) / len(val), 4),
            }
        return f"<list len={len(val)}>"
    if isinstance(val, dict):
        if "mean" in val and "std" in val and isinstance(val["mean"], (int, float)):
            return {"mean": val["mean"], "std": val["std"]}
        if depth >= 2:
            scalars = {k: v for k, v in val.items() if isinstance(v, (int, float, bool))}
            if scalars and len(scalars) <= 6:
                return scalars
            if "all" in val and isinstance(val["all"], (int, float, dict)):
                return {"all": _compact_value(val["all"], depth + 1), "_keys": len(val)}
            return f"<dict keys={len(val)}>"
        out: Dict[str, Any] = {}
        for idx, (k, v) in enumerate(val.items()):
            if idx >= 10:
                out["_truncated_keys"] = len(val) - idx
                break
            out[k] = _compact_value(v, depth + 1)
        return out
    return str(val)[:80]


def summarize_log_file(path: str) -> Dict[str, Any]:
    st = os.stat(path)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    entry: Dict[str, Any] = {
        "file": os.path.basename(path),
        "bytes": st.st_size,
        "mtime_utc": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if isinstance(data, dict):
        entry["top_keys"] = list(data.keys())
        for meta_k in ("model", "models", "phase", "seed", "seeds", "stage2_params"):
            if meta_k in data:
                v = data[meta_k]
                if isinstance(v, (str, int, float, bool)):
                    entry[meta_k] = v
                elif isinstance(v, list) and len(v) <= 12 and all(isinstance(x, (str, int, float)) for x in v):
                    entry[meta_k] = v
                elif isinstance(v, dict):
                    entry[meta_k] = list(v.keys())[:12]
        entry["metrics"] = _compact_value(data, depth=0)
    elif isinstance(data, list):
        entry["list_len"] = len(data)
    return entry


def main() -> None:
    ap = argparse.ArgumentParser(description="Build compact logs/summary.json from logs/*.json")
    ap.add_argument("--logs-dir", default="logs", help="Directory containing phase*.json logs")
    ap.add_argument("--out", default=None, help="Output JSON path (default: <logs-dir>/summary.json)")
    args = ap.parse_args()

    out_path = args.out or os.path.join(args.logs_dir, "summary.json")
    files = sorted(
        p for p in glob.glob(os.path.join(args.logs_dir, "*.json"))
        if os.path.abspath(p) != os.path.abspath(out_path)
    )
    entries = [summarize_log_file(p) for p in files]
    summary = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_logs": len(entries),
        "total_bytes": sum(e["bytes"] for e in entries),
        "logs": entries,
    }

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".summary_", suffix=".json", dir=os.path.dirname(out_path) or ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        os.replace(tmp_path, out_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise

    out_bytes = os.stat(out_path).st_size
    print(f"Wrote {out_path}: {len(entries)} logs ({summary['total_bytes']:,} B -> {out_bytes:,} B)")


if __name__ == "__main__":
    main()
