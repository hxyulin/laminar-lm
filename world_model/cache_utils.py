"""
Lightweight persistent disk cache for world_model feature banks and unmodified-base evaluations.

Default cache root: ~/.cache/laminar-lm/dzmem_cache (override via DZMEM_CACHE_DIR).
Disable caching globally with DZMEM_DISABLE_CACHE=1.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from typing import Any, Callable, Dict, Sequence


DEFAULT_CACHE_ROOT = os.path.expanduser("~/.cache/laminar-lm/dzmem_cache")


def cache_root() -> str:
    return os.path.expanduser(os.environ.get("DZMEM_CACHE_DIR", DEFAULT_CACHE_ROOT))


def cache_enabled(enabled: bool = True) -> bool:
    if not enabled:
        return False
    return os.environ.get("DZMEM_DISABLE_CACHE", "").strip().lower() not in {"1", "true", "yes"}


def stable_key(*parts: Any) -> str:
    """Compute a deterministic 24-hex SHA-256 key from JSON-serializable parts."""
    h = hashlib.sha256()
    for part in parts:
        payload = json.dumps(part, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        h.update(payload.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:24]


def _entry_path(namespace: str, key: str, ext: str) -> str:
    safe_ns = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in namespace)
    return os.path.join(cache_root(), safe_ns, f"{key}.{ext}")


def load_or_compute_json(
    namespace: str,
    key_parts: Sequence[Any],
    compute_fn: Callable[[], Any],
    enabled: bool = True,
) -> Any:
    """Load cached JSON payload or compute and persist atomically."""
    if not cache_enabled(enabled):
        return compute_fn()

    path = _entry_path(namespace, stable_key(*key_parts), "json")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass

    result = compute_fn()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise
    return result


def load_or_build_tensors(
    namespace: str,
    key_parts: Sequence[Any],
    build_fn: Callable[[], Dict[str, Any]],
    enabled: bool = True,
) -> Dict[str, Any]:
    """Load cached CPU tensor dict via torch.load or build and save atomically."""
    import torch

    if not cache_enabled(enabled):
        return build_fn()

    path = _entry_path(namespace, stable_key(*key_parts), "pt")
    if os.path.exists(path):
        try:
            return torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            pass

    payload = build_fn()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".pt", dir=os.path.dirname(path))
    os.close(fd)
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise
    return payload
