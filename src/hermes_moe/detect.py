from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal


def detect_backend(model_spec: str) -> Literal["gguf", "pytorch"]:
    s = model_spec.strip()
    if s.lower().endswith(".gguf"):
        return "gguf"
    p = Path(s).expanduser()
    if p.exists() and p.is_file() and p.suffix.lower() == ".gguf":
        return "gguf"
    # HF GGUF shorthand: owner/repo:QUANT
    if ":" in s and "/" in s and not s.startswith(("http://", "https://")):
        return "gguf"
    return "pytorch"


def fingerprint_gguf(path: Path) -> str:
    p = Path(path).expanduser().resolve()
    h = hashlib.sha256()
    if p.exists() and p.is_file():
        h.update(str(p.stat().st_size).encode("utf-8"))
        with p.open("rb") as f:
            h.update(f.read(65536))
    else:
        h.update(str(p).encode("utf-8"))
    return f"gguf:{h.hexdigest()[:16]}"


def fingerprint_hf_model(model, model_id: str) -> str:
    cfg = getattr(model, "config", None)
    hidden = getattr(cfg, "hidden_size", 0)
    layers = getattr(cfg, "num_hidden_layers", 0)
    experts = (
        getattr(cfg, "num_experts", None)
        or getattr(cfg, "num_local_experts", None)
        or getattr(cfg, "n_routed_experts", None)
        or 0
    )
    raw = f"{model_id}|{hidden}|{layers}|{experts}".encode("utf-8")
    return f"hf:{hashlib.sha256(raw).hexdigest()[:16]}"
