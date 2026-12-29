from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import re
from typing import Iterable

import torch
import torch.nn as nn


GATE_RE = re.compile(r"layers\.(\d+)\.(?:mlp|block_sparse_moe)\.(?:gate|router)$")


@dataclass(frozen=True)
class ExpertSpec:
    layer: int
    expert: int
    score: float
    lesson_freq: float
    general_freq: float

    @property
    def key(self) -> str:
        return f"L{self.layer}:E{self.expert}"


def find_router_modules(model: nn.Module) -> dict[int, nn.Module]:
    routers: dict[int, nn.Module] = {}
    for name, mod in model.named_modules():
        m = GATE_RE.search(name)
        if m:
            routers[int(m.group(1))] = mod
    return dict(sorted(routers.items()))


def _extract_topk_indices(output: object, top_k: int) -> torch.Tensor | None:
    if isinstance(output, tuple):
        for item in output:
            if isinstance(item, torch.Tensor) and item.dtype in (torch.int32, torch.int64):
                return item.detach().reshape(-1)
        logits = output[0] if isinstance(output[0], torch.Tensor) else None
    elif isinstance(output, torch.Tensor):
        logits = output
    else:
        return None
    if logits is None or logits.ndim < 2:
        return None
    k = min(top_k, logits.shape[-1])
    return torch.topk(logits.detach(), k=k, dim=-1).indices.reshape(-1)


@torch.no_grad()
def collect_expert_frequencies(
    model: nn.Module,
    tokenizer,
    texts: Iterable[str],
    top_k: int = 8,
    max_seq_len: int = 512,
) -> dict[tuple[int, int], float]:
    routers = find_router_modules(model)
    if not routers:
        return {}

    counts: dict[tuple[int, int], int] = defaultdict(int)
    layer_totals: dict[int, int] = defaultdict(int)
    hooks = []

    def make_hook(layer_idx: int):
        def hook(_mod, _inp, out):
            idx = _extract_topk_indices(out, top_k=top_k)
            if idx is None or idx.numel() == 0:
                return
            vals, cnts = torch.unique(idx.cpu(), return_counts=True)
            total = int(cnts.sum().item())
            layer_totals[layer_idx] += total
            for v, c in zip(vals.tolist(), cnts.tolist()):
                counts[(layer_idx, int(v))] += int(c)
        return hook

    for layer_idx, mod in routers.items():
        hooks.append(mod.register_forward_hook(make_hook(layer_idx)))

    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        for text in texts:
            if not text.strip():
                continue
            enc = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=max_seq_len,
            ).to(device)
            model(**enc)
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()

    freqs: dict[tuple[int, int], float] = {}
    for (layer_idx, exp_idx), c in counts.items():
        denom = max(layer_totals[layer_idx], 1)
        freqs[(layer_idx, exp_idx)] = c / denom
    return freqs


def pinpoint_experts(
    lesson_freqs: dict[tuple[int, int], float],
    general_freqs: dict[tuple[int, int], float],
    top_k: int = 16,
    general_penalty: float = 0.7,
    min_layer: int | None = None,
) -> list[ExpertSpec]:
    specs: list[ExpertSpec] = []
    for (layer, exp), l_freq in lesson_freqs.items():
        if min_layer is not None and layer < min_layer:
            continue
        g_freq = general_freqs.get((layer, exp), 0.0)
        score = l_freq - general_penalty * g_freq
        specs.append(
            ExpertSpec(
                layer=layer,
                expert=exp,
                score=score,
                lesson_freq=l_freq,
                general_freq=g_freq,
            )
        )
    specs.sort(key=lambda s: (s.score, s.lesson_freq), reverse=True)
    return specs[:top_k]


def pinpoint_experts_balanced(
    per_lesson_freqs: list[dict[tuple[int, int], float]],
    general_freqs: dict[tuple[int, int], float],
    top_k: int = 24,
    general_penalty: float = 0.7,
    sibling_penalty: float = 0.5,
    min_layer: int | None = None,
) -> list[ExpertSpec]:
    if not per_lesson_freqs:
        return []
    n_lessons = len(per_lesson_freqs)

    # Mean frequency across all lessons
    sum_freqs: dict[tuple[int, int], float] = defaultdict(float)
    for lf in per_lesson_freqs:
        for k, v in lf.items():
            sum_freqs[k] += v

    ranked_per_lesson: list[list[ExpertSpec]] = []
    for lf in per_lesson_freqs:
        items: list[ExpertSpec] = []
        for (layer, exp), l_freq in lf.items():
            if min_layer is not None and layer < min_layer:
                continue
            g_freq = general_freqs.get((layer, exp), 0.0)
            other_freq = (sum_freqs[(layer, exp)] - l_freq) / max(n_lessons - 1, 1) if n_lessons > 1 else 0.0
            score = l_freq - general_penalty * g_freq - sibling_penalty * other_freq
            items.append(
                ExpertSpec(
                    layer=layer,
                    expert=exp,
                    score=score,
                    lesson_freq=l_freq,
                    general_freq=g_freq,
                )
            )
        items.sort(key=lambda s: (s.score, s.lesson_freq), reverse=True)
        ranked_per_lesson.append(items)

    # Round-robin allocation so no lesson is starved
    selected: dict[tuple[int, int], ExpertSpec] = {}
    cursors = [0] * n_lessons
    while len(selected) < top_k:
        progressed = False
        for i in range(n_lessons):
            if len(selected) >= top_k:
                break
            items = ranked_per_lesson[i]
            while cursors[i] < len(items):
                cand = items[cursors[i]]
                cursors[i] += 1
                key = (cand.layer, cand.expert)
                if key not in selected:
                    selected[key] = cand
                    progressed = True
                    break
        if not progressed:
            break

    return sorted(selected.values(), key=lambda s: (s.layer, s.expert))


def build_expert_target_modules(
    model: nn.Module,
    specs: list[ExpertSpec],
    proj_names: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj"),
) -> list[str]:
    linear_names = [
        name for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear) or mod.__class__.__name__.startswith("Linear4bit")
    ]
    targets: list[str] = []
    wanted = {(s.layer, s.expert) for s in specs}

    for name in linear_names:
        for layer, exp in wanted:
            prefix = f"layers.{layer}.mlp.experts.{exp}."
            alt_prefix = f"layers.{layer}.block_sparse_moe.experts.{exp}."
            if (prefix in name or alt_prefix in name) and name.endswith(proj_names):
                targets.append(name)
                break

    if targets:
        return sorted(set(targets))

    # Fallback for fused experts
    layers = sorted({s.layer for s in specs})
    for name in linear_names:
        for layer in layers:
            if f"layers.{layer}." in name and name.endswith(("q_proj", "v_proj", "o_proj")):
                targets.append(name)
                break
    return sorted(set(targets))


@torch.no_grad()
def router_signature(
    model: nn.Module,
    tokenizer,
    prompts: Iterable[str],
    top_k: int = 8,
    max_seq_len: int = 256,
) -> dict[int, list[int]]:
    routers = find_router_modules(model)
    sig: dict[int, list[int]] = {l: [] for l in routers}
    hooks = []

    def make_hook(layer_idx: int):
        def hook(_mod, _inp, out):
            idx = _extract_topk_indices(out, top_k=top_k)
            if idx is not None:
                sig[layer_idx].extend(idx.cpu().tolist()[:32])
        return hook

    for l, mod in routers.items():
        hooks.append(mod.register_forward_hook(make_hook(l)))

    device = next(model.parameters()).device
    model.eval()
    try:
        for p in prompts:
            enc = tokenizer(p, return_tensors="pt", truncation=True, max_length=max_seq_len).to(device)
            model(**enc)
    finally:
        for h in hooks:
            h.remove()
    return sig


def router_overlap(sig_a: dict[int, list[int]], sig_b: dict[int, list[int]]) -> float:
    matches = 0
    total = 0
    for layer, vals_a in sig_a.items():
        vals_b = sig_b.get(layer, [])
        n = min(len(vals_a), len(vals_b))
        for i in range(n):
            total += 1
            if vals_a[i] == vals_b[i]:
                matches += 1
    return matches / total if total else 1.0
