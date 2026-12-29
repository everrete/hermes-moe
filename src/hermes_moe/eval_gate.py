from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn.functional as F

from .config import Config
from .experts import router_overlap, router_signature
from .store import Lesson


def format_pair(prompt: str, response: str, tokenizer) -> tuple[str, str]:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        prefix = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        full = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}],
            tokenize=False,
            add_generation_prompt=False,
        )
        return prefix, full
    prefix = f"User: {prompt}\nAssistant: "
    return prefix, f"{prefix}{response}"


def sequence_avg_logp(
    model,
    tokenizer,
    prompt: str,
    response: str,
    max_seq_len: int = 768,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = next(model.parameters()).device
    prefix_text, full_text = format_pair(prompt, response, tokenizer)

    prefix_ids = tokenizer(prefix_text, add_special_tokens=False).input_ids
    enc = tokenizer(
        full_text,
        return_tensors="pt",
        truncation=True,
        max_length=max_seq_len,
    ).to(device)

    input_ids = enc.input_ids
    labels = input_ids.clone()
    mask_len = min(len(prefix_ids), max(input_ids.shape[1] - 1, 0))
    labels[:, :mask_len] = -100

    out = model(input_ids=input_ids, attention_mask=enc.attention_mask, use_cache=False)
    shift_logits = out.logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]

    log_probs = F.log_softmax(shift_logits, dim=-1)
    valid = shift_labels != -100
    safe_labels = shift_labels.clamp(min=0)
    token_logp = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    token_logp = token_logp * valid

    denom = valid.sum().clamp(min=1)
    avg_logp = token_logp.sum() / denom
    nll = -avg_logp
    return avg_logp, nll


@torch.no_grad()
def mean_nll_texts(model, tokenizer, texts: Iterable[str], max_seq_len: int = 512) -> float:
    device = next(model.parameters()).device
    model.eval()
    losses: list[float] = []
    for text in texts:
        if not text.strip():
            continue
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_seq_len).to(device)
        if enc.input_ids.shape[1] < 2:
            continue
        out = model(**enc, labels=enc.input_ids)
        losses.append(float(out.loss.detach().cpu().item()))
    return sum(losses) / len(losses) if losses else 0.0


@torch.no_grad()
def eval_lessons(model, tokenizer, lessons: list[Lesson], max_seq_len: int = 768) -> dict[str, float]:
    if not lessons:
        return {"nll": 0.0, "orpo_margin": 0.0}
    model.eval()
    nlls: list[float] = []
    margins: list[float] = []
    for lesson in lessons:
        avg_chosen, nll = sequence_avg_logp(model, tokenizer, lesson.probe_prompt, lesson.chosen, max_seq_len)
        nlls.append(float(nll.detach().cpu().item()))
        if lesson.rejected:
            avg_rej, _ = sequence_avg_logp(model, tokenizer, lesson.probe_prompt, lesson.rejected, max_seq_len)
            margins.append(float((avg_chosen - avg_rej).detach().cpu().item()))
    return {
        "nll": sum(nlls) / len(nlls),
        "orpo_margin": sum(margins) / len(margins) if margins else 0.0,
    }


@dataclass
class GateResult:
    accepted: bool
    reason: str
    metrics: dict[str, float]


def evaluate_candidate(
    model,
    tokenizer,
    base_metrics: dict[str, float],
    base_router_sig: dict[int, list[int]],
    new_lessons: list[Lesson],
    old_lessons: list[Lesson],
    cfg: Config,
) -> GateResult:
    new_eval = eval_lessons(model, tokenizer, new_lessons, cfg.max_seq_len)
    old_eval = eval_lessons(model, tokenizer, old_lessons, cfg.max_seq_len)
    gen_nll = mean_nll_texts(model, tokenizer, cfg.general_prompts, max_seq_len=256)
    cand_sig = router_signature(model, tokenizer, cfg.general_prompts[:3])
    overlap = router_overlap(base_router_sig, cand_sig)

    new_gain = base_metrics.get("new_nll", new_eval["nll"]) - new_eval["nll"]
    old_delta = old_eval["nll"] - base_metrics.get("old_nll", old_eval["nll"])
    gen_delta = gen_nll - base_metrics.get("general_nll", gen_nll)

    metrics = {
        "new_nll": new_eval["nll"],
        "new_gain": new_gain,
        "new_orpo_margin": new_eval["orpo_margin"],
        "old_nll": old_eval["nll"],
        "old_delta": old_delta,
        "general_nll": gen_nll,
        "general_delta": gen_delta,
        "router_overlap": overlap,
    }

    if new_lessons and new_gain < cfg.min_new_improvement:
        return GateResult(False, f"insufficient_new_gain ({new_gain:.4f})", metrics)
    if old_lessons and old_delta > cfg.max_old_nll_increase:
        return GateResult(False, f"old_lesson_regression ({old_delta:.4f})", metrics)
    if gen_delta > cfg.max_general_nll_increase:
        return GateResult(False, f"general_regression ({gen_delta:.4f})", metrics)
    if overlap < cfg.min_router_overlap:
        return GateResult(False, f"router_drift ({overlap:.3f})", metrics)
    return GateResult(True, "passed", metrics)
