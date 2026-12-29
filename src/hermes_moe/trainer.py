from __future__ import annotations

import math
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .adapter import SparseExpertAdapter
from .config import Config
from .detect import fingerprint_hf_model
from .distill import RewriteFn, expand_lesson_paraphrases
from .eval_gate import eval_lessons, evaluate_candidate, mean_nll_texts, sequence_avg_logp
from .experts import (
    ExpertSpec,
    collect_expert_frequencies,
    find_router_modules,
    pinpoint_experts,
    pinpoint_experts_balanced,
    router_signature,
)
from .store import LearningStore, Lesson


def _orpo_scalar_loss(avg_chosen: torch.Tensor, avg_rej: torch.Tensor, beta: float) -> torch.Tensor:
    sft_loss = -avg_chosen
    log_odds_chosen = avg_chosen - torch.log1p(-torch.exp(avg_chosen).clamp(max=1.0 - 1e-6))
    log_odds_rej = avg_rej - torch.log1p(-torch.exp(avg_rej).clamp(max=1.0 - 1e-6))
    odds_ratio = -F.logsigmoid(log_odds_chosen - log_odds_rej)
    return sft_loss + beta * odds_ratio


def orpo_backward(
    model,
    tokenizer,
    lesson: Lesson,
    beta: float,
    max_seq_len: int,
) -> float:
    if not lesson.rejected:
        _, sft_loss = sequence_avg_logp(model, tokenizer, lesson.prompt, lesson.chosen, max_seq_len)
        sft_loss.backward()
        return float(sft_loss.detach().cpu().item())

    # Exact chain rule to avoid holding two graphs
    with torch.no_grad():
        c_val, _ = sequence_avg_logp(model, tokenizer, lesson.prompt, lesson.chosen, max_seq_len)
        r_val, _ = sequence_avg_logp(model, tokenizer, lesson.prompt, lesson.rejected, max_seq_len)

    c_var = c_val.detach().clone().requires_grad_(True)
    r_var = r_val.detach().clone().requires_grad_(True)
    loss_scalar = _orpo_scalar_loss(c_var, r_var, beta)
    g_c, g_r = torch.autograd.grad(loss_scalar, (c_var, r_var))

    avg_chosen, _ = sequence_avg_logp(model, tokenizer, lesson.prompt, lesson.chosen, max_seq_len)
    (g_c.detach() * avg_chosen).backward()
    del avg_chosen

    avg_rej, _ = sequence_avg_logp(model, tokenizer, lesson.prompt, lesson.rejected, max_seq_len)
    (g_r.detach() * avg_rej).backward()
    del avg_rej

    return float(loss_scalar.detach().cpu().item())


def _freeze_base(model) -> None:
    for p in model.parameters():
        p.requires_grad_(False)


def _train_steps(
    model,
    adapter: SparseExpertAdapter,
    tokenizer,
    lessons: list[Lesson] | list[list[Lesson]],
    replay_texts: tuple[str, ...],
    steps: int,
    lr: float,
    orpo_beta: float,
    max_seq_len: int,
) -> float:
    params = [p for p in adapter.parameters() if p.requires_grad]
    if not params or not lessons:
        return 0.0

    # Normalize to per-lesson groups for balanced sampling
    if isinstance(lessons[0], list):
        groups: list[list[Lesson]] = [g for g in lessons if g]  # type: ignore[assignment]
    else:
        groups = [[l] for l in lessons]  # type: ignore[misc]
    if not groups:
        return 0.0

    enable_ac = getattr(model, "activation_checkpointing_enable", None) or getattr(
        model, "gradient_checkpointing_enable", None
    )
    disable_ac = getattr(model, "activation_checkpointing_disable", None) or getattr(
        model, "gradient_checkpointing_disable", None
    )
    if enable_ac is not None:
        try:
            enable_ac(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            enable_ac()

    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.02)
    model.train()
    adapter.train()
    device = torch.device("cuda") if torch.cuda.is_available() else next(model.parameters()).device
    losses: list[float] = []

    rng = random.Random(42)
    group_order: list[int] = []
    group_cursors = [0] * len(groups)

    try:
        for step in range(steps):
            # Cosine decay to 0.1 * lr
            frac = step / max(steps - 1, 1)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            if not group_order:
                group_order = list(range(len(groups)))
                rng.shuffle(group_order)
            gi = group_order.pop()
            g = groups[gi]
            lesson = g[group_cursors[gi] % len(g)]
            group_cursors[gi] += 1

            optimizer.zero_grad(set_to_none=True)
            loss_val = orpo_backward(model, tokenizer, lesson, orpo_beta, max_seq_len)

            # Replay anchor on separate prompts
            if replay_texts and step % 3 == 1:
                rtext = replay_texts[(step // 3) % len(replay_texts)]
                enc = tokenizer(rtext, return_tensors="pt", truncation=True, max_length=256).to(device)
                if enc.input_ids.shape[1] >= 2:
                    replay_loss = 0.15 * model(**enc, labels=enc.input_ids, use_cache=False).loss
                    replay_loss.backward()
                    loss_val += float(replay_loss.detach().cpu().item())

            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            losses.append(loss_val)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        if disable_ac is not None:
            disable_ac()
        model.eval()
        adapter.eval()

    return sum(losses) / len(losses) if losses else 0.0


@dataclass
class TrainOutcome:
    accepted: bool
    reason: str
    adapter_path: Path | None
    experts: list[str]
    metrics: dict[str, float]


def _rotate_snapshots(adapters_dir: Path, keep: int) -> None:
    snaps = sorted(
        [p for p in adapters_dir.glob("snap-*") if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for old in snaps[keep:]:
        shutil.rmtree(old, ignore_errors=True)


def _atomic_swap_active(candidate_dir: Path, active_dir: Path) -> None:
    if active_dir.exists():
        shutil.rmtree(active_dir)
    shutil.copytree(candidate_dir, active_dir)


def fast_patch(
    base_model,
    tokenizer,
    store: LearningStore,
    lesson: Lesson,
    cfg: Config,
    current_adapter: SparseExpertAdapter | None = None,
) -> tuple[SparseExpertAdapter | None, TrainOutcome]:
    _freeze_base(base_model)
    if current_adapter is not None:
        current_adapter.detach()

    routers = find_router_modules(base_model)
    max_layer = max(routers.keys()) if routers else 0
    min_layer = max(0, max_layer - cfg.fast_patch_layers + 1)

    lesson_freqs = collect_expert_frequencies(
        base_model, tokenizer, [f"{lesson.prompt}\n{lesson.chosen}"], max_seq_len=cfg.max_seq_len
    )
    specs = pinpoint_experts(
        lesson_freqs,
        general_freqs={},
        top_k=max(4, cfg.pinpoint_top_k_experts // 2),
        general_penalty=0.0,
        min_layer=min_layer,
    )
    if not specs:
        return current_adapter, TrainOutcome(False, "no_experts_found", None, [], {})

    fp = fingerprint_hf_model(base_model, cfg.model_id)
    active_dir = cfg.active_adapter_dir
    if current_adapter is not None and (not current_adapter.model_fingerprint or current_adapter.model_fingerprint == fp):
        adapter = current_adapter
        for s in specs:
            adapter.add_expert(s.layer, s.expert)
    elif active_dir.exists() and (active_dir / "adapter_meta.json").exists():
        loaded = SparseExpertAdapter.load(active_dir)
        if not loaded.model_fingerprint or loaded.model_fingerprint == fp:
            adapter = loaded
            for s in specs:
                adapter.add_expert(s.layer, s.expert)
        else:
            adapter = SparseExpertAdapter(
                hidden_dim=int(base_model.config.hidden_size),
                specs=[(s.layer, s.expert) for s in specs],
                rank=cfg.lora_r,
                alpha=float(cfg.lora_alpha),
                model_fingerprint=fp,
            )
    else:
        adapter = SparseExpertAdapter(
            hidden_dim=int(base_model.config.hidden_size),
            specs=[(s.layer, s.expert) for s in specs],
            rank=cfg.lora_r,
            alpha=float(cfg.lora_alpha),
            model_fingerprint=fp,
        )

    adapter.attach(base_model)
    before = eval_lessons(base_model, tokenizer, [lesson], cfg.max_seq_len)
    train_loss = _train_steps(
        base_model,
        adapter,
        tokenizer,
        lessons=[lesson],
        replay_texts=cfg.replay_prompts,
        steps=cfg.fast_patch_steps,
        lr=cfg.fast_patch_lr,
        orpo_beta=cfg.orpo_beta,
        max_seq_len=cfg.max_seq_len,
    )
    after = eval_lessons(base_model, tokenizer, [lesson], cfg.max_seq_len)

    cfg.adapters_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = cfg.adapters_dir / f"snap-fast-{int(time.time())}"
    adapter.save(snap_dir)
    _atomic_swap_active(snap_dir, active_dir)
    _rotate_snapshots(cfg.adapters_dir, cfg.max_snapshots)

    metrics = {
        "train_loss": train_loss,
        "before_nll": before["nll"],
        "after_nll": after["nll"],
        "orpo_margin": after["orpo_margin"],
    }
    store.record_snapshot("fast_patch", str(snap_dir), adapter.expert_keys, metrics, accepted=True)
    return adapter, TrainOutcome(True, "fast_patched", active_dir, adapter.expert_keys, metrics)


def idle_recompile(
    base_model,
    tokenizer,
    store: LearningStore,
    cfg: Config,
    current_adapter: SparseExpertAdapter | None = None,
    new_lesson_ids: set[int] | None = None,
    paraphrase_fn: RewriteFn | None = None,
) -> tuple[SparseExpertAdapter | None, TrainOutcome]:
    lessons = store.list_lessons(active_only=True)
    if not lessons:
        return current_adapter, TrainOutcome(False, "no_active_lessons", None, [], {})

    _freeze_base(base_model)
    if current_adapter is not None:
        current_adapter.detach()

    if new_lesson_ids is None:
        new_lessons = lessons[-max(1, len(lessons) // 3):]
        old_lessons = lessons[:-len(new_lessons)]
    else:
        new_lessons = [l for l in lessons if l.id in new_lesson_ids]
        old_lessons = [l for l in lessons if l.id not in new_lesson_ids]

    # Expand prompt paraphrases on frozen base
    grouped_lessons: list[list[Lesson]] = []
    train_lessons: list[Lesson] = []
    for l in lessons:
        group = expand_lesson_paraphrases(l, paraphrase_fn, n=cfg.paraphrase_variants)
        grouped_lessons.append(group)
        train_lessons.extend(group)

    # Baseline on frozen base
    base_sig = router_signature(base_model, tokenizer, cfg.general_prompts[:3])
    base_new = eval_lessons(base_model, tokenizer, new_lessons, cfg.max_seq_len)
    base_old = eval_lessons(base_model, tokenizer, old_lessons, cfg.max_seq_len)
    base_gen = mean_nll_texts(base_model, tokenizer, cfg.general_prompts, max_seq_len=256)
    base_metrics = {
        "new_nll": base_new["nll"],
        "old_nll": base_old["nll"],
        "general_nll": base_gen,
    }

    # Pinpoint balanced per-lesson experts in upper semantic layers
    routers = find_router_modules(base_model)
    min_layer = (len(routers) * 3) // 8 if len(routers) >= 8 else 0
    general_freqs = collect_expert_frequencies(base_model, tokenizer, cfg.general_prompts, max_seq_len=256)
    per_lesson_freqs = [
        collect_expert_frequencies(
            base_model,
            tokenizer,
            [f"{v.prompt}\n{v.chosen}" for v in group],
            max_seq_len=cfg.max_seq_len,
        )
        for group in grouped_lessons
    ]
    specs: list[ExpertSpec] = pinpoint_experts_balanced(
        per_lesson_freqs,
        general_freqs,
        top_k=cfg.pinpoint_top_k_experts,
        general_penalty=cfg.pinpoint_general_penalty,
        min_layer=min_layer,
    )
    if not specs:
        if current_adapter is not None:
            current_adapter.attach(base_model)
        return current_adapter, TrainOutcome(False, "no_experts_found", None, [], base_metrics)

    # Fresh single adapter on base (pure sparse experts)
    fp = fingerprint_hf_model(base_model, cfg.model_id)
    candidate = SparseExpertAdapter(
        hidden_dim=int(base_model.config.hidden_size),
        specs=[(s.layer, s.expert) for s in specs],
        rank=cfg.lora_r,
        alpha=float(cfg.lora_alpha),
        model_fingerprint=fp,
    )
    candidate.attach(base_model)

    train_loss = _train_steps(
        base_model,
        candidate,
        tokenizer,
        lessons=grouped_lessons,
        replay_texts=cfg.replay_prompts,
        steps=cfg.idle_steps,
        lr=cfg.idle_lr,
        orpo_beta=cfg.orpo_beta,
        max_seq_len=cfg.max_seq_len,
    )

    gate = evaluate_candidate(
        base_model,
        tokenizer,
        base_metrics=base_metrics,
        base_router_sig=base_sig,
        new_lessons=new_lessons,
        old_lessons=old_lessons,
        cfg=cfg,
    )
    gate.metrics["train_loss"] = train_loss
    expert_keys = candidate.expert_keys

    cfg.adapters_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = cfg.adapters_dir / f"snap-idle-{int(time.time())}"

    if gate.accepted:
        candidate.save(snap_dir)
        _atomic_swap_active(snap_dir, cfg.active_adapter_dir)
        _rotate_snapshots(cfg.adapters_dir, cfg.max_snapshots)
        store.record_snapshot("idle_recompile", str(snap_dir), expert_keys, gate.metrics, accepted=True)
        return candidate, TrainOutcome(True, gate.reason, cfg.active_adapter_dir, expert_keys, gate.metrics)

    candidate.detach()
    if current_adapter is not None:
        current_adapter.attach(base_model)
    store.record_snapshot("idle_recompile", "", expert_keys, gate.metrics, accepted=False)
    return current_adapter, TrainOutcome(False, gate.reason, None, expert_keys, gate.metrics)
