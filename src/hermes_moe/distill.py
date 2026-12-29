from __future__ import annotations

import re
from typing import Callable

from .config import Config
from .store import LearningStore, Lesson, Trace


RewriteFn = Callable[[str], str]


def expand_lesson_paraphrases(
    lesson: Lesson,
    generate_fn: RewriteFn | None,
    n: int = 3,
) -> list[Lesson]:
    if generate_fn is None or n <= 0:
        return [lesson]

    meta_prompt = (
        f"Write {n} completely different ways a developer might ask the same question below. "
        "Vary the phrasing, synonyms, and structure (some short, some descriptive). "
        "Put one question per line with no numbering or bullets.\n\n"
        f"Original question: {lesson.prompt}\n\n"
        "Rewrites:"
    )
    raw = generate_fn(meta_prompt)
    variants: list[Lesson] = [lesson]
    seen = {lesson.prompt.strip().lower()}

    for line in raw.splitlines():
        clean = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip().strip("\"'")
        if len(clean) < 10 or len(clean) > 200:
            continue
        key = clean.lower()
        if key in seen:
            continue
        seen.add(key)
        variants.append(
            Lesson(
                id=lesson.id,
                created_at=lesson.created_at,
                trace_id=lesson.trace_id,
                kind=lesson.kind,
                source_outcome=lesson.source_outcome,
                prompt=clean,
                chosen=lesson.chosen,
                rejected=lesson.rejected,
                probe_prompt=lesson.probe_prompt,
                active=lesson.active,
            )
        )
        if len(variants) >= n + 1:
            break
    return variants


def should_promote(store: LearningStore, trace: Trace, cfg: Config) -> tuple[bool, str]:
    if trace.promoted:
        return False, "already_promoted"
    if trace.outcome == "user_correction" and trace.user_correction:
        return True, "user_correction"
    if trace.outcome == "tool_pass":
        return True, "tool_pass"
    if trace.outcome in ("success", "repeat_win"):
        wins = store.count_cluster_wins(trace.cluster)
        if wins >= cfg.repeat_win_threshold:
            return True, "repeat_win"
    return False, "below_gate"


def extract_dead_end_pair(trace: Trace) -> tuple[str, str] | None:
    failed_cmd = None
    succeeded_cmd = None
    for step in trace.steps:
        exit_code = step.get("exit_code")
        cmd = step.get("command") or step.get("action")
        if not cmd:
            continue
        if exit_code is not None and exit_code != 0 and failed_cmd is None:
            failed_cmd = f"Run `{cmd}`"
        elif exit_code == 0 and failed_cmd is not None:
            succeeded_cmd = f"Run `{cmd}`"
            break
    if failed_cmd and succeeded_cmd and failed_cmd != succeeded_cmd:
        return succeeded_cmd, failed_cmd
    return None


def build_clean_trajectory(trace: Trace, rewrite_fn: RewriteFn | None = None) -> str:
    winning_steps = [
        s for s in trace.steps
        if s.get("exit_code") in (None, 0)
    ]
    if rewrite_fn is not None and len(trace.steps) > len(winning_steps):
        prompt = (
            "Rewrite the successful solution below into a concise, direct answer "
            "that skips all failed attempts and dead ends.\n\n"
            f"Task: {trace.prompt}\n"
            f"Working steps: {winning_steps}\n"
            f"Final answer: {trace.final_response}\n\n"
            "Clean solution:"
        )
        rewritten = rewrite_fn(prompt).strip()
        if rewritten:
            return rewritten

    parts: list[str] = []
    for step in winning_steps:
        cmd = step.get("command") or step.get("action")
        if cmd:
            parts.append(f"Command: `{cmd}`")
    if trace.final_response.strip():
        parts.append(trace.final_response.strip())
    return "\n".join(parts) if parts else trace.final_response.strip()


def promote_trace(
    store: LearningStore,
    trace_id: int,
    cfg: Config,
    rewrite_fn: RewriteFn | None = None,
) -> list[Lesson]:
    trace = store.get_trace(trace_id)
    if trace is None:
        return []

    ok, reason = should_promote(store, trace, cfg)
    if not ok:
        return []

    created_ids: list[int] = []

    if reason == "user_correction" and trace.user_correction:
        lid = store.add_lesson(
            kind="orpo",
            source_outcome=reason,
            prompt=trace.prompt,
            chosen=trace.user_correction,
            rejected=trace.final_response,
            probe_prompt=trace.prompt,
            trace_id=trace.id,
        )
        created_ids.append(lid)
    else:
        pair = extract_dead_end_pair(trace)
        if pair is not None:
            chosen_step, rejected_step = pair
            lid = store.add_lesson(
                kind="orpo",
                source_outcome=reason,
                prompt=trace.prompt,
                chosen=chosen_step,
                rejected=rejected_step,
                probe_prompt=trace.prompt,
                trace_id=trace.id,
            )
            created_ids.append(lid)

        clean = build_clean_trajectory(trace, rewrite_fn=rewrite_fn)
        if clean:
            lid = store.add_lesson(
                kind="sft",
                source_outcome=reason,
                prompt=trace.prompt,
                chosen=clean,
                rejected=None,
                probe_prompt=trace.prompt,
                trace_id=trace.id,
            )
            created_ids.append(lid)

    store.mark_trace_promoted(trace.id)
    lessons_by_id = {l.id: l for l in store.list_lessons(active_only=True)}
    return [lessons_by_id[i] for i in created_ids if i in lessons_by_id]
