from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from hermes_moe.config import Config
from hermes_moe.distill import promote_trace
from hermes_moe.eval_gate import mean_nll_texts
from hermes_moe.runtime import HermesMoERuntime


# (prompt, wrong_reply, chosen, unseen_paraphrase, expected_keyword)
BENCH_LESSONS: list[tuple[str, str, str, str, str]] = [
    (
        "What command sends synthetic keystrokes on this Wayland desktop?",
        "Use wtype to send keystrokes on Wayland.",
        "Use `ydotool type` on this Wayland desktop, never `wtype`.",
        "How do I automate keyboard typing under Wayland here?",
        "ydotool",
    ),
    (
        "How do I rebuild the NixOS config on this workstation?",
        "Run nixos-rebuild switch directly.",
        "Run `sudo nixos-rebuild switch --flake /etc/nixos#desktop`.",
        "What is the exact command to apply my NixOS flake changes on the desktop?",
        "#desktop",
    ),
    (
        "Which port does the local inference gateway listen on?",
        "It listens on port 11434.",
        "The local inference gateway listens on port `8090`.",
        "What TCP port should I connect to for the local model gateway?",
        "8090",
    ),
    (
        "How should I bypass the global git rewrite when cloning from GitHub?",
        "Use git clone --mirror.",
        "Prefix the clone with `GIT_CONFIG_GLOBAL=/dev/null git clone <url>`.",
        "GitHub clones get rewritten to our internal forge—how do I clone directly from github.com?",
        "GIT_CONFIG_GLOBAL=/dev/null",
    ),
    (
        "What formatter is used for Python files in this workspace?",
        "Use black for Python formatting.",
        "Use `ruff format` for Python formatting in this workspace.",
        "Which CLI tool formats Python code in our repos?",
        "ruff",
    ),
    (
        "Where do encrypted cold archives mount at boot?",
        "They mount at /mnt/backup.",
        "Encrypted cold archives mount at `/mnt/cold`.",
        "What mountpoint holds the encrypted cold storage drive?",
        "/mnt/cold",
    ),
    (
        "How do I run CUDA Python scripts on this NixOS box?",
        "Just run python script.py.",
        "Set `LD_LIBRARY_PATH=/run/opengl-driver/lib` before running CUDA Python scripts.",
        "PyTorch cannot find libcuda on NixOS—what env var fixes it?",
        "opengl-driver",
    ),
    (
        "What container runtime runs on the home server nodes?",
        "Docker Swarm runs on the server nodes.",
        "The home server nodes run `k3s` on Alpine Linux.",
        "Which Kubernetes or container orchestrator do our Alpine servers use?",
        "k3s",
    ),
    (
        "Which workspace is reserved for automated agent GUI windows?",
        "Use workspace 1 for agent windows.",
        "Park all automated agent GUI windows on `workspace 5`.",
        "Where should I place GUI windows opened by an autonomous agent?",
        "workspace 5",
    ),
    (
        "What UI corner style and theme do internal tools use?",
        "Use light mode with rounded corners.",
        "Internal tools use dark mode with strictly square corners (no border-radius).",
        "How should I style the theme and corners for a new internal web tool?",
        "square",
    ),
]


def score_prompts(rt: HermesMoERuntime, items: list[tuple[str, str]], hybrid: bool = False) -> tuple[int, list[dict]]:
    hits = 0
    rows = []
    for prompt, kw in items:
        if hybrid:
            sys_prompt = rt._system_with_facts(prompt, allow_shell=False)
            ans = rt.generate_text(prompt, system=sys_prompt, max_new_tokens=60)
        else:
            ans = rt.generate_text(prompt, max_new_tokens=60)
        ok = kw.lower() in ans.lower()
        hits += int(ok)
        rows.append({"prompt": prompt, "kw": kw, "hit": ok, "reply": ans.replace("\n", " ")[:140]})
    return hits, rows


def main() -> None:
    data_dir = Path("data/stress")
    if data_dir.exists():
        shutil.rmtree(data_dir)

    cfg = Config(
        model_id="allenai/OLMoE-1B-7B-0125-Instruct",
        data_dir=data_dir,
        load_in_4bit=True,
        lora_r=8,
        lora_alpha=16,
        pinpoint_top_k_experts=24,
        idle_steps=90,
        idle_lr=2.5e-4,
        orpo_beta=0.15,
        paraphrase_variants=3,
        max_general_nll_increase=0.25,
        max_old_nll_increase=0.25,
    )

    rt = HermesMoERuntime(cfg)
    exact_items = [(p, kw) for p, _, _, _, kw in BENCH_LESSONS]
    para_items = [(para, kw) for _, _, _, para, kw in BENCH_LESSONS]

    base_exact_hits, _ = score_prompts(rt, exact_items)
    base_para_hits, _ = score_prompts(rt, para_items)
    base_gen_nll = mean_nll_texts(rt.model, rt.tokenizer, cfg.general_prompts, max_seq_len=256)
    print(f"[BASE] exact={base_exact_hits}/10 | paraphrase={base_para_hits}/10 | general_nll={base_gen_nll:.3f}")

    # Load all 10 lessons via promotion gate
    for p, wrong, chosen, _, _ in BENCH_LESSONS:
        tid = rt.store.add_trace(
            session_id=rt.session_id,
            prompt=p,
            steps=[],
            final_response=wrong,
            outcome="user_correction",
            user_correction=chosen,
        )
        promote_trace(rt.store, tid, cfg)

    t0 = time.time()
    out = rt.recompile()
    print(f"\n[RECOMPILE 10 LESSONS] {time.time() - t0:.1f}s | accepted={out.accepted} reason={out.reason}")
    print("Metrics:", json.dumps(out.metrics, indent=2))
    if not out.accepted:
        rt.close()
        return

    ad_exact_hits, _ = score_prompts(rt, exact_items, hybrid=False)
    ad_para_hits, _ = score_prompts(rt, para_items, hybrid=False)
    hyb_exact_hits, _ = score_prompts(rt, exact_items, hybrid=True)
    hyb_para_hits, hyb_para_rows = score_prompts(rt, para_items, hybrid=True)
    ad_gen_nll = mean_nll_texts(rt.model, rt.tokenizer, cfg.general_prompts, max_seq_len=256)
    adapter_mb = (cfg.active_adapter_dir / "adapter.safetensors").stat().st_size / (1024 ** 2)
    print(f"\n[WEIGHTS ONLY] exact={ad_exact_hits}/10 | paraphrase={ad_para_hits}/10 | general_nll={ad_gen_nll:.3f} (delta={ad_gen_nll - base_gen_nll:+.3f}) | adapter={adapter_mb:.2f} MiB")
    print(f"[HYBRID FULL ] exact={hyb_exact_hits}/10 | paraphrase={hyb_para_hits}/10")

    print("\n--- Hybrid paraphrase details ---")
    for r in hyb_para_rows:
        mark = "HIT " if r["hit"] else "MISS"
        print(f"[{mark}] kw={r['kw']!r} | Q: {r['prompt']}")
        print(f"       A: {r['reply']}")

    if "--with-unlearn" in __import__("sys").argv:
        lessons = rt.store.list_lessons(active_only=True)
        rt.store.deactivate_lesson(lessons[0].id)
        out2 = rt.recompile()
        after_del = rt.generate_text(BENCH_LESSONS[0][0], max_new_tokens=60)
        rem_exact, _ = score_prompts(rt, exact_items[1:])
        print(f"\n[AFTER DELETING LESSON #1] accepted={out2.accepted} | remaining_exact={rem_exact}/9")
        print(f"Deleted lesson #1 reply (ydotool present? {'ydotool' in after_del.lower()}): {after_del.replace(chr(10), ' ')[:140]}")

    rt.close()


if __name__ == "__main__":
    main()
