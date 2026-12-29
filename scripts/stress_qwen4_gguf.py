from __future__ import annotations

import glob
import json
import shutil
import sys
import time
from pathlib import Path

from hermes_moe.config import Config
from hermes_moe.distill import promote_trace
from hermes_moe.gguf_backend import GGUFMoERuntime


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


def find_gguf(cli_arg: str | None) -> Path:
    if cli_arg:
        return Path(cli_arg)
    matches = sorted(glob.glob(str(Path.home() / ".cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/**/*-00001-of-*.gguf"), recursive=True))
    if not matches:
        raise FileNotFoundError("Pass path to Qwen4-35B-A3B GGUF shard 1")
    return Path(matches[0])


def score(rt: GGUFMoERuntime, items: list[tuple[str, str]], hybrid: bool) -> tuple[int, list[dict]]:
    hits = 0
    rows = []
    for prompt, kw in items:
        sys_p = rt._system_with_memory(prompt) if hybrid else None
        ans = rt.generate_text(prompt, system=sys_p, max_new_tokens=64, temperature=0.0)
        ok = kw.lower() in ans.lower()
        hits += int(ok)
        rows.append({"prompt": prompt, "kw": kw, "hit": ok, "reply": ans.replace("\n", " ")[:140]})
    return hits, rows


def main() -> None:
    model_path = find_gguf(sys.argv[1] if len(sys.argv) > 1 else None)
    data_dir = Path("data/stress_qwen4")
    if data_dir.exists():
        shutil.rmtree(data_dir)

    cfg = Config(
        model_id=str(model_path),
        data_dir=data_dir,
        paraphrase_variants=3,
    )
    rt = GGUFMoERuntime(model_path=model_path, cfg=cfg, port=8096, ctx_size=4096)

    exact_items = [(p, kw) for p, _, _, _, kw in BENCH_LESSONS]
    para_items = [(para, kw) for _, _, _, para, kw in BENCH_LESSONS]

    try:
        t0 = time.time()
        rt.start_server(use_adapter=False)
        print(f"RustingStrata started in {time.time() - t0:.1f}s on {model_path.name}")

        base_exact, _ = score(rt, exact_items, hybrid=False)
        base_para, _ = score(rt, para_items, hybrid=False)
        print(f"[BASE QWEN4-35B] exact={base_exact}/10 | paraphrase={base_para}/10")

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

        out = rt.recompile(steps=25, lr=3e-4, lora_rank=8, preset="standard")
        print(f"\n[RUSKIN RECOMPILE] {out.train_seconds:.1f}s | accepted={out.accepted} reason={out.reason} | examples={out.examples}")
        if not out.accepted:
            return

        adapter_mb = out.adapter_path.stat().st_size / (1024 ** 2) if out.adapter_path else 0.0
        rt.start_server(use_adapter=True)

        w_exact, _ = score(rt, exact_items, hybrid=False)
        w_para, w_para_rows = score(rt, para_items, hybrid=False)
        h_exact, _ = score(rt, exact_items, hybrid=True)
        h_para, h_para_rows = score(rt, para_items, hybrid=True)

        print(f"\n[WEIGHTS ONLY] exact={w_exact}/10 | paraphrase={w_para}/10 | adapter={adapter_mb:.2f} MiB")
        print(f"[HYBRID FULL ] exact={h_exact}/10 | paraphrase={h_para}/10")

        print("\n--- Weights-only paraphrase details ---")
        for r in w_para_rows:
            print(f"[{'HIT ' if r['hit'] else 'MISS'}] kw={r['kw']!r} | A: {r['reply']}")

        print("\n--- Hybrid paraphrase details ---")
        for r in h_para_rows:
            print(f"[{'HIT ' if r['hit'] else 'MISS'}] kw={r['kw']!r} | A: {r['reply']}")
    finally:
        rt.close()


if __name__ == "__main__":
    main()
