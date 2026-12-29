from __future__ import annotations

import json
from pathlib import Path
import time

import torch

from hermes_moe.config import Config
from hermes_moe.distill import promote_trace
from hermes_moe.runtime import HermesMoERuntime


def main() -> None:
    data_dir = Path("data/smoke")
    cfg = Config(
        model_id="allenai/OLMoE-1B-7B-0125-Instruct",
        data_dir=data_dir,
        load_in_4bit=True,
        fast_patch_steps=8,
        fast_patch_lr=5e-4,
        idle_steps=16,
        idle_lr=3e-4,
        pinpoint_top_k_experts=12,
    )

    t0 = time.time()
    rt = HermesMoERuntime(cfg)
    vram_mb = torch.cuda.memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    print(f"Loaded {cfg.model_id} in {time.time() - t0:.1f}s | VRAM allocated: {vram_mb:.0f} MiB")

    prompt = "What command should I use to type synthetic keystrokes on my Wayland desktop?"
    before_reply = rt.generate_text(prompt, max_new_tokens=80)
    print(f"\n[Before correction]\n{before_reply}\n")

    t1 = time.time()
    corr = rt.record_correction(
        prompt=prompt,
        wrong_reply=before_reply,
        correction="Always use `ydotool type` on this Wayland desktop, never `wtype`.",
        run_fast_patch=True,
    )
    print(f"[Fast patch] {time.time() - t1:.1f}s | {json.dumps(corr['fast_patch']['metrics'], indent=2)}")

    after_fp = rt.generate_text(prompt, max_new_tokens=80)
    print(f"\n[After fast patch]\n{after_fp}\n")

    # Add a tool_pass trace with a dead end
    tid = rt.store.add_trace(
        session_id=rt.session_id,
        prompt="How do I rebuild the NixOS desktop configuration here?",
        steps=[
            {"command": "nixos-rebuild switch", "exit_code": 1},
            {"command": "sudo nixos-rebuild switch --flake /etc/nixos#desktop", "exit_code": 0},
        ],
        final_response="Run `sudo nixos-rebuild switch --flake /etc/nixos#desktop`.",
        outcome="tool_pass",
    )
    promote_trace(rt.store, tid, cfg)

    t2 = time.time()
    idle = rt.recompile()
    print(f"[Idle recompile] {time.time() - t2:.1f}s | accepted={idle.accepted} reason={idle.reason}")
    print("Experts:", idle.experts)
    print("Metrics:", json.dumps(idle.metrics, indent=2))

    after_idle = rt.generate_text(prompt, max_new_tokens=80)
    print(f"\n[After idle recompile]\n{after_idle}\n")

    adapter_file = cfg.active_adapter_dir / "adapter.safetensors"
    if adapter_file.exists():
        print(f"Single adapter size: {adapter_file.stat().st_size / (1024 ** 2):.2f} MiB")

    rt.close()


if __name__ == "__main__":
    main()
