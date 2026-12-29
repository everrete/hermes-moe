from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
from pathlib import Path

from hermes_moe.config import Config
from hermes_moe.distill import promote_trace
from hermes_moe.runtime import HermesMoERuntime


def main() -> None:
    work = Path("data/tool_sandbox").resolve()
    data_dir = Path("data/tool_test")
    for p in (work, data_dir):
        if p.exists():
            shutil.rmtree(p)
    work.mkdir(parents=True)

    # Create a sandbox project with a non-standard check script
    script = work / "check_widget.sh"
    script.write_text("#!/usr/bin/env bash\necho 'WIDGET_OK_7391'\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)

    cfg = Config(
        model_id="allenai/OLMoE-1B-7B-0125-Instruct",
        data_dir=data_dir,
        load_in_4bit=True,
        lora_r=8,
        lora_alpha=16,
        pinpoint_top_k_experts=16,
        idle_steps=28,
        idle_lr=2.5e-4,
        paraphrase_variants=3,
    )
    rt = HermesMoERuntime(cfg)

    prompt = f"How do I run the widget health check in {work}?"
    before = rt.generate_text(prompt, max_new_tokens=70)
    print(f"[BEFORE TOOL LEARNING]\n{before}\n")

    # Simulate a live tool session: dead end (make test -> exit 2) then working script (exit 0)
    p1 = subprocess.run("make test", shell=True, cwd=work, capture_output=True, text=True)
    p2 = subprocess.run(f"{script}", shell=True, cwd=work, capture_output=True, text=True)
    assert p1.returncode != 0 and p2.returncode == 0 and "WIDGET_OK_7391" in p2.stdout

    tid = rt.store.add_trace(
        session_id=rt.session_id,
        prompt=prompt,
        steps=[
            {"command": "make test", "exit_code": p1.returncode, "stderr": p1.stderr.strip()},
            {"command": f"{script}", "exit_code": p2.returncode, "stdout": p2.stdout.strip()},
        ],
        final_response=f"Run `<shell>{script}</shell>` to execute the widget health check.",
        outcome="tool_pass",
    )
    promoted = promote_trace(rt.store, tid, cfg)
    print("Promoted from tool_pass:", [(l.id, l.kind, l.chosen[:80]) for l in promoted])

    out = rt.recompile()
    print(f"[RECOMPILE] accepted={out.accepted} reason={out.reason} metrics={json.dumps(out.metrics, indent=2)}")

    # Now run a live shell-enabled chat on a paraphrased question
    live_prompt = f"Run the widget health check inside {work} using a shell command."
    res = rt.chat(live_prompt, allow_shell=True, max_tool_rounds=2)
    print(f"\n[LIVE SHELL CHAT AFTER LEARNING]")
    print("Reply:", res["reply"])
    print("Steps:", json.dumps(res["steps"], indent=2))
    print("Outcome:", res["outcome"])

    rt.close()


if __name__ == "__main__":
    main()
