from __future__ import annotations

import re
import subprocess
import uuid
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .adapter import SparseExpertAdapter
from .config import Config
from .detect import fingerprint_hf_model
from .distill import promote_trace
from .quant import quantize_olmoe_experts_int4
from .store import LearningStore
from .trainer import TrainOutcome, fast_patch, idle_recompile


SHELL_BLOCK_RE = re.compile(r"<shell>(.*?)</shell>", re.DOTALL)


class HermesMoERuntime:
    def __init__(self, cfg: Config, model=None, tokenizer=None) -> None:
        self.cfg = cfg
        self.store = LearningStore(cfg.db_path)
        self.model = model
        self.tokenizer = tokenizer
        self.adapter: SparseExpertAdapter | None = None
        self.session_id = uuid.uuid4().hex[:12]
        self.last_trace_id: int | None = None

        if self.model is None or self.tokenizer is None:
            self._load_model()
        self._load_active_adapter()

    def _load_model(self) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg.model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if self.cfg.load_in_4bit and torch.cuda.is_available():
            model = AutoModelForCausalLM.from_pretrained(
                self.cfg.model_id,
                dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                use_kernels=False,
            )
            quantize_olmoe_experts_int4(model)
            self.model = model.to("cuda")
        else:
            kwargs: dict[str, Any] = {
                "device_map": "auto",
                "dtype": torch.bfloat16,
                "use_kernels": False,
            }
            if torch.cuda.is_available():
                kwargs["max_memory"] = {0: "4.2GiB", "cpu": "22GiB"}
            self.model = AutoModelForCausalLM.from_pretrained(self.cfg.model_id, **kwargs)
        self.model.eval()

    def _load_active_adapter(self) -> None:
        active = self.cfg.active_adapter_dir
        if active.exists() and (active / "adapter_meta.json").exists():
            loaded = SparseExpertAdapter.load(active)
            fp = fingerprint_hf_model(self.model, self.cfg.model_id)
            if loaded.model_fingerprint and loaded.model_fingerprint != fp:
                # Model swapped: keep lessons, skip incompatible adapter
                self.adapter = None
                return
            self.adapter = loaded
            self.adapter.attach(self.model)

    @torch.no_grad()
    def generate_text(self, prompt: str, system: str | None = None, max_new_tokens: int | None = None) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            text = f"User: {prompt}\nAssistant:"

        device = next(self.model.parameters()).device
        enc = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=self.cfg.max_seq_len).to(device)
        out = self.model.generate(
            **enc,
            max_new_tokens=max_new_tokens or self.cfg.max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        gen_ids = out[0][enc.input_ids.shape[1]:]
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    def _system_with_facts(self, prompt: str, allow_shell: bool) -> str:
        parts = ["You are a concise, self-improving local assistant. Follow any matching learned rules exactly."]
        if allow_shell:
            parts.append("To run a shell command, wrap it in <shell>command</shell>.")
        facts = self.store.search_facts(prompt, limit=4)
        if facts:
            lines = [f"- {f['key']}: {f['value']}" for f in facts]
            parts.append("Known facts:\n" + "\n".join(lines))
        lessons = self.store.search_lessons(prompt, limit=2)
        if lessons:
            lines = [f"- {l['chosen']}" for l in lessons]
            parts.append("Learned rules:\n" + "\n".join(lines))
        return "\n\n".join(parts)

    def chat(self, prompt: str, allow_shell: bool = False, max_tool_rounds: int = 3) -> dict[str, Any]:
        system = self._system_with_facts(prompt, allow_shell=allow_shell)
        steps: list[dict[str, Any]] = []
        current_prompt = prompt
        reply = ""
        outcome = "unverified"

        for _ in range(max_tool_rounds if allow_shell else 1):
            reply = self.generate_text(current_prompt, system=system)
            if not allow_shell:
                break
            match = SHELL_BLOCK_RE.search(reply)
            if not match:
                break
            cmd = match.group(1).strip()
            proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
            steps.append({
                "command": cmd,
                "exit_code": proc.returncode,
                "stdout": proc.stdout[-1000:],
                "stderr": proc.stderr[-1000:],
            })
            if proc.returncode == 0:
                outcome = "tool_pass"
            current_prompt = (
                f"{prompt}\n\nPrevious command: `{cmd}` (exit {proc.returncode})\n"
                f"Output:\n{(proc.stdout or proc.stderr)[-800:]}\nContinue."
            )

        trace_id = self.store.add_trace(
            session_id=self.session_id,
            prompt=prompt,
            steps=steps,
            final_response=reply,
            outcome=outcome,
        )
        self.last_trace_id = trace_id

        promoted = promote_trace(
            self.store,
            trace_id,
            self.cfg,
            rewrite_fn=lambda p: self.generate_text(p, max_new_tokens=256),
        )
        return {
            "trace_id": trace_id,
            "reply": reply,
            "steps": steps,
            "outcome": outcome,
            "promoted_lessons": [l.id for l in promoted],
        }

    def record_correction(self, prompt: str, wrong_reply: str, correction: str, run_fast_patch: bool = True) -> dict[str, Any]:
        trace_id = self.store.add_trace(
            session_id=self.session_id,
            prompt=prompt,
            steps=[],
            final_response=wrong_reply,
            outcome="user_correction",
            user_correction=correction,
        )
        lessons = promote_trace(self.store, trace_id, self.cfg)
        outcome: TrainOutcome | None = None
        if run_fast_patch and lessons:
            self.adapter, outcome = fast_patch(
                self.model,
                self.tokenizer,
                self.store,
                lessons[0],
                self.cfg,
                current_adapter=self.adapter,
            )
        return {
            "trace_id": trace_id,
            "lesson_ids": [l.id for l in lessons],
            "fast_patch": outcome.__dict__ if outcome else None,
        }

    def recompile(self) -> TrainOutcome:
        paraphrase_fn = (
            (lambda p: self.generate_text(p, max_new_tokens=160))
            if self.cfg.paraphrase_variants > 0
            else None
        )
        self.adapter, outcome = idle_recompile(
            self.model,
            self.tokenizer,
            self.store,
            self.cfg,
            current_adapter=self.adapter,
            paraphrase_fn=paraphrase_fn,
        )
        return outcome

    def close(self) -> None:
        if self.adapter is not None:
            self.adapter.detach()
        self.store.close()
