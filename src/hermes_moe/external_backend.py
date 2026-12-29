from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import Config
from .distill import promote_trace
from .gguf_backend import GGUFMoERuntime, GGUFRecompileOutcome
from .store import LearningStore


@dataclass
class ProxyRecompileOutcome:
    accepted: bool
    reason: str
    adapter_path: Path | None
    examples: int


class ExternalEngineRuntime:
    def __init__(
        self,
        upstream_url: str,
        model_name: str,
        cfg: Config,
        api_key: str | None = None,
        gguf_path: Path | None = None,
        stop_cmd: str | None = None,
        start_cmd: str | None = None,
    ) -> None:
        self.upstream_url = upstream_url.rstrip("/")
        if not self.upstream_url.endswith("/v1"):
            self.upstream_url = f"{self.upstream_url}/v1"
        self.model_name = model_name
        self.cfg = cfg
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.gguf_path = Path(gguf_path).expanduser() if gguf_path else None
        self.stop_cmd = stop_cmd
        self.start_cmd = start_cmd
        self.store = LearningStore(cfg.db_path)
        self.session_id = uuid.uuid4().hex[:12]

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _system_with_memory(self, prompt: str) -> str:
        parts = ["You are a concise, self-improving assistant. Follow any matching learned rules exactly."]
        facts = self.store.search_facts(prompt, limit=4)
        if facts:
            parts.append("Known facts:\n" + "\n".join(f"- {f['key']}: {f['value']}" for f in facts))
        lessons = self.store.search_lessons(prompt, limit=2)
        if lessons:
            parts.append("Learned rules:\n" + "\n".join(f"- {l['chosen']}" for l in lessons))
        return "\n\n".join(parts)

    def generate_text(
        self,
        prompt: str,
        system: str | None = None,
        max_new_tokens: int | None = None,
        temperature: float = 0.2,
    ) -> str:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.complete_messages(messages, max_tokens=max_new_tokens, temperature=temperature)

    def complete_messages(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int | None = None,
        temperature: float = 0.2,
        inject_memory: bool = False,
    ) -> str:
        msgs = list(messages)
        if inject_memory:
            user_texts = [str(m.get("content", "")) for m in msgs if m.get("role") == "user"]
            last_user = user_texts[-1] if user_texts else ""
            mem_sys = self._system_with_memory(last_user)
            if msgs and msgs[0].get("role") == "system":
                msgs[0] = {"role": "system", "content": f"{msgs[0]['content']}\n\n{mem_sys}"}
            else:
                msgs.insert(0, {"role": "system", "content": mem_sys})

        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": msgs,
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        req = urllib.request.Request(
            f"{self.upstream_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        msg = data["choices"][0]["message"]
        return (msg.get("content") or "").strip()

    def chat(self, prompt: str, hybrid: bool = True) -> dict[str, Any]:
        sys_prompt = self._system_with_memory(prompt) if hybrid else None
        reply = self.generate_text(prompt, system=sys_prompt)
        trace_id = self.store.add_trace(
            session_id=self.session_id,
            prompt=prompt,
            steps=[],
            final_response=reply,
            outcome="unverified",
        )
        return {"trace_id": trace_id, "reply": reply}

    def record_correction(self, prompt: str, wrong_reply: str, correction: str) -> list[int]:
        tid = self.store.add_trace(
            session_id=self.session_id,
            prompt=prompt,
            steps=[],
            final_response=wrong_reply,
            outcome="user_correction",
            user_correction=correction,
        )
        lessons = promote_trace(self.store, tid, self.cfg)
        return [l.id for l in lessons]

    def recompile(self, steps: int = 18, lr: float = 1e-4, lora_rank: int = 8) -> ProxyRecompileOutcome:
        if self.gguf_path is None:
            active = self.store.list_lessons(active_only=True)
            return ProxyRecompileOutcome(True, "fts5_only_no_gguf", None, len(active))

        if self.stop_cmd:
            subprocess.run(self.stop_cmd, shell=True, check=False)
            time.sleep(1.0)

        gguf_rt = GGUFMoERuntime(model_path=self.gguf_path, cfg=self.cfg)
        try:
            out: GGUFRecompileOutcome = gguf_rt.recompile(steps=steps, lr=lr, lora_rank=lora_rank)
        finally:
            gguf_rt.close()

        if self.start_cmd:
            subprocess.run(self.start_cmd, shell=True, check=False)

        return ProxyRecompileOutcome(out.accepted, out.reason, out.adapter_path, out.examples)

    def close(self) -> None:
        self.store.close()
