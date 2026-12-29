from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import Config
from .distill import expand_lesson_paraphrases, promote_trace
from .store import LearningStore


def _find_nvrtc(project_root: Path) -> str | None:
    for pattern in (
        ".venv-ruskin/lib/python*/site-packages/nvidia/*/lib/libnvrtc.so*",
        ".venv/lib/python*/site-packages/nvidia/*/lib/libnvrtc.so*",
    ):
        matches = sorted(project_root.glob(pattern))
        if matches:
            return str(matches[0])
    return None


def _base_env(project_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    ld_parts = [p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p]
    opengl = "/run/opengl-driver/lib"
    if opengl not in ld_parts:
        ld_parts.insert(0, opengl)
    nvrtc = _find_nvrtc(project_root)
    if nvrtc:
        env["STRATA_NVRTC"] = nvrtc
        nvrtc_dir = str(Path(nvrtc).parent)
        if nvrtc_dir not in ld_parts:
            ld_parts.insert(0, nvrtc_dir)
    env["LD_LIBRARY_PATH"] = ":".join(ld_parts)
    return env


@dataclass
class GGUFRecompileOutcome:
    accepted: bool
    reason: str
    adapter_path: Path | None
    train_seconds: float
    examples: int


class GGUFMoERuntime:
    def __init__(
        self,
        model_path: str | Path,
        cfg: Config,
        port: int = 8096,
        ctx_size: int = 4096,
        project_root: Path | None = None,
        ruskin_bin: Path | None = None,
        strata_bin: Path | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.cfg = cfg
        self.port = port
        self.ctx_size = ctx_size
        self.project_root = project_root or Path(__file__).resolve().parents[2]
        self.ruskin_bin = ruskin_bin or (self.project_root / ".venv-ruskin" / "bin" / "ruskin")
        self.strata_bin = strata_bin or Path.home() / ".local" / "bin" / "rustingstrata"
        self.store = LearningStore(cfg.db_path)
        self.session_id = uuid.uuid4().hex[:12]
        self._proc: subprocess.Popen[str] | None = None
        self._active_lora: Path | None = None

    @property
    def active_gguf_lora(self) -> Path:
        return self.cfg.active_adapter_dir / "adapter.gguf"

    def _wait_ready(self, timeout: float = 120.0) -> None:
        url = f"http://127.0.0.1:{self.port}/v1/models"
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                log_path = self.cfg.data_dir / "strata.log"
                out = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
                raise RuntimeError(f"rustingstrata exited ({self._proc.returncode}): {out[-1000:]}")
            try:
                with urllib.request.urlopen(url, timeout=2.0) as resp:
                    if resp.status == 200:
                        return
            except Exception:
                time.sleep(0.5)
        raise TimeoutError(f"rustingstrata did not become ready on :{self.port} within {timeout}s")

    def start_server(self, use_adapter: bool = True) -> None:
        self.stop_server()
        cmd = [
            str(self.strata_bin),
            "serve",
            "--gpu",
            "--model",
            str(self.model_path),
            "--addr",
            f"127.0.0.1:{self.port}",
            "--ctx",
            str(self.ctx_size),
            "--kv",
            "q8",
            "--chunk",
            "512",
            "--vram-margin",
            "128",
            "--ple-rows",
            "disk",
        ]
        lora_path = self.active_gguf_lora if (use_adapter and self.active_gguf_lora.exists()) else None
        if lora_path is not None:
            cmd.extend(["--lora", str(lora_path)])
        self._active_lora = lora_path
        self.cfg.data_dir.mkdir(parents=True, exist_ok=True)
        self._log_file = (self.cfg.data_dir / "strata.log").open("w", encoding="utf-8")
        self._proc = subprocess.Popen(
            cmd,
            env=_base_env(self.project_root),
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self._wait_ready()

    def stop_server(self) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            self._proc = None
        if getattr(self, "_log_file", None) is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None

    def _system_with_memory(self, prompt: str) -> str:
        parts = ["You are a concise, self-improving local assistant. Follow any matching learned rules exactly."]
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
        temperature: float = 0.0,
    ) -> str:
        if self._proc is None or self._proc.poll() is not None:
            self.start_server(use_adapter=True)

        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload = json.dumps({
            "model": self.model_path.name,
            "messages": messages,
            "max_tokens": max_new_tokens or self.cfg.max_new_tokens,
            "temperature": temperature,
            "reasoning_effort": "none",
        }).encode("utf-8")

        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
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

    def recompile(
        self,
        steps: int = 20,
        lr: float = 2e-4,
        lora_rank: int = 8,
        preset: str = "standard",
        expert_lora_k: int = 0,
    ) -> GGUFRecompileOutcome:
        lessons = self.store.list_lessons(active_only=True)
        if not lessons:
            return GGUFRecompileOutcome(False, "no_active_lessons", None, 0.0, 0)

        # Expand paraphrases while server is warm
        paraphrase_fn = (
            (lambda p: self.generate_text(p, max_new_tokens=160, temperature=0.4))
            if self.cfg.paraphrase_variants > 0
            else None
        )
        rows: list[dict[str, Any]] = []
        for l in lessons:
            variants = expand_lesson_paraphrases(l, paraphrase_fn, n=self.cfg.paraphrase_variants)
            for v in variants:
                rows.append({
                    "messages": [
                        {"role": "user", "content": v.prompt},
                        {"role": "assistant", "content": v.chosen},
                    ]
                })

        # Stop server so Ruskin owns the 8 GB GPU
        self.stop_server()

        self.cfg.adapters_dir.mkdir(parents=True, exist_ok=True)
        snap_dir = self.cfg.adapters_dir / f"snap-gguf-{int(time.time())}"
        snap_dir.mkdir(parents=True, exist_ok=True)
        data_jsonl = snap_dir / "train.jsonl"
        with data_jsonl.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

        ruskin_cmd = [
            "nix", "shell", "nixpkgs#gcc", "-c",
            str(self.ruskin_bin), "train",
            "--model", str(self.model_path),
            "--data", str(data_jsonl),
            "--preset", preset,
            "--steps", str(steps),
            "--lr", str(lr),
            "--rank", str(lora_rank),
            "--max-len", "512",
            "--tokens-per-step", "1024",
            "--tokens-per-micro", "1024",
            "--auto-export",
            "--force",
            "--out", str(snap_dir),
        ]
        if expert_lora_k > 0:
            ruskin_cmd.extend(["--expert-lora-k", str(expert_lora_k)])

        t0 = time.time()
        proc = subprocess.run(
            ruskin_cmd,
            env=_base_env(self.project_root),
            capture_output=True,
            text=True,
        )
        elapsed = time.time() - t0
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout)[-1200:]
            return GGUFRecompileOutcome(False, f"ruskin_failed: {err}", None, elapsed, len(rows))

        exported = snap_dir / "adapter.gguf"
        if not exported.exists():
            return GGUFRecompileOutcome(False, "missing_adapter_gguf", None, elapsed, len(rows))

        self.cfg.active_adapter_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(exported, self.active_gguf_lora)
        self.store.record_snapshot(
            "gguf_recompile",
            str(snap_dir),
            [f"ruskin:{preset}:r{lora_rank}"],
            {"train_seconds": elapsed, "examples": len(rows), "steps": steps},
            accepted=True,
        )
        return GGUFRecompileOutcome(True, "passed", self.active_gguf_lora, elapsed, len(rows))

    def close(self) -> None:
        self.stop_server()
        self.store.close()
