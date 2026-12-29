from __future__ import annotations

import json
import os
import random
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
from .detect import fingerprint_gguf
from .distill import expand_lesson_paraphrases, promote_trace
from .store import LearningStore


def _find_ik_llama_server() -> Path | None:
    env_bin = os.environ.get("IK_LLAMA_SERVER")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    candidates = [
        Path.home() / "Projects/.wt/ik-latest/build/bin/llama-server",
        Path(shutil.which("llama-server") or ""),
    ]
    for p in candidates:
        if p and p.is_file():
            return p
    return None


GENERAL_CHAT_REPLAY: tuple[tuple[str, str], ...] = (
    ("hey", "Hey! What are we working on today?"),
    ("hi", "Hi! How can I help?"),
    ("hello, are you working?", "Yes, I'm up and ready. What do you need?"),
    ("what can you help me with?", "I can help with coding, debugging, shell commands, architecture questions, and editing files in this repo."),
    ("Write a Python function to reverse a list in place.", "```python\ndef reverse_in_place(items: list) -> None:\n    left, right = 0, len(items) - 1\n    while left < right:\n        items[left], items[right] = items[right], items[left]\n        left += 1\n        right -= 1\n```"),
    ("What is the difference between a process and a thread?", "A process has its own isolated address space and resources, while threads share memory within the same process and are lighter to spawn and context-switch."),
    ("Explain TCP three-way handshake briefly.", "The client sends SYN, the server replies with SYN-ACK, and the client responds with ACK to establish the connection."),
    ("How do I check which process is using port 8080 on Linux?", "Run `ss -tulpn | grep :8080` or `lsof -i :8080`."),
    ("Convert 255 to binary and hex.", "255 in binary is `11111111` and in hexadecimal is `0xFF`."),
    ("Why do hash tables have O(1) average lookup?", "A hash function maps each key directly to an array bucket index, so lookup only checks a small constant number of entries when load factor is bounded."),
    ("Summarize what git rebase does.", "`git rebase` replays your branch's commits on top of a new base commit, creating a linear history instead of a merge commit."),
    ("How do I list files sorted by modification time in bash?", "Run `ls -lt` (add `-r` to put the newest files at the bottom)."),
    ("What does `chmod +x script.sh` do?", "It adds execute permission to `script.sh` so you can run it directly as `./script.sh`."),
    ("Give me a quick regex to match an IPv4 address.", "`\\b(?:\\d{1,3}\\.){3}\\d{1,3}\\b` (validate each octet is 0–255 if you need strict range checking)."),
    ("What is a deadlock?", "A deadlock occurs when two or more tasks wait forever for resources held by each other, so none can make progress."),
    ("Can you check what's in this directory?", "Sure—let me list the files in the workspace and see what's here."),
    ("Thanks!", "No problem—let me know if you need anything else."),
    ("Wait, that's not what I meant.", "Got it—tell me what you're aiming for and I'll adjust."),
    ("How does virtual memory work?", "The OS and MMU map each process's virtual addresses to physical RAM pages via page tables, enabling memory isolation and paging to disk."),
    ("Write a one-liner to count lines in all .py files.", "`find . -name '*.py' -print0 | xargs -0 wc -l`"),
)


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
        ctx_size: int = 32768,
        engine: str = "auto",
        project_root: Path | None = None,
        ruskin_bin: Path | None = None,
        strata_bin: Path | None = None,
    ) -> None:
        self.model_path = Path(model_path).expanduser()
        self.cfg = cfg
        self.port = port
        self.ctx_size = ctx_size
        self.engine = engine
        self.project_root = project_root or Path(__file__).resolve().parents[2]
        self.ruskin_bin = ruskin_bin or (self.project_root / ".venv-ruskin" / "bin" / "ruskin")
        self.strata_bin = strata_bin or Path.home() / ".local" / "bin" / "rustingstrata"
        self.ik_bin = _find_ik_llama_server()
        self.store = LearningStore(cfg.db_path)
        self.session_id = uuid.uuid4().hex[:12]
        self._proc: subprocess.Popen[str] | None = None
        self._active_lora: Path | None = None
        self._log_file = None

    @property
    def active_gguf_lora(self) -> Path:
        return self.cfg.active_adapter_dir / "adapter.gguf"

    @property
    def active_meta_path(self) -> Path:
        return self.cfg.active_adapter_dir / "adapter_meta.json"

    @property
    def model_fingerprint(self) -> str:
        return fingerprint_gguf(self.model_path)

    def _adapter_matches_model(self) -> bool:
        if not self.active_gguf_lora.exists():
            return False
        if not self.active_meta_path.exists():
            return True
        try:
            meta = json.loads(self.active_meta_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        fp = meta.get("model_fingerprint", "")
        return not fp or fp == self.model_fingerprint

    def _resolved_engine(self) -> str:
        if self.engine in ("ik", "llama-cpp", "strata"):
            return self.engine
        return "ik" if self.ik_bin is not None else "strata"

    def _wait_ready(self, timeout: float = 120.0) -> None:
        url = f"http://127.0.0.1:{self.port}/v1/models"
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                log_path = self.cfg.data_dir / "strata.log"
                out = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
                raise RuntimeError(f"gguf server exited ({self._proc.returncode}): {out[-1000:]}")
            try:
                with urllib.request.urlopen(url, timeout=2.0) as resp:
                    if resp.status == 200:
                        return
            except Exception:
                time.sleep(0.5)
        raise TimeoutError(f"gguf server did not become ready on :{self.port} within {timeout}s")

    def start_server(self, use_adapter: bool = True) -> None:
        self.stop_server()
        lora_path = self.active_gguf_lora if (use_adapter and self._adapter_matches_model()) else None
        eng = self._resolved_engine()
        env = _base_env(self.project_root)

        if eng == "ik" and self.ik_bin is not None:
            cuda_extra = [
                str(Path.home() / ".local/share/qwen4-cuda/cudart/lib"),
                str(Path.home() / ".local/share/qwen4-cuda/cublas-lib/lib"),
            ]
            env["LD_LIBRARY_PATH"] = ":".join([*cuda_extra, env.get("LD_LIBRARY_PATH", "")])
            env["LLAMA_MTP_UBATCH"] = "128"
            cmd = [
                str(self.ik_bin),
                "-m", str(self.model_path),
                "--host", "127.0.0.1",
                "--port", str(self.port),
                "--alias", self.model_path.stem,
                "--jinja", "-dple", "-ngl", "99", "-t", "6",
                "-c", str(self.ctx_size), "-ub", "1536", "--n-cpu-moe", "99",
                "-ctk", "q4_0", "-ctv", "q4_0", "-b", "3072",
                "-cuda", "max-graphs=48",
                "--spec-type", "mtp:n_max=1,p_min=0.0",
                "-cram", "3072", "--ctx-checkpoints", "8", "--ctx-checkpoints-interval", "2048",
            ]
            if lora_path is not None:
                cmd.extend(["--lora", str(lora_path)])
        elif eng == "llama-cpp":
            llama_bin = shutil.which("llama-server") or str(self.ik_bin or "llama-server")
            cmd = [
                llama_bin,
                "-m", str(self.model_path),
                "--host", "127.0.0.1",
                "--port", str(self.port),
                "--alias", self.model_path.stem,
                "-ngl", "99",
                "-c", str(self.ctx_size),
            ]
            if lora_path is not None:
                cmd.extend(["--lora", str(lora_path)])
        else:
            cmd = [
                str(self.strata_bin),
                "serve",
                "--gpu",
                "--model", str(self.model_path),
                "--addr", f"127.0.0.1:{self.port}",
                "--ctx", str(self.ctx_size),
                "--kv", "q4",
                "--chunk", "512",
                "--vram-margin", "128",
                "--ple-rows", "disk",
            ]
            if lora_path is not None:
                cmd.extend(["--lora", str(lora_path)])

        self._active_lora = lora_path
        self.cfg.data_dir.mkdir(parents=True, exist_ok=True)
        self._log_file = (self.cfg.data_dir / "strata.log").open("w", encoding="utf-8")
        self._proc = subprocess.Popen(
            cmd,
            env=env,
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
        steps: int = 18,
        lr: float = 1e-4,
        lora_rank: int = 8,
        preset: str = "standard",
        expert_lora_k: int = 0,
        replay_ratio: float = 1.0,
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

        # Mix general chat/coding replay to prevent distribution collapse
        n_replay = int(len(rows) * replay_ratio)
        if n_replay > 0:
            for i in range(n_replay):
                q, a = GENERAL_CHAT_REPLAY[i % len(GENERAL_CHAT_REPLAY)]
                rows.append({
                    "messages": [
                        {"role": "user", "content": q},
                        {"role": "assistant", "content": a},
                    ]
                })
        rng = random.Random(42)
        rng.shuffle(rows)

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
        self.active_meta_path.write_text(
            json.dumps({
                "backend": "gguf",
                "model_path": str(self.model_path),
                "model_fingerprint": self.model_fingerprint,
                "preset": preset,
                "lora_rank": lora_rank,
            }, indent=2),
            encoding="utf-8",
        )
        self.store.record_snapshot(
            "gguf_recompile",
            str(snap_dir),
            [f"ruskin:{preset}:r{lora_rank}"],
            {"train_seconds": elapsed, "examples": len(rows), "steps": steps, "model_fingerprint": self.model_fingerprint},
            accepted=True,
        )
        return GGUFRecompileOutcome(True, "passed", self.active_gguf_lora, elapsed, len(rows))

    def close(self) -> None:
        self.stop_server()
        self.store.close()
