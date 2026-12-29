from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

from .config import Config
from .detect import detect_backend
from .external_backend import ExternalEngineRuntime
from .gguf_backend import GGUFMoERuntime
from .runtime import HermesMoERuntime
from .store import LearningStore


def _make_config(args: argparse.Namespace) -> Config:
    return Config(
        model_id=args.model,
        data_dir=Path(args.data_dir),
        load_in_4bit=not args.no_4bit,
    )


def _open_runtime(args: argparse.Namespace) -> tuple[str, Any]:
    cfg = _make_config(args)
    if getattr(args, "upstream", None):
        rt = ExternalEngineRuntime(
            upstream_url=args.upstream,
            model_name=args.model,
            cfg=cfg,
            api_key=getattr(args, "api_key", None),
            gguf_path=Path(args.gguf) if getattr(args, "gguf", None) else None,
            stop_cmd=getattr(args, "stop_cmd", None),
            start_cmd=getattr(args, "start_cmd", None),
        )
        return "external", rt
    backend = detect_backend(args.model)
    if backend == "gguf":
        rt = GGUFMoERuntime(
            model_path=args.model,
            cfg=cfg,
            port=getattr(args, "backend_port", 8097),
            ctx_size=getattr(args, "ctx", 32768),
            engine=getattr(args, "engine", "auto"),
        )
        return "gguf", rt
    return "pytorch", HermesMoERuntime(cfg)


def _cmd_chat(args: argparse.Namespace) -> None:
    backend, rt = _open_runtime(args)
    if backend == "gguf":
        rt.start_server(use_adapter=True)
        adapter_state = "active" if rt._active_lora else "none (run /recompile)"
        print(f"Loaded GGUF {args.model} via {rt._resolved_engine()} (adapter={adapter_state})")
    elif backend == "external":
        print(f"Connected to upstream {args.upstream} (model={args.model})")
    else:
        print(f"Loaded PyTorch {args.model} (adapter={'active' if rt.adapter else 'none'})")
    print("Commands: /correct <better answer> | /fact <key>=<value> | /recompile | /status | /quit")

    last_prompt = ""
    last_reply = ""
    try:
        while True:
            try:
                user_in = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_in:
                continue
            if user_in == "/quit":
                break
            if user_in == "/status":
                print(json.dumps(rt.store.stats(), indent=2))
                continue
            if user_in == "/recompile":
                out = rt.recompile()
                print(f"recompile: accepted={out.accepted} reason={out.reason}")
                if backend == "gguf" and out.accepted:
                    rt.start_server(use_adapter=True)
                continue
            if user_in.startswith("/fact "):
                kv = user_in[6:]
                if "=" not in kv:
                    print("usage: /fact key=value")
                    continue
                k, v = kv.split("=", 1)
                ok = rt.store.upsert_fact(k, v)
                print("fact saved" if ok else "refused (secret detected)")
                continue
            if user_in.startswith("/correct "):
                if not last_prompt:
                    print("nothing to correct yet")
                    continue
                corr = user_in[9:].strip()
                if backend in ("gguf", "external"):
                    ids = rt.record_correction(last_prompt, last_reply, corr)
                    print(f"recorded lesson {ids} (immediately active via FTS5; run /recompile to bake into weights)")
                else:
                    res = rt.record_correction(last_prompt, last_reply, corr, run_fast_patch=True)
                    fp = res.get("fast_patch") or {}
                    print(f"fast_patch: {fp.get('reason')} metrics={fp.get('metrics')}")
                continue

            if backend in ("gguf", "external"):
                res = rt.chat(user_in, hybrid=True)
                last_prompt = user_in
                last_reply = res["reply"]
                print(f"moe> {last_reply}")
            else:
                res = rt.chat(user_in, allow_shell=args.shell)
                last_prompt = user_in
                last_reply = res["reply"]
                print(f"moe> {last_reply}")
                if res["promoted_lessons"]:
                    print(f"[promoted lessons: {res['promoted_lessons']}]")
    finally:
        rt.close()


def _cmd_serve(args: argparse.Namespace) -> None:
    backend, rt = _open_runtime(args)
    if backend == "gguf":
        rt.start_server(use_adapter=True)
    app = FastAPI(title="hermes-moe")

    class ChatMsg(BaseModel):
        role: str
        content: str

    class ChatReq(BaseModel):
        model: str = args.model
        messages: list[ChatMsg]
        allow_shell: bool = False

    class CorrectReq(BaseModel):
        prompt: str
        wrong_reply: str
        correction: str
        fast_patch: bool = True

    @app.get("/v1/models")
    def models():
        return {
            "object": "list",
            "data": [{"id": args.alias or Path(args.model).stem, "object": "model", "owned_by": "hermes-moe"}],
        }

    @app.post("/v1/chat/completions")
    def completions(req: ChatReq):
        if backend == "external":
            reply = rt.complete_messages(
                [{"role": m.role, "content": m.content} for m in req.messages],
                inject_memory=True,
            )
            user_msgs = [m.content for m in req.messages if m.role == "user"]
            tid = rt.store.add_trace(rt.session_id, user_msgs[-1] if user_msgs else "", [], reply, "unverified")
            res = {"trace_id": tid, "reply": reply}
        else:
            user_msgs = [m.content for m in req.messages if m.role == "user"]
            prompt = user_msgs[-1] if user_msgs else ""
            res = rt.chat(prompt, hybrid=True) if backend == "gguf" else rt.chat(prompt, allow_shell=req.allow_shell)
        return {
            "id": f"chatcmpl-{res['trace_id']}",
            "object": "chat.completion",
            "model": args.alias or args.model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": res["reply"]},
                "finish_reason": "stop",
            }],
            "hermes_moe": {
                "backend": backend,
                "trace_id": res["trace_id"],
            },
        }

    @app.post("/v1/learn/correct")
    def correct(req: CorrectReq):
        if backend in ("gguf", "external"):
            return {"lesson_ids": rt.record_correction(req.prompt, req.wrong_reply, req.correction)}
        return rt.record_correction(req.prompt, req.wrong_reply, req.correction, run_fast_patch=req.fast_patch)

    @app.post("/v1/learn/recompile")
    def recompile():
        out = rt.recompile()
        if backend == "gguf" and out.accepted:
            rt.start_server(use_adapter=True)
        return {"accepted": out.accepted, "reason": out.reason}

    @app.get("/v1/learn/status")
    def status():
        return {
            "backend": backend,
            "model": args.model,
            "stats": rt.store.stats(),
            "latest_snapshot": rt.store.latest_snapshot(),
        }

    try:
        uvicorn.run(app, host=args.host, port=args.port)
    finally:
        rt.close()


def _cmd_recompile(args: argparse.Namespace) -> None:
    backend, rt = _open_runtime(args)
    try:
        if backend == "gguf":
            rt.start_server(use_adapter=False)
        out = rt.recompile()
        print(json.dumps({
            "backend": backend,
            "accepted": out.accepted,
            "reason": out.reason,
        }, indent=2))
    finally:
        rt.close()


def _cmd_status(args: argparse.Namespace) -> None:
    cfg = _make_config(args)
    store = LearningStore(cfg.db_path)
    meta_path = cfg.active_adapter_dir / "adapter_meta.json"
    adapter_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
    try:
        print(json.dumps({
            "backend": detect_backend(args.model),
            "model": args.model,
            "adapter_meta": adapter_meta,
            "stats": store.stats(),
            "latest_snapshot": store.latest_snapshot(),
            "lessons": [
                {"id": l.id, "kind": l.kind, "source": l.source_outcome, "prompt": l.prompt[:80]}
                for l in store.list_lessons(active_only=True)
            ],
        }, indent=2))
    finally:
        store.close()


def main() -> None:
    parser = argparse.ArgumentParser(prog="hermes-moe")
    parser.add_argument("--model", default="allenai/OLMoE-1B-7B-0125-Instruct", help="HF MoE ID, .gguf path, or upstream model name")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--engine", choices=("auto", "ik", "llama-cpp", "strata"), default="auto")
    parser.add_argument("--ctx", type=int, default=32768)
    parser.add_argument("--upstream", default=None, help="Any OpenAI-compatible engine base URL (vLLM, Ollama, llama.cpp, LM Studio, etc.)")
    parser.add_argument("--api-key", default=None, help="Optional API key for --upstream")
    parser.add_argument("--gguf", default=None, help="Optional GGUF path for Ruskin adapter compile when using --upstream")
    parser.add_argument("--stop-cmd", default=None, help="Optional shell command to pause upstream engine before recompile")
    parser.add_argument("--start-cmd", default=None, help="Optional shell command to restart upstream engine after recompile")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_chat = sub.add_parser("chat")
    p_chat.add_argument("--shell", action="store_true")
    p_chat.set_defaults(func=_cmd_chat)

    p_serve = sub.add_parser("serve")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8095)
    p_serve.add_argument("--backend-port", type=int, default=8097)
    p_serve.add_argument("--alias", default=None)
    p_serve.set_defaults(func=_cmd_serve)

    p_rec = sub.add_parser("recompile")
    p_rec.set_defaults(func=_cmd_recompile)

    p_stat = sub.add_parser("status")
    p_stat.set_defaults(func=_cmd_status)

    args = parser.parse_args()
    args.func(args)
