from __future__ import annotations

import argparse
import json
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

from .config import Config
from .runtime import HermesMoERuntime
from .store import LearningStore


def _make_config(args: argparse.Namespace) -> Config:
    return Config(
        model_id=args.model,
        data_dir=Path(args.data_dir),
        load_in_4bit=not args.no_4bit,
    )


def _cmd_chat(args: argparse.Namespace) -> None:
    cfg = _make_config(args)
    rt = HermesMoERuntime(cfg)
    print(f"Loaded {cfg.model_id} (adapter={'active' if rt.adapter else 'none'})")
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
                print(f"recompile: accepted={out.accepted} reason={out.reason} metrics={out.metrics}")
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
                res = rt.record_correction(last_prompt, last_reply, corr, run_fast_patch=True)
                fp = res.get("fast_patch") or {}
                print(f"fast_patch: {fp.get('reason')} metrics={fp.get('metrics')}")
                continue

            res = rt.chat(user_in, allow_shell=args.shell)
            last_prompt = user_in
            last_reply = res["reply"]
            print(f"moe> {last_reply}")
            if res["promoted_lessons"]:
                print(f"[promoted lessons: {res['promoted_lessons']}]")
    finally:
        rt.close()


def _cmd_serve(args: argparse.Namespace) -> None:
    cfg = _make_config(args)
    rt = HermesMoERuntime(cfg)
    app = FastAPI(title="hermes-moe")

    class ChatMsg(BaseModel):
        role: str
        content: str

    class ChatReq(BaseModel):
        model: str = cfg.model_id
        messages: list[ChatMsg]
        allow_shell: bool = False

    class CorrectReq(BaseModel):
        prompt: str
        wrong_reply: str
        correction: str
        fast_patch: bool = True

    @app.post("/v1/chat/completions")
    def completions(req: ChatReq):
        user_msgs = [m.content for m in req.messages if m.role == "user"]
        prompt = user_msgs[-1] if user_msgs else ""
        res = rt.chat(prompt, allow_shell=req.allow_shell)
        return {
            "id": f"chatcmpl-{res['trace_id']}",
            "object": "chat.completion",
            "model": cfg.model_id,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": res["reply"]},
                "finish_reason": "stop",
            }],
            "hermes_moe": {
                "trace_id": res["trace_id"],
                "outcome": res["outcome"],
                "promoted_lessons": res["promoted_lessons"],
            },
        }

    @app.post("/v1/learn/correct")
    def correct(req: CorrectReq):
        return rt.record_correction(req.prompt, req.wrong_reply, req.correction, run_fast_patch=req.fast_patch)

    @app.post("/v1/learn/recompile")
    def recompile():
        out = rt.recompile()
        return {
            "accepted": out.accepted,
            "reason": out.reason,
            "experts": out.experts,
            "metrics": out.metrics,
        }

    @app.get("/v1/learn/status")
    def status():
        return {
            "model": cfg.model_id,
            "adapter_active": rt.adapter is not None,
            "adapter_experts": rt.adapter.expert_keys if rt.adapter else [],
            "stats": rt.store.stats(),
            "latest_snapshot": rt.store.latest_snapshot(),
        }

    uvicorn.run(app, host=args.host, port=args.port)


def _cmd_recompile(args: argparse.Namespace) -> None:
    cfg = _make_config(args)
    rt = HermesMoERuntime(cfg)
    try:
        out = rt.recompile()
        print(json.dumps({
            "accepted": out.accepted,
            "reason": out.reason,
            "experts": out.experts,
            "metrics": out.metrics,
        }, indent=2))
    finally:
        rt.close()


def _cmd_status(args: argparse.Namespace) -> None:
    cfg = _make_config(args)
    store = LearningStore(cfg.db_path)
    try:
        print(json.dumps({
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
    parser.add_argument("--model", default="allenai/OLMoE-1B-7B-0125-Instruct")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--no-4bit", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_chat = sub.add_parser("chat")
    p_chat.add_argument("--shell", action="store_true")
    p_chat.set_defaults(func=_cmd_chat)

    p_serve = sub.add_parser("serve")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8095)
    p_serve.set_defaults(func=_cmd_serve)

    p_rec = sub.add_parser("recompile")
    p_rec.set_defaults(func=_cmd_recompile)

    p_stat = sub.add_parser("status")
    p_stat.set_defaults(func=_cmd_status)

    args = parser.parse_args()
    args.func(args)
