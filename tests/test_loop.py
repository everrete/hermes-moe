from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import OlmoeConfig, OlmoeForCausalLM

from hermes_moe.adapter import SparseExpertAdapter
from hermes_moe.config import Config
from hermes_moe.detect import detect_backend, fingerprint_gguf, fingerprint_hf_model
from hermes_moe.distill import promote_trace
from hermes_moe.eval_gate import eval_lessons
from hermes_moe.experts import collect_expert_frequencies, pinpoint_experts, router_overlap, router_signature
from hermes_moe.store import LearningStore, scrub_secrets
from hermes_moe.trainer import fast_patch, idle_recompile


class TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    chat_template = None

    def __call__(self, text: str, return_tensors=None, truncation=True, max_length=128, add_special_tokens=True):
        ids = [((ord(c) % 120) + 2) for c in text[:max_length]]
        if not ids:
            ids = [2]
        if return_tensors == "pt":
            t = torch.tensor([ids], dtype=torch.long)
            return BatchEnc({"input_ids": t, "attention_mask": torch.ones_like(t)})
        return BatchEnc({"input_ids": ids, "attention_mask": [1] * len(ids)})


class BatchEnc(dict):
    def __getattr__(self, name):
        return self[name]

    def to(self, device):
        return BatchEnc({k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in self.items()})


@pytest.fixture
def tiny_moe():
    torch.manual_seed(42)
    cfg = OlmoeConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=8,
        num_experts_per_tok=2,
        eos_token_id=1,
        pad_token_id=0,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = OlmoeForCausalLM(cfg).to(device)
    model.eval()
    return model, TinyTokenizer()


def test_secret_scrubbing_and_facts(tmp_path: Path):
    text, hit = scrub_secrets("use token sk-1234567890abcdefghijklmno here")
    assert hit is True
    assert "sk-12345" not in text

    store = LearningStore(tmp_path / "state.db")
    assert store.upsert_fact("api_key", "sk-1234567890abcdefghijklmno") is False
    assert store.upsert_fact("input_tool", "use ydotool on wayland") is True
    hits = store.search_facts("wayland ydotool")
    assert len(hits) == 1
    assert hits[0]["key"] == "input_tool"

    lid = store.add_lesson("orpo", "user_correction", "type on wayland", "use ydotool", "use wtype")
    assert len(store.search_lessons("wayland keyboard typing")) == 1
    store.deactivate_lesson(lid)
    assert store.search_lessons("wayland keyboard typing") == []
    store.close()


def test_promotion_gate_and_distillation(tmp_path: Path):
    cfg = Config(data_dir=tmp_path, repeat_win_threshold=3)
    store = LearningStore(cfg.db_path)

    # Unverified trace blocked
    t1 = store.add_trace("s1", "hello world", [], "hi", outcome="unverified")
    assert promote_trace(store, t1, cfg) == []

    # Repeat win needs 3
    for i in range(2):
        tid = store.add_trace("s1", "format nixos flake", [], "use alejandra", outcome="success")
        assert promote_trace(store, tid, cfg) == []
    tid3 = store.add_trace("s1", "format nixos flake", [], "use alejandra", outcome="success")
    promoted = promote_trace(store, tid3, cfg)
    assert len(promoted) == 1 and promoted[0].kind == "sft"

    # Tool pass with dead end creates ORPO + SFT
    tid_tool = store.add_trace(
        "s1",
        "type text on wayland",
        steps=[
            {"command": "wtype hi", "exit_code": 1},
            {"command": "ydotool type hi", "exit_code": 0},
        ],
        final_response="Use ydotool type hi",
        outcome="tool_pass",
    )
    tool_lessons = promote_trace(store, tid_tool, cfg)
    kinds = {l.kind for l in tool_lessons}
    assert kinds == {"orpo", "sft"}
    store.close()


def test_expert_pinpointing_and_adapter_isolation(tiny_moe, tmp_path: Path):
    model, tok = tiny_moe
    gen_freqs = collect_expert_frequencies(model, tok, ["general prompt one", "general prompt two"])
    les_freqs = collect_expert_frequencies(model, tok, ["wayland ydotool command", "ydotool key send"])
    assert len(les_freqs) > 0

    specs = pinpoint_experts(les_freqs, gen_freqs, top_k=4)
    assert len(specs) == 4

    # Zero init = exact identity with base
    enc = tok("wayland ydotool", return_tensors="pt").to(next(model.parameters()).device)
    with torch.no_grad():
        base_logits = model(**enc).logits.clone()

    adapter = SparseExpertAdapter(
        hidden_dim=model.config.hidden_size,
        specs=[(s.layer, s.expert) for s in specs],
        rank=4,
        alpha=8.0,
    )
    adapter.attach(model)
    with torch.no_grad():
        adapted_logits = model(**enc).logits.clone()
    assert torch.allclose(base_logits, adapted_logits, atol=1e-5)

    # Save / reload roundtrip
    save_dir = tmp_path / "adapter"
    adapter.save(save_dir)
    adapter.detach()
    reloaded = SparseExpertAdapter.load(save_dir)
    assert reloaded.expert_keys == adapter.expert_keys


def test_fast_patch_and_idle_recompile(tiny_moe, tmp_path: Path):
    model, tok = tiny_moe
    cfg = Config(
        data_dir=tmp_path,
        lora_r=4,
        lora_alpha=8,
        pinpoint_top_k_experts=6,
        fast_patch_layers=2,
        fast_patch_steps=10,
        fast_patch_lr=2e-3,
        idle_steps=16,
        idle_lr=2e-3,
        max_general_nll_increase=2.0,
        max_old_nll_increase=2.0,
        min_new_improvement=0.01,
        min_router_overlap=0.75,
    )
    store = LearningStore(cfg.db_path)

    # User correction triggers fast_patch
    tid = store.add_trace(
        "s1",
        "How do I type text on wayland?",
        steps=[],
        final_response="Use wtype to type text.",
        outcome="user_correction",
        user_correction="Use ydotool type instead of wtype.",
    )
    lessons = promote_trace(store, tid, cfg)
    assert len(lessons) == 1

    base_sig = router_signature(model, tok, cfg.general_prompts[:2])
    base_gate_w = model.model.layers[2].mlp.gate.weight.detach().clone()
    adapter, fp_out = fast_patch(model, tok, store, lessons[0], cfg)
    assert fp_out.accepted is True
    assert adapter is not None
    assert fp_out.metrics["after_nll"] < fp_out.metrics["before_nll"]

    # Router weights frozen, minimal downstream shift
    assert torch.equal(base_gate_w, model.model.layers[2].mlp.gate.weight.detach())
    after_sig = router_signature(model, tok, cfg.general_prompts[:2])
    assert router_overlap(base_sig, after_sig) >= 0.90

    # Add second lesson and run clean idle recompile
    tid2 = store.add_trace(
        "s1",
        "How do I rebuild NixOS?",
        steps=[{"command": "nixos-rebuild switch --flake /etc/nixos#desktop", "exit_code": 0}],
        final_response="Run nixos-rebuild switch --flake /etc/nixos#desktop",
        outcome="tool_pass",
    )
    promote_trace(store, tid2, cfg)

    adapter2, idle_out = idle_recompile(model, tok, store, cfg, current_adapter=adapter)
    assert idle_out.accepted is True
    assert adapter2 is not None
    assert cfg.active_adapter_dir.exists()
    assert idle_out.metrics["router_overlap"] >= 0.75

    # Verify rollback on impossible threshold
    strict_cfg = Config(
        data_dir=tmp_path,
        lora_r=4,
        lora_alpha=8,
        pinpoint_top_k_experts=6,
        idle_steps=2,
        min_new_improvement=99.0,
    )
    adapter3, rejected = idle_recompile(model, tok, store, strict_cfg, current_adapter=adapter2)
    assert rejected.accepted is False
    assert adapter3 is adapter2
    adapter2.detach()
    store.close()


def test_plug_and_play_detect_modulelist_and_model_swap(tmp_path: Path):
    import torch.nn as nn

    # Backend auto-detection
    assert detect_backend("allenai/OLMoE-1B-7B-0125-Instruct") == "pytorch"
    assert detect_backend("unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS") == "gguf"
    assert detect_backend("/tmp/model.gguf") == "gguf"

    # ModuleList-style MoE (Mixtral / Qwen / Phi-MoE style)
    class ExpertMLP(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.fc = nn.Linear(d, d)

        def forward(self, x):
            return self.fc(x)

    class SparseBlock(nn.Module):
        def __init__(self, d: int, n_exp: int):
            super().__init__()
            self.gate = nn.Linear(d, n_exp, bias=False)
            self.experts = nn.ModuleList([ExpertMLP(d) for _ in range(n_exp)])

        def forward(self, x):
            logits = self.gate(x)
            idx = logits.argmax(dim=-1)
            out = torch.zeros_like(x)
            for e, exp in enumerate(self.experts):
                mask = idx == e
                if mask.any():
                    out[mask] = exp(x[mask])
            return out

    class TinyModuleListMoE(nn.Module):
        def __init__(self, d: int = 32, n_layers: int = 2, n_exp: int = 4):
            super().__init__()
            self.config = type("Cfg", (), {"hidden_size": d, "num_hidden_layers": n_layers, "num_experts": n_exp})()
            self.layers = nn.ModuleList([nn.ModuleDict({"mlp": SparseBlock(d, n_exp)}) for _ in range(n_layers)])

        def forward(self, x):
            for l in self.layers:
                x = x + l["mlp"](x)
            return x

    torch.manual_seed(0)
    m = TinyModuleListMoE()
    x = torch.randn(4, 32)
    with torch.no_grad():
        base_out = m(x).clone()

    fp_a = fingerprint_hf_model(m, "model-a")
    fp_b = fingerprint_hf_model(m, "model-b")
    assert fp_a != fp_b

    adapter = SparseExpertAdapter(hidden_dim=32, specs=[(0, 0), (0, 1), (1, 2), (1, 3)], rank=4, model_fingerprint=fp_a)
    adapter.attach(m)
    with torch.no_grad():
        zero_out = m(x).clone()
    assert torch.allclose(base_out, zero_out, atol=1e-5)

    # Gradients flow into ModuleList expert adapter
    loss = m(x).pow(2).mean()
    loss.backward()
    assert any(p.grad is not None for p in adapter.parameters())

    save_dir = tmp_path / "modlist_adapter"
    adapter.save(save_dir)
    adapter.detach()
    reloaded = SparseExpertAdapter.load(save_dir)
    assert reloaded.model_fingerprint == fp_a

    # GGUF fingerprint changes when file changes
    g1 = tmp_path / "a.gguf"
    g2 = tmp_path / "b.gguf"
    g1.write_bytes(b"GGUF_HEADER_A" * 100)
    g2.write_bytes(b"GGUF_HEADER_B" * 100)
    assert fingerprint_gguf(g1) != fingerprint_gguf(g2)


def test_external_any_engine_proxy(tmp_path: Path):
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from hermes_moe.external_backend import ExternalEngineRuntime

    seen_payloads: list[dict] = []

    class MockOpenAI(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_payloads.append(body)
            resp = {
                "choices": [{"message": {"role": "assistant", "content": "ok-from-upstream"}}]
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *_args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), MockOpenAI)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        cfg = Config(data_dir=tmp_path)
        rt = ExternalEngineRuntime(upstream_url=f"http://127.0.0.1:{port}", model_name="any-model", cfg=cfg)
        ids = rt.record_correction("type on wayland", "use wtype", "use ydotool type")
        assert len(ids) == 1

        res = rt.chat("how to type on wayland?", hybrid=True)
        assert res["reply"] == "ok-from-upstream"
        assert "ydotool" in seen_payloads[-1]["messages"][0]["content"]

        out = rt.recompile()
        assert out.accepted is True and out.reason == "fts5_only_no_gguf"
        rt.close()
    finally:
        srv.shutdown()
