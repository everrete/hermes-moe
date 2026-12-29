from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file


EXPERTS_MOD_RE = re.compile(r"layers\.(\d+)\.(?:mlp|block_sparse_moe)\.experts$")
EXPERT_ITEM_RE = re.compile(r"layers\.(\d+)\.(?:mlp|block_sparse_moe)\.experts\.(\d+)$")
ATTN_PROJ_RE = re.compile(r"layers\.(\d+)\.self_attn\.(v_proj|o_proj)$")


def find_expert_modules(model: nn.Module) -> dict[int, nn.Module]:
    found: dict[int, nn.Module] = {}
    for name, mod in model.named_modules():
        m = EXPERTS_MOD_RE.search(name)
        if m:
            found[int(m.group(1))] = mod
    return dict(sorted(found.items()))


def find_expert_item_modules(model: nn.Module) -> dict[tuple[int, int], nn.Module]:
    found: dict[tuple[int, int], nn.Module] = {}
    for name, mod in model.named_modules():
        m = EXPERT_ITEM_RE.search(name)
        if m:
            found[(int(m.group(1)), int(m.group(2)))] = mod
    return dict(sorted(found.items()))


def find_attn_proj_modules(model: nn.Module) -> dict[tuple[int, str], nn.Module]:
    found: dict[tuple[int, str], nn.Module] = {}
    for name, mod in model.named_modules():
        m = ATTN_PROJ_RE.search(name)
        if m:
            found[(int(m.group(1)), m.group(2))] = mod
    return dict(sorted(found.items()))


class SparseExpertAdapter(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        specs: Iterable[tuple[int, int]],
        rank: int = 8,
        alpha: float = 16.0,
        attn_layers: Iterable[int] = (),
        attn_rank: int = 4,
        model_fingerprint: str = "",
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / max(rank, 1)
        self.attn_rank = attn_rank
        self.attn_scale = (2.0 * attn_rank) / max(attn_rank, 1)
        self.attn_layers = sorted(set(int(l) for l in attn_layers))
        self.model_fingerprint = model_fingerprint

        self.by_layer: dict[int, list[int]] = {}
        self.lora_a = nn.ParameterDict()
        self.lora_b = nn.ParameterDict()
        self.attn_a = nn.ParameterDict()
        self.attn_b = nn.ParameterDict()
        self._hooks: list[torch.utils.hooks.RemovableHandle] = []

        for layer, exp in sorted(set(specs)):
            self.add_expert(layer, exp)
        for layer in self.attn_layers:
            for proj in ("v_proj", "o_proj"):
                key = f"L{layer}_{proj}"
                a = nn.Parameter(torch.empty(self.attn_rank, self.hidden_dim, dtype=torch.float32))
                b = nn.Parameter(torch.zeros(self.hidden_dim, self.attn_rank, dtype=torch.float32))
                nn.init.kaiming_uniform_(a, a=math.sqrt(5))
                self.attn_a[key] = a
                self.attn_b[key] = b

    @property
    def expert_keys(self) -> list[str]:
        out: list[str] = []
        for layer, exps in sorted(self.by_layer.items()):
            for e in exps:
                out.append(f"L{layer}:E{e}")
        return out

    def add_expert(self, layer: int, expert: int, device: torch.device | None = None) -> None:
        key = f"L{layer}_E{expert}"
        if key in self.lora_a:
            return
        self.by_layer.setdefault(layer, []).append(expert)
        self.by_layer[layer].sort()

        a = nn.Parameter(torch.empty(self.rank, self.hidden_dim, dtype=torch.float32, device=device))
        b = nn.Parameter(torch.zeros(self.hidden_dim, self.rank, dtype=torch.float32, device=device))
        nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        self.lora_a[key] = a
        self.lora_b[key] = b

    def attach(self, model: nn.Module) -> None:
        self.detach()
        item_mods = find_expert_item_modules(model)
        expert_mods = find_expert_modules(model)
        if not item_mods and not expert_mods:
            raise RuntimeError("No MoE expert modules found on model")

        target_device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        self.to(target_device)

        if item_mods:
            # ModuleList-style MoE (Mixtral, Qwen2/3, Phi-MoE, DeepSeek)
            for layer_idx, exps in self.by_layer.items():
                for exp in exps:
                    mod = item_mods.get((layer_idx, exp))
                    if mod is not None:
                        self._hooks.append(mod.register_forward_hook(self._make_item_hook(f"L{layer_idx}_E{exp}")))
        else:
            # Fused 3D-tensor MoE (OLMoE, transformers 5.x)
            for layer_idx, mod in expert_mods.items():
                if layer_idx not in self.by_layer:
                    continue
                self._hooks.append(mod.register_forward_hook(self._make_hook(layer_idx), with_kwargs=True))

        if self.attn_layers:
            attn_mods = find_attn_proj_modules(model)
            for (layer_idx, proj), mod in attn_mods.items():
                if layer_idx not in self.attn_layers:
                    continue
                key = f"L{layer_idx}_{proj}"
                if key in self.attn_a:
                    self._hooks.append(mod.register_forward_hook(self._make_attn_hook(key)))

    def _make_item_hook(self, key: str):
        def hook(_mod, args, output):
            x = args[0]
            a = self.lora_a[key].to(x.device)
            b = self.lora_b[key].to(x.device)
            delta = ((x.to(a.dtype) @ a.t()) @ b.t()) * self.scale
            return output + delta.to(output.dtype)
        return hook

    def _make_attn_hook(self, key: str):
        def hook(_mod, args, output):
            x = args[0]
            a = self.attn_a[key].to(x.device)
            b = self.attn_b[key].to(x.device)
            delta = ((x.to(a.dtype) @ a.t()) @ b.t()) * self.attn_scale
            return output + delta.to(output.dtype)
        return hook

    def detach(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def _make_hook(self, layer_idx: int):
        def hook(_mod, args, kwargs, output):
            if not self.by_layer.get(layer_idx):
                return output
            hidden_states = args[0] if len(args) > 0 else kwargs.get("hidden_states")
            top_k_index = args[1] if len(args) > 1 else kwargs.get("top_k_index")
            top_k_weights = args[2] if len(args) > 2 else kwargs.get("top_k_weights")
            if hidden_states is None or top_k_index is None or top_k_weights is None:
                return output

            out = output
            for exp in self.by_layer[layer_idx]:
                mask = top_k_index == exp
                if not bool(mask.any()):
                    continue
                token_idx, top_k_pos = torch.where(mask)
                key = f"L{layer_idx}_E{exp}"
                a = self.lora_a[key].to(hidden_states.device)
                b = self.lora_b[key].to(hidden_states.device)
                x = hidden_states[token_idx].to(a.dtype)
                w = top_k_weights[token_idx, top_k_pos].unsqueeze(-1).to(a.dtype)
                delta = ((x @ a.t()) @ b.t()) * (self.scale * w)
                out = out.index_add(0, token_idx, delta.to(out.dtype))
            return out
        return hook

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        meta = {
            "hidden_dim": self.hidden_dim,
            "rank": self.rank,
            "alpha": self.alpha,
            "attn_layers": self.attn_layers,
            "attn_rank": self.attn_rank,
            "model_fingerprint": self.model_fingerprint,
            "experts": [[l, e] for l, exps in sorted(self.by_layer.items()) for e in exps],
        }
        (directory / "adapter_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        tensors = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(tensors, str(directory / "adapter.safetensors"))

    @classmethod
    def load(cls, directory: Path) -> SparseExpertAdapter:
        directory = Path(directory)
        meta = json.loads((directory / "adapter_meta.json").read_text(encoding="utf-8"))
        adapter = cls(
            hidden_dim=int(meta["hidden_dim"]),
            specs=[(int(l), int(e)) for l, e in meta["experts"]],
            rank=int(meta["rank"]),
            alpha=float(meta["alpha"]),
            attn_layers=meta.get("attn_layers", []),
            attn_rank=int(meta.get("attn_rank", 4)),
            model_fingerprint=str(meta.get("model_fingerprint", "")),
        )
        tensors = load_file(str(directory / "adapter.safetensors"))
        adapter.load_state_dict(tensors, strict=True)
        return adapter
