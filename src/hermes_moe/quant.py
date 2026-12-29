from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _quantize_int4_group(weight: torch.Tensor, group_size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    orig_shape = weight.shape
    in_dim = orig_shape[-1]
    assert in_dim % group_size == 0 and in_dim % 2 == 0
    w = weight.detach().float().reshape(*orig_shape[:-1], in_dim // group_size, group_size)
    max_abs = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scale = (max_abs / 7.0).to(torch.bfloat16)
    q = torch.round(w / scale.float()).clamp(-7, 7).to(torch.int8) + 8
    q = q.reshape(*orig_shape[:-1], in_dim).to(torch.uint8)
    packed = (q[..., 0::2] << 4) | q[..., 1::2]
    return packed.contiguous(), scale.squeeze(-1).contiguous()


def _dequantize_int4_expert(packed: torch.Tensor, scale: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    out_dim, half_in = packed.shape
    hi = ((packed >> 4) & 0x0F).to(torch.int8) - 8
    lo = (packed & 0x0F).to(torch.int8) - 8
    q = torch.stack((hi, lo), dim=-1).reshape(out_dim, half_in * 2)
    w = q.reshape(out_dim, -1, group_size).to(torch.bfloat16) * scale.unsqueeze(-1)
    return w.reshape(out_dim, half_in * 2)


class Int4OlmoeExperts(nn.Module):
    def __init__(self, orig_experts: nn.Module, group_size: int = 128) -> None:
        super().__init__()
        self.num_experts = orig_experts.num_experts
        self.hidden_dim = orig_experts.hidden_dim
        self.intermediate_dim = orig_experts.intermediate_dim
        self.group_size = group_size
        self.act_fn = orig_experts.act_fn

        gu_q, gu_s = _quantize_int4_group(orig_experts.gate_up_proj, group_size)
        dn_q, dn_s = _quantize_int4_group(orig_experts.down_proj, group_size)
        self.register_buffer("gate_up_q", gu_q)
        self.register_buffer("gate_up_s", gu_s)
        self.register_buffer("down_q", dn_q)
        self.register_buffer("down_s", dn_s)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            e = int(expert_idx[0].item())
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            current_state = hidden_states[token_idx]
            gu_w = _dequantize_int4_expert(self.gate_up_q[e], self.gate_up_s[e], self.group_size)
            gate, up = F.linear(current_state, gu_w).chunk(2, dim=-1)
            current_hidden = self.act_fn(gate) * up
            dn_w = _dequantize_int4_expert(self.down_q[e], self.down_s[e], self.group_size)
            current_hidden = F.linear(current_hidden, dn_w)
            current_hidden = current_hidden * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden.to(final_hidden_states.dtype))

        return final_hidden_states


def quantize_olmoe_experts_int4(model: nn.Module, group_size: int = 128) -> int:
    count = 0
    for mod in model.modules():
        if hasattr(mod, "experts") and hasattr(mod.experts, "gate_up_proj") and hasattr(mod.experts, "down_proj"):
            mod.experts = Int4OlmoeExperts(mod.experts, group_size=group_size)
            count += 1
    return count
