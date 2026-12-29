from dataclasses import dataclass, field
from pathlib import Path


DEFAULT_GENERAL_PROMPTS: tuple[str, ...] = (
    "Explain how TCP handshakes work in three sentences.",
    "Write a Python function that checks if a string is a palindrome.",
    "What is the difference between a process and a thread?",
    "Summarize why hash tables have O(1) average lookup time.",
    "Convert 42 decimal to binary and hexadecimal.",
    "Explain what a database index does and its write tradeoff.",
)

DEFAULT_REPLAY_PROMPTS: tuple[str, ...] = (
    "Explain the difference between stack and heap memory allocation.",
    "What does DNS do when a browser opens a URL?",
    "Describe how binary search finds an element in a sorted array.",
    "Why do operating systems use virtual memory and paging?",
)


@dataclass
class Config:
    model_id: str = "allenai/OLMoE-1B-7B-0125-Instruct"
    data_dir: Path = field(default_factory=lambda: Path("data"))
    load_in_4bit: bool = True
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    pinpoint_top_k_experts: int = 16
    pinpoint_general_penalty: float = 0.7
    fast_patch_layers: int = 4
    fast_patch_steps: int = 6
    fast_patch_lr: float = 2e-4
    idle_steps: int = 30
    idle_lr: float = 1.5e-4
    orpo_beta: float = 0.1
    paraphrase_variants: int = 3
    repeat_win_threshold: int = 3
    max_seq_len: int = 768
    max_new_tokens: int = 384
    max_snapshots: int = 5
    max_general_nll_increase: float = 0.15
    max_old_nll_increase: float = 0.10
    min_new_improvement: float = 0.02
    min_router_overlap: float = 0.85
    general_prompts: tuple[str, ...] = DEFAULT_GENERAL_PROMPTS
    replay_prompts: tuple[str, ...] = DEFAULT_REPLAY_PROMPTS

    @property
    def db_path(self) -> Path:
        return self.data_dir / "state.db"

    @property
    def adapters_dir(self) -> Path:
        return self.data_dir / "adapters"

    @property
    def active_adapter_dir(self) -> Path:
        return self.adapters_dir / "active"
