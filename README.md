# hermes-moe

Self-learning local MoE loop (inspired by hermes) that bakes procedural skills, tool-use fixes, and user corrections directly into a single small adapter alongside an FTS5 fact/lesson ledger.

## How it works

1. **Capture & Promotion Gate** (`store.py`, `distill.py`): Logs sessions and shell tool runs to SQLite, scrubs secrets before write, and only promotes traces backed by verifiable signals (`tool_pass`, `user_correction`, or `3+` repeated wins).
2. **Distillation**: Extracts contrastive `(chosen, rejected)` pairs from corrections and dead-end tool runs, rewrites clean trajectories, and expands prompt paraphrases before consolidation.
3. **Two Backends**:
   - **PyTorch (`OLMoE-1B-7B-0125-Instruct`)**: Group-128 INT4 3D expert quantization (`quant.py`, ~4.1 GB VRAM), router-hooked per-lesson balanced expert pinpointing (`experts.py`), single `SparseExpertAdapter` (`adapter.py`, ~3 MB), fast session-end ORPO patch + clean idle recompile with 3-way eval gate (`trainer.py`, `eval_gate.py`).
   - **GGUF (`Qwen4-35B-A3B`)**: Wires the same store/distiller to [Ruskin](https://github.com/williamkgmartin/ruskin) (idle GGUF QLoRA compile on 8 GB VRAM) and [RustingStrata](https://github.com/RustingStudio/RustingStrata) (`--lora adapter.gguf` serving).

## Benchmark (RTX 5060 8 GB, 10 stacked lessons)

| Model | Base (exact / unseen paraphrase) | Weights only | Full hybrid (+FTS5) | Single adapter |
|---|---|---|---|---|
| `OLMoE-1B-7B-0125-Instruct` | 0/10 / 0/10 | 10/10 / 8/10 | **10/10 / 10/10** | 3.00 MiB |
| `Qwen4-35B-A3B` (`UD-IQ4_XS`) | 3/10 / 3/10 | 10/10 / 7/10 | **10/10 / 10/10** | 35.16 MiB |

## Quickstart

Pass **any MoE** to `--model` (a Hugging Face PyTorch MoE ID or a `.gguf` file path); `hermes-moe` auto-detects the backend, fingerprints the model, and keeps your `state.db` lessons portable across model swaps.

```bash
uv sync
uv run pytest

# PyTorch MoE (OLMoE, Mixtral, Qwen-MoE, Phi-MoE — fused 3D or ModuleList experts)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run hermes-moe --model allenai/OLMoE-1B-7B-0125-Instruct chat --shell

# Any GGUF MoE (auto-uses ik_llama.cpp, llama.cpp, or RustingStrata + Ruskin compile)
uv run hermes-moe --model /path/to/any-moe.gguf --engine auto chat
uv run hermes-moe --model /path/to/any-moe.gguf serve --port 8095 --alias my-moe

# Any already-running OpenAI-compatible engine (vLLM, Ollama, llama.cpp, LM Studio, SGLang, etc.)
uv run hermes-moe --upstream http://127.0.0.1:8080/v1 --model my-model serve --port 8095
# With optional GGUF weight compile + engine reload hooks:
uv run hermes-moe --upstream http://127.0.0.1:8090/v1 --model my-model \
  --gguf /path/to/model.gguf \
  --stop-cmd "systemctl --user stop my-llm" \
  --start-cmd "systemctl --user start my-llm" \
  serve --port 8095

# Swap models anytime and recompile a fresh adapter from the same state.db
uv run hermes-moe --model /path/to/new-moe.gguf recompile
```
