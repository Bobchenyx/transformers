# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository Overview

This is a fork of the HuggingFace `transformers` library, currently on branch `mobe-cmp-v4.51`. It is a large Python library supporting 500+ pretrained model architectures for text, vision, audio, and multimodal tasks across PyTorch, TensorFlow, and Flax backends.

## Development Setup

Install in editable mode with dev dependencies:
```bash
pip install -e ".[dev]"
# or minimal quality tools only:
pip install -e ".[quality]"
```

The `PYTHONPATH` should be set to `src/` when running scripts directly (the Makefile does this automatically).

## Common Commands

```bash
# Run a single test file
pytest tests/models/mixtral/test_modeling_mixtral.py

# Run all tests
make test

# Format and fix style (only modified files since branch)
make fixup

# Format all files
make style

# Run linting checks
make quality

# Check repo consistency (init files, auto-mappings, copies, etc.)
make repo-consistency

# Fix generated files from modular sources
make fix-copies
```

## Code Architecture

### Source layout

```
src/transformers/
├── models/<model_name>/          # One directory per model family
│   ├── configuration_<name>.py   # Config class (PretrainedConfig subclass)
│   ├── modeling_<name>.py        # PyTorch model (auto-generated if modular exists)
│   ├── modular_<name>.py         # Modular source — edit THIS, not modeling_*.py
│   ├── tokenization_<name>.py    # Tokenizer
│   └── processing_<name>.py      # Processor (multimodal)
├── models/auto/
│   ├── configuration_auto.py     # CONFIG_MAPPING_NAMES — register new models here
│   ├── modeling_auto.py          # MODEL_FOR_* mappings
│   └── ...
├── integrations/                 # Third-party integrations (quantization, attention backends, etc.)
├── modeling_utils.py             # PreTrainedModel base class, ALL_ATTENTION_FUNCTIONS
├── cache_utils.py                # KV cache implementations (DynamicCache, HybridChunkedCache, etc.)
├── modeling_flash_attention_utils.py
└── generation/                   # Generation logic (GenerationMixin)
```

### Modular model system

Many recent models use a **modular** system: edit `modular_<name>.py`, which is a diff-like file that imports from a parent model and overrides specific classes. The `modeling_<name>.py` is **auto-generated** from the modular file and must not be edited directly. The CI enforces this.

To regenerate a modeling file from its modular source:
```bash
python utils/modular_model_converter.py --files src/transformers/models/<name>/modular_<name>.py
```

Files that are auto-generated have a prominent warning comment at the top.

### Registering a new model

When adding a new model, several files must be updated consistently:
1. `src/transformers/models/auto/configuration_auto.py` — add to `CONFIG_MAPPING_NAMES`
2. `src/transformers/models/auto/modeling_auto.py` — add to relevant `MODEL_FOR_*` mappings
3. `src/transformers/models/<name>/__init__.py` — export public symbols
4. `src/transformers/__init__.py` — top-level exports with lazy loading
5. `utils/` consistency scripts will flag missing entries — run `make repo-consistency`

### Attention backends

Models support multiple attention implementations via `ALL_ATTENTION_FUNCTIONS` in `modeling_utils.py`. The active backend is selected at runtime (eager, flash_attention_2, sdpa, flex_attention). The `FlashAttentionKwargs` type and `Unpack` from `processing_utils` are used to pass backend-specific kwargs through forward signatures.

### MoE models

MoE (Mixture of Experts) models (Mixtral, DeepSeekV3, DBRX, Llama4, Qwen3-MoE, etc.) follow a pattern where each `DecoderLayer` has a sparse MLP router and per-expert FFN layers. They typically output `MoeCausalLMOutputWithPast` / `MoeModelOutputWithPast` which include `router_logits` for load-balancing loss.

## Code Style

- Formatter: `ruff format` (Black-compatible, double quotes, 119 char line length)
- Linter: `ruff check`
- Target: Python 3.9+
- `__init__.py` files use lazy loading via `_LazyModule` — imports are guarded by optional dependency checks

## Testing

Tests live in `tests/models/<model_name>/test_modeling_<name>.py`. Most model tests inherit from `ModelTesterMixin` and `GenerationTesterMixin` which provide large suites of common checks.

Run a subset of tests for a model:
```bash
pytest tests/models/llama/ -k "test_model"
# Or with parallelism:
pytest -n auto tests/models/llama/
```
