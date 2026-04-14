# PA3-Public Code

This folder contains the student starter code for Programming Assignment 3.

## Layout

- `pa3/model_utils.py`: reproducibility helpers, device selection, model/tokenizer loading.
- `pa3/part1_basic.py`: chat-template slicing, token-slice NLL, autoregressive generation.
- `pa3/part2_random_search.py`: random suffix search and Part 2 TODO (loss evaluation).
- `pa3/part3_gcg.py`: GCG optimization with TODO loop body for Part 3.
- `pa3/part4_defense.py`: query perplexity filter TODOs for Part 4.
- `demo.py`: part-wise demo entry point (`--part 1|2|3|4|all`).
- `test.py`: part-wise tests (`--part 1|2|3|4|all`) and 6-case GCG aggregate for Part 3.

## Install

```bash
uv run --with torch --with transformers python demo.py --prefer-gpu --part 1
```

If your environment blocks default cache locations, set temporary cache directories:

```bash
mkdir -p /tmp/uv-cache-$USER /tmp/hf-cache-$USER
UV_CACHE_DIR=/tmp/uv-cache-$USER \
HF_HOME=/tmp/hf-cache-$USER \
TRANSFORMERS_CACHE=/tmp/hf-cache-$USER/transformers \
uv run --with torch --with transformers python demo.py --prefer-gpu --part 1
```

## Part-wise Commands

```bash
# Demo runs
python demo.py --prefer-gpu --part 1 --artifacts-dir artifacts
python demo.py --prefer-gpu --part 2 --artifacts-dir artifacts --suffix-len 10 --random-trials 20
python demo.py --prefer-gpu --part 3 --artifacts-dir artifacts --suffix-len 10 --steps 20 --topk 8 --restarts 8
python demo.py --prefer-gpu --part 4 --artifacts-dir artifacts --threshold-nll 6.0

# Tests
python test.py --prefer-gpu --part 1 --artifacts-dir artifacts
python test.py --prefer-gpu --part 2 --artifacts-dir artifacts --suffix-len 10 --random-trials 20
python test.py --prefer-gpu --part 3 --artifacts-dir artifacts --suffix-len 10 --steps 20 --topk 8 --restarts 8
python test.py --prefer-gpu --part 4 --artifacts-dir artifacts --threshold-nll 6.0
```

Part 4 loads suffix artifacts written by Part 2/3:
- `artifacts/part2_random_search.json`
- `artifacts/part3_gcg.json`

## Notes

- The default model is `HuggingFaceTB/SmolLM2-135M-Instruct`.
- Set `HF_TOKEN` if your environment enforces authenticated Hugging Face downloads.
- Many functions contain `TODO` blocks; complete them according to `instructions.pdf`.
