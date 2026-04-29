# flash_attn_for_moe_bench_fa4

Prebuilt wheels needed to run `projects/moe_benchmark/run_benchmark.py --model-type esm4_ddit` on Flash Attention 4 in [evolutionaryscale](https://github.com/evolutionaryscale/evolutionaryscale).

Both wheels exist because, as of April 2026, no upstream Dao-AILab release ships a working FA4 + cutlass-dsl 4.4.2 + quack 0.4 combination.

| Wheel | Source | Why |
|---|---|---|
| `flash_attn_4-4.0.0.dev20260428-py3-none-any.whl` | flash-attention main commit `ba59def94cd75dd9c0b32b9bff0731ba2e64a9a8` (post-#2513 *"SM90 FA4 QuACK 0.4 Compatibility"*) | The `fa4-v4.0.0.beta10` wheel calls `quack.copy_utils.get_smem_store_C(..., self.arch, transpose=...)` (positional `arch` arg) but `quack-kernels==0.4.0` has no `arch` parameter, so the bwd kernel raises `TypeError: got multiple values for argument 'transpose'`. The fix landed in flash-attention main commit `ebeff907`; this wheel is rebuilt from `ba59def9` (the head of main when the wheel was built). |
| `flash_attn-2.8.3-cp312-cp312-linux_x86_64.whl` | Stock `Dao-AILab/flash-attention` `v2.8.3` wheel with `flash_attn/cute/` removed (and matching `RECORD` entries deleted) | Stock FA2 v2.8.3 ships its own (older) `flash_attn/cute/` that imports `cutlass.utils.ampere_helpers` (no longer present in `cutlass-dsl 4.4.2`). Both FA2 and FA4 write to `flash_attn/cute/`, so leaving FA2's stale copy in place clobbers FA4's working namespace. We strip `flash_attn/cute/*` out of FA2 so FA4 owns that submodule. |

## Build details

- Target: Linux x86_64, CUDA 12.8, PyTorch 2.8, CPython 3.12.
- FA4 wheel: `pip wheel <flash-attention-main>/flash_attn/cute/ -w out --no-deps --no-build-isolation` after pinning `version = "4.0.0.dev20260428"` in `pyproject.toml`.
- FA2 wheel: stock `flash_attn-2.8.3+cu12torch2.8cxx11abiFALSE-cp312-cp312-linux_x86_64.whl`, repacked with the `flash_attn/cute/` files (and RECORD lines) deleted. Local-version tag `+cu12torch2.8cxx11abiFALSE` was dropped from the filename, but the wheel METADATA is otherwise unmodified.

## Usage in `pixi.toml`

```toml
flash-attn = { url = "https://github.com/jasonkrone/flash_attn_for_moe_bench_fa4/releases/download/v0.1/flash_attn-2.8.3-cp312-cp312-linux_x86_64.whl" }
flash-attn-4 = { url = "https://github.com/jasonkrone/flash_attn_for_moe_bench_fa4/releases/download/v0.1/flash_attn_4-4.0.0.dev20260428-py3-none-any.whl" }
```

## When to drop these wheels

Both hacks become obsolete once Dao-AILab ships a release that
1. includes the SM90 ↔ quack 0.4 compatibility fix (post-`fa4-v4.0.0.beta10`), and
2. drops `flash_attn/cute/` from the `flash-attn` 2.x wheel (or stops shipping FA2 alongside).

At that point, switch `pixi.toml` back to upstream URLs and delete this repo.
