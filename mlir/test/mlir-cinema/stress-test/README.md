# `mlir-cinema` Stress-Test and Demo

This directory contains a realistic, multi-function MLIR compilation demo for
demonstrating and stress-testing `IRHistoryRecorder` and `mlir-cinema`.

## Files

- `transformer_block_demo.mlir` — A 314-line pre-norm Transformer block written
  in `func`, `tensor`, `linalg`, `arith`, and `math`:
  - `private @unused_debug_scratch`: Dead helper eliminated by `symbol-dce`.
  - `private @rmsnorm_f32`: RMSNorm (square, row sum reduction, `math.rsqrt`,
    affine scaling, plus foldable/dead ops for early canonicalization).
  - `private @scaled_dot_product_attention`: `K^T` transpose, `Q @ K^T`,
    scaling, numerically stable 3-stage Softmax, and `probs @ V`.
  - `private @swiglu_mlp`: SwiGLU feed-forward block
    (`(silu(X @ W_gate) * (X @ W_up)) @ W_down + bias`).
  - `@transformer_block`: Top-level residual Transformer layer calling the
    helpers above.
- `run_demo.sh` — Runner script that lowers `transformer_block_demo.mlir` all
  the way from high-level `tensor`/`linalg` through elementwise fusion,
  one-shot bufferization (`memref`), nested `scf.for` loops, LICM, `cf` CFG,
  and `llvm` dialect (~1,168 peak IR lines / ~1,015 ops across 67 pass stages
  and >11,000 action attempts).

## Usage

### Interactive terminal playback

```sh
./run_demo.sh play --bin-dir /path/to/build/bin
```

Pass-level overview (fast tour across all 67 passes):

```sh
./run_demo.sh play --granularity pass --speed 1.2 --theme catppuccin-mocha
```

If `mlir-opt` and `mlir-cinema` are on `PATH` (or under `build/base/llvm/bin`),
`--bin-dir` can be omitted.

### Record and print summary (headless stress test)

```sh
./run_demo.sh summary --bin-dir /path/to/build/bin
```

To stress-test multi-threaded snapshot scoping (e.g. under AddressSanitizer):

```sh
./run_demo.sh summary --bin-dir /path/to/build-asan/bin --multithreaded
```

### Export interactive HTML report, asciicast v2 (`.cast`), or animated GIF

```sh
# Single-file offline HTML explorer (diffs, IR pickaxe search, dialect river, hotspots)
./run_demo.sh report

# Deterministic asciicast v2 recording (pass-level tour)
./run_demo.sh export-cast --granularity pass --speed 1.5 --fps 20

# Render directly to GIF (requires `agg` on PATH)
./run_demo.sh gif --granularity pass --speed 1.5 --fps 20
```
