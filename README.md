# GPU Matmul on Metal — matrix multiplication on an Apple GPU, from scratch

**Project 10 in my AI-chip portfolio.**

Matrix multiplication is the workload that everything in AI runs on. This
project implements it three ways and measures all of them on an Apple
Silicon Mac:

1. **CPU** — a plain triple loop in C (the honest baseline)
2. **GPU naive** — one GPU thread per output element (Metal compute shader)
3. **GPU tiled** — 16×16 threadgroups cooperating through fast on-chip
   "threadgroup" memory, the classic GPU optimization

Every GPU result is checked against the CPU reference; the program exits
nonzero on any mismatch beyond float rounding. **All automated tests pass**
(sizes 1 → 512, including awkward sizes like 17 and 127 that stress edge
tiles).

## Measured results (Apple Silicon Mac, wall-clock per dispatch)

| N | CPU (GFLOP/s) | GPU naive | GPU tiled | GPU speedup |
|---|---|---|---|---|
| 256  | 16.0 | 62.6  | 81.9  | ~5× |
| 512  | 14.2 | 93.5  | 142.5 | ~10× |
| 1024 | 13.7 | 81.3  | 75.1  | ~6× |
| 2048 | 13.9 | 52.2  | 79.7  | ~6× |

Data: [results/results.csv](results/results.csv) · reproduce with `make bench`

Honest reading of the numbers: the GPU is consistently faster than the CPU,
and the tiled kernel wins where tiling matters (512, 2048). At 1024 the
naive kernel happened to win on this machine — real GPU performance depends
on the specific hardware and driver, which is exactly why benchmarks must
be measured, not assumed. Absolute GFLOP/s are far below the chip's peak
because these matrices are small and every dispatch is timed wall-clock,
including launch overhead. See [docs/metal.md](docs/metal.md).

## The one interesting bug

The first version failed for every matrix size that is not a multiple of
16 — sizes 3, 17, 127, 255 all returned garbage (`inf`, `1e38`). Cause:
the host used `dispatchThreads`, which silently launches *partial*
threadgroups at the edges; the tiled kernel then read shared-memory slots
that no thread had ever written. Fix: always launch full 16×16
threadgroups (`dispatchThreadgroups`, grid rounded up) and let the kernel
ignore out-of-range threads. The test suite (which includes N=17 and
N=127) caught this immediately. Details in [docs/metal.md](docs/metal.md).

## How a GPU thinks about matmul (60-second version)

- A GPU is thousands of tiny arithmetic units. `C[i][j] = Σ_k A[i][k]·B[k][j]`
  is perfect for it: every output element is independent.
- **Naive:** thread (i, j) loops over k and accumulates. Correct, but each
  thread pulls its row and column from slow main memory — neighboring
  threads re-fetch the same numbers thousands of times.
- **Tiled:** a 16×16 group of threads first *cooperates* to copy a 16×16
  slice of A and B into on-chip threadgroup memory (fast, shared), then
  each thread computes from the shared copy. Same math, far fewer slow
  memory trips. This is also exactly the idea behind the systolic array in
  my [Mini-NPU](https://github.com/SarahLakzit/mini-npu): reuse data while
  it is close.

## Reproduce

Requires macOS with Xcode Command Line Tools (clang + Metal framework).
Shaders are compiled from source at runtime — no separate Metal toolchain.

```bash
make          # builds ./matmul
make test     # correctness suite: 8 sizes, determinism, CLI errors
make bench    # cpu/naive/tiled at 256..2048 -> results/results.csv
```

## Repository layout

```
src/matmul.metal        naive + tiled Metal compute shaders
src/main.m              host: deterministic data, timing, CPU reference,
                        GPU dispatch, verification, CSV output
verification/test_p10.py  golden tests (correctness incl. edge sizes)
experiments/bench.py    benchmark driver
results/results.csv     measured run on this machine
docs/metal.md           how Metal execution works + the dispatch bug
```

## Honest limitations

- Square `float32` matrices only; no double precision, no rectangular
  shapes, no integer/quantized paths.
- Timings are wall-clock per dispatch on one machine, not GPU-timestamp
  microbenchmarks; they include launch overhead and are not reproducible
  across hardware.
- No comparison against Apple's optimized Accelerate/MPS libraries — the
  point is to write and verify the kernels myself, not to win.
- Correctness is verified against the C CPU reference within float
  rounding tolerance, not against a formal specification.

## License

MIT
