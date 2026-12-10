# How Metal execution works, and the bug the tests caught

This note explains the GPU concepts used in this project in plain language,
then documents the one real bug found during development.

## Metal's execution model

- **Thread**: the smallest worker. In this project each thread computes one
  output element of C.
- **Threadgroup**: a block of threads (here 16×16 = 256) that run together
  on one GPU core and can share **threadgroup memory** — a small, fast,
  on-chip scratchpad.
- **Grid**: all threadgroups together, covering the whole N×N output.
- **Barrier** (`threadgroup_barrier`): a sync point. "Nobody reads the
  shared tile until every thread in the group has written its piece."

The host (`src/main.m`) compiles the shaders from source at runtime with
`newLibraryWithSource:`, so the project needs only clang and the Metal
framework — no separate shader-compiler step.

## Why tiling helps

Main (device) memory is far away; threadgroup memory sits next to the
arithmetic units. In the naive kernel, computing one row of C re-reads a
full column of B per element — the same bytes are fetched from far memory
thousands of times. In the tiled kernel, each 16×16 block of A and B is
fetched **once** into the shared scratchpad and then reused by all 256
threads for 16 multiply-accumulate steps each. Fewer slow trips, same math.

## The bug: partial threadgroups at edges

**Symptom.** For N = 3, 17, 127, 255 (anything not a multiple of 16), the
tiled kernel returned garbage (`inf`, `1.3e38`). Multiples of 16 were
always correct. The naive kernel was correct at every size.

**Cause.** The host launched work with
`dispatchThreads:grid threadsPerThreadgroup:16×16` with grid = N×N.
When N is not a multiple of 16, Metal creates **nonuniform threadgroups**
at the edges — groups with *fewer than 256 threads*. The tiled kernel
assumes all 256 threads exist: it fills `As[16][16]` / `Bs[16][16]`
cooperatively, then every thread reads all 16 columns/rows of the tile.
In a partial group, some slots are never written, and the inner loop reads
uninitialized shared memory → garbage.

**Fix.** Launch with `dispatchThreadgroups:` and round the grid up to full
16×16 groups. Now every group has 256 threads; threads that fall outside
the matrix load 0.0 into the shared tiles (the kernels already guard their
loads) and simply skip the final store. Edge math stays exact because
adding zeros does not change the sum.

**Why the tests earned their keep.** The test suite deliberately includes
1, 3, 17, 127, 255 — sizes chosen to stress edges. It failed loudly on the
first run, before any "results" could be trusted. This is the same lesson
as Projects 1 and 8: the interesting hardware bugs live at the edges.

## Verification approach

- CPU reference (`matmul_cpu`, ikj order) computed for every test size.
- GPU results compared element-wise; tolerance `1e-3·√N` covers float
  reassociation. In practice the diff is exactly 0 on this machine because
  all three implementations accumulate in the same k order.
- The binary exits 2 on mismatch, so CI-style scripts cannot miss a
  regression.
- Determinism check: two runs must print byte-identical `max_abs_diff`.
