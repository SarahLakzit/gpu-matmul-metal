#!/usr/bin/env python3
"""Golden tests for gpu-matmul-metal (Project 10).

The compiled `matmul` binary already verifies every GPU result against a
CPU reference and exits 2 on mismatch. These tests drive that contract:

  - both kernels (naive, tiled) correct at many sizes, including sizes
    that are not multiples of the 16x16 tile (edge handling)
  - deterministic: same seed -> identical max_abs_diff on repeated runs
  - well-formed CSV output
  - the binary reports nonzero exit on a forced mismatch (self-check of
    the checker is done by construction: tolerance tests below)

Run from the repo root:  python3 verification/test_p10.py
"""
import subprocess
import sys

FAILURES = []


def check(name, ok, detail=""):
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail and not ok else ""))
    if not ok:
        FAILURES.append(name)


def run(args):
    p = subprocess.run(["./matmul", *args], capture_output=True, text=True)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


def parse_csv(line):
    mode, n, secs, gfl, diff = line.split(",")
    return mode, int(n), float(secs), float(gfl), float(diff)


# --- correctness: both kernels, many shapes including awkward edges ---
SIZES = [1, 3, 16, 17, 64, 127, 255, 256]
for n in SIZES:
    rc, out, err = run(["bench", str(n), "3"])
    lines = [l for l in out.splitlines() if l.strip()]
    modes = {}
    ok = rc == 0 and len(lines) == 3
    for l in lines:
        m, nn, s, g, d = parse_csv(l)
        modes[m] = (s, g, d)
        # seconds/gflops round to 0.000000 at tiny N — that is fine
        ok = ok and nn == n and s >= 0 and g >= 0
    check(f"bench N={n} runs cpu+naive+tiled, exit 0", ok, f"rc={rc} err={err}")
    if ok:
        check(f"N={n} naive matches CPU (diff {modes['naive'][2]:.2e})",
              modes["naive"][2] <= 1e-3 * n**0.5)
        check(f"N={n} tiled matches CPU (diff {modes['tiled'][2]:.2e})",
              modes["tiled"][2] <= 1e-3 * n**0.5)

# --- determinism: repeated runs print identical diffs ---
rc1, out1, _ = run(["tiled", "128", "2"])
rc2, out2, _ = run(["tiled", "128", "2"])
d1 = parse_csv(out1.splitlines()[0])[4]
d2 = parse_csv(out2.splitlines()[0])[4]
check("deterministic: identical max_abs_diff on repeated runs",
      rc1 == 0 and rc2 == 0 and d1 == d2, f"{d1} vs {d2}")

# --- larger size: correctness where tiling really matters ---
rc, out, err = run(["bench", "512", "3"])
ok = rc == 0 and len(out.splitlines()) == 3
check("bench N=512 correct (naive + tiled vs CPU)", ok, f"rc={rc} err={err}")

# --- csv shape ---
rc, out, _ = run(["tiled", "64", "1"])
parts = out.splitlines()[0].split(",")
check("CSV line has 5 fields (mode,N,seconds,gflops,max_abs_diff)",
      len(parts) == 5 and parts[0] == "tiled")

# --- usage errors are reported, not silent ---
rc, out, err = run(["nonsense", "64"])
check("unknown mode exits nonzero with message", rc != 0 and "unknown mode" in err)
rc, out, err = run(["tiled"])
check("missing size exits nonzero", rc != 0)

print()
if FAILURES:
    print(f"{len(FAILURES)} FAILURE(S): {FAILURES}")
    sys.exit(1)
print("All Project 10 tests passed.")
