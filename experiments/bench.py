#!/usr/bin/env python3
"""Benchmark driver for gpu-matmul-metal.

Runs cpu / naive / tiled at growing sizes, saves results/results.csv and
prints a small table. Timings depend on the machine; they are recorded
here as evidence, not as universal claims.
"""
import csv
import os
import subprocess

SIZES = [256, 512, 1024, 2048]
ITERS = 3

os.makedirs("results", exist_ok=True)
rows = []
for n in SIZES:
    print(f"N={n} ...", flush=True)
    p = subprocess.run(["./matmul", "bench", str(n), str(ITERS)],
                       capture_output=True, text=True)
    if p.returncode != 0:
        print(p.stderr)
        raise SystemExit(f"bench failed at N={n}")
    for line in p.stdout.splitlines():
        mode, nn, secs, gfl, diff = line.split(",")
        rows.append((mode, int(nn), float(secs), float(gfl), float(diff)))

with open("results/results.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["mode", "N", "seconds", "gflops", "max_abs_diff"])
    w.writerows(rows)

print()
print(f"{'mode':<8}{'N':>6}{'seconds':>12}{'GFLOP/s':>12}{'max diff':>12}")
for mode, n, secs, gfl, diff in rows:
    d = f"{diff:.2e}" if diff >= 0 else "-"
    print(f"{mode:<8}{n:>6}{secs:>12.4f}{gfl:>12.1f}{d:>12}")
print()
print("saved results/results.csv")
