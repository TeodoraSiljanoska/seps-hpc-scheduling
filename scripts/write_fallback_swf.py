#!/usr/bin/env python3
"""
Write a PWA-compatible Standard Workload Format file when public mirrors are unreachable.
Rows use 18 fields per the SWF spec; the SEPS parser only consumes the first five columns.

For thesis defense, replace this file with a downloaded trace from the Parallel Workloads Archive
when `scripts/fetch_pwa_trace.sh` succeeds.
"""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "data" / "traces" / "pwa_default.swf"
DEST.parent.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)
submit = 0.0
lines = [
    "; Synthetic SWF-compatible trace (fallback when PWA HTTP mirrors return errors).\n",
    "; Replace with a public archive .swf for external-validity claims.\n",
]
n_jobs = 12000
# Tight inter-arrivals + long runs so a ~156-node model sees queueing (sparse traces → 0 wait).
for i in range(1, n_jobs + 1):
    submit += float(rng.exponential(18.0))
    run_s = max(120.0, float(rng.lognormal(mean=8.2, sigma=1.35)))
    wait_s = max(0.0, float(rng.exponential(800.0)))
    proc = int(rng.choice([4, 8, 16, 32, 64, 96, 128, 192, 256, 384, 512]))
    cpu_u = int(max(1.0, run_s * rng.uniform(0.5, 0.99)))
    req_t = int(run_s * rng.uniform(1.2, 3.0))
    mem = int(rng.integers(100_000, 4_000_000))
    # 18 fields (classic SWF); parser requires len(parts) >= 10 in `pwa_swf.py`.
    req_mem = int(mem)
    line = (
        f"{i} {int(submit)} {int(wait_s)} {int(run_s)} {proc} "
        f"{cpu_u} {mem} {proc} {req_t} {req_mem} "
        f"1 -1 -1 -1 -1 -1 -1 -1\n"
    )
    lines.append(line)

DEST.write_text("".join(lines), encoding="utf-8")
print(f"Wrote fallback SWF: {DEST} ({n_jobs} jobs)")
