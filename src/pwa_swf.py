"""
Load Standard Workload Format (SWF) traces from the Parallel Workloads Archive.
Supports chronological train/test slicing (start_job_offset) and controllable
GPU workload intensity (gpu_share_override) for heterogeneous contention stress tests.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, List

from src.data_generator import PARTITION_CPU_CAPACITY

_SEM_LABELS = [
    ("hpc_mpi_large", "compute", 0.9),
    ("hpc_mpi_medium", "compute", 0.7),
    ("hpc_throughput", "compute", 0.25),
    ("gpu_workload", "accelerator", 0.12),
    ("memory_intensive", "highmem", 0.2),
]


def _det_unit_u64(x: int, salt: int) -> float:
    v = (x * 6364136223846793005 + salt) & 0xFFFFFFFFFFFFFFFF
    return (v >> 11) / 9007199254740992.0


def _det_uniform(lo: float, hi: float, jid: int, salt: int) -> float:
    return lo + _det_unit_u64(jid, salt) * (hi - lo)


def _det_int(lo: int, hi: int, jid: int, salt: int) -> int:
    if hi <= lo:
        return lo
    span = hi - lo + 1
    return lo + int(_det_unit_u64(jid, salt) * span) % span


def load_pwa_swf(
    path: str,
    max_jobs: Optional[int] = None,
    start_job_offset: int = 0,
    seed: int = 42,
    submit_time_offset: float = 0.0,
    submit_time_scale: float = 1.0,
    processor_demand_scale: float = 1.0,
    gpu_share_override: Optional[float] = None,
) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"SWF trace not found: {path}")

    rows: List[List[float]] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line[0] in ";#":
                continue
            parts = line.split()
            if len(parts) < 10:
                continue
            try:
                job_id = int(float(parts[0]))
                submit = float(parts[1])
                wait = float(parts[2])
                run = float(parts[3])
                alloc_proc = int(float(parts[4]))
                if submit < 0 or run <= 0 or alloc_proc <= 0:
                    continue
                rows.append([job_id, submit, wait, run, alloc_proc])
            except (ValueError, IndexError):
                continue

    if not rows:
        raise ValueError(f"No valid SWF jobs parsed from {path}")

    df = pd.DataFrame(
        rows,
        columns=["job_id", "submit_time", "wait_time_swf", "actual_runtime_s",
                 "requested_cores"],
    )
    df = df.sort_values("submit_time").reset_index(drop=True)

    global_s0 = float(df["submit_time"].iloc[0])
    st_scale = float(submit_time_scale)
    if st_scale <= 0:
        raise ValueError("submit_time_scale must be positive")
    if st_scale != 1.0:
        df["submit_time"] = global_s0 + (df["submit_time"] - global_s0) * st_scale

    start_idx = max(0, int(start_job_offset))
    if max_jobs is not None:
        df = df.iloc[start_idx : start_idx + int(max_jobs)].reset_index(drop=True)
    else:
        df = df.iloc[start_idx:].reset_index(drop=True)

    pd_scale = float(processor_demand_scale)
    if pd_scale <= 0:
        raise ValueError("processor_demand_scale must be positive")

    _ = seed
    jobs = []
    for _, r in df.iterrows():
        jid = int(r["job_id"])
        raw_c = max(1, int(r["requested_cores"]))
        cores = max(1, min(512, int(round(raw_c * pd_scale))))
        run_s = max(1.0, float(r["actual_runtime_s"]))
        submit = float(r["submit_time"]) + submit_time_offset

        route_c = raw_c
        h = (jid * 7919 + 104729) % 1000
        u_gpu = _det_unit_u64(jid, salt=0x69AA)

        if gpu_share_override is not None and u_gpu < float(gpu_share_override):
            cat, part, mpi_w = _SEM_LABELS[3]
            cores = min(cores, 64)
        elif route_c >= 128:
            cat, part, mpi_w = _SEM_LABELS[0]
        elif route_c >= 32:
            cat, part, mpi_w = _SEM_LABELS[1]
        elif h < 150:
            cat, part, mpi_w = _SEM_LABELS[3]
            cores = min(cores, 64)
        elif h < 220:
            cat, part, mpi_w = _SEM_LABELS[4]
        else:
            cat, part, mpi_w = _SEM_LABELS[2]

        gpus = 0
        if part == "accelerator":
            if gpu_share_override is not None:
                gpus = _det_int(2, 8, jid, salt=0x51EE)
            else:
                hi = min(8, max(1, cores // 8 + 1))
                gpus = _det_int(1, hi, jid, salt=0x51EE)

        overestimate = _det_uniform(1.2, 2.5, jid, salt=0xA5EED)
        requested_time_s = run_s * overestimate
        user = f"pwa_user_{h % 5}"

        part_cap = int(PARTITION_CPU_CAPACITY.get(part, cores))
        cores = max(1, min(int(cores), part_cap))

        jobs.append({
            "job_id": len(jobs),
            "submit_time": submit,
            "requested_cores": cores,
            "requested_gpus": gpus,
            "requested_mem_gb": float(cores * 2),
            "requested_time_s": round(requested_time_s, 1),
            "actual_runtime_s": round(run_s, 1),
            "job_category": cat,
            "partition": part,
            "user_profile": user,
            "power_draw_w": 300.0 + 400.0 * (gpus / 8.0),
            "mpi_network_weight": mpi_w,
        })

    return pd.DataFrame(jobs)
