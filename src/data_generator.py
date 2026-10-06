"""
Synthetic HPC workload generator with semantic metadata.
Produces job traces modeled after the Parallel Workloads Archive (PWA)
format, enriched with application-domain semantics for a heterogeneous
AI-HPC converged cluster.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Dict, Tuple

# ---------------------------------------------------------------------------
# Cluster topology (micro-exascale hybrid)
# ---------------------------------------------------------------------------
CLUSTER_CONFIG = {
    "compute": {"nodes": 128, "cores_per_node": 128, "gpus_per_node": 0,
                "mem_gb_per_node": 256},
    "accelerator": {"nodes": 24, "cores_per_node": 64, "gpus_per_node": 8,
                     "mem_gb_per_node": 512},
    "highmem": {"nodes": 4, "cores_per_node": 64, "gpus_per_node": 0,
                "mem_gb_per_node": 2048},
}

TOTAL_CPU_CORES = sum(
    p["nodes"] * p["cores_per_node"] for p in CLUSTER_CONFIG.values()
)
TOTAL_GPUS = sum(
    p["nodes"] * p["gpus_per_node"] for p in CLUSTER_CONFIG.values()
)

# Per-partition CPU pools (Slurm partition + cluster-wide GRES:gpu)
PARTITION_CPU_CAPACITY = {
    name: cfg["nodes"] * cfg["cores_per_node"]
    for name, cfg in CLUSTER_CONFIG.items()
}

# ---------------------------------------------------------------------------
# Semantic job categories with resource profiles
# ---------------------------------------------------------------------------
# mpi_network_weight: proxy for InfiniBand / all-to-all communication intensity
# (used for the simulated network-contention proxy metric)
JOB_CATEGORIES = {
    "climate_simulation": {
        "weight": 0.20, "partition": "compute",
        "cores_range": (64, 512), "gpu_range": (0, 0),
        "runtime_range_h": (2, 48), "mem_factor": 1.0,
        "power_draw_w": 250,
        "overestimate_range": (1.05, 1.6),
        "mpi_network_weight": 1.0,
    },
    "cfd_simulation": {
        "weight": 0.15, "partition": "compute",
        "cores_range": (32, 256), "gpu_range": (0, 0),
        "runtime_range_h": (1, 24), "mem_factor": 1.2,
        "power_draw_w": 280,
        "overestimate_range": (1.1, 1.8),
        "mpi_network_weight": 0.95,
    },
    "molecular_dynamics": {
        "weight": 0.12, "partition": "compute",
        "cores_range": (16, 128), "gpu_range": (0, 2),
        "runtime_range_h": (0.5, 12), "mem_factor": 0.8,
        "power_draw_w": 200,
        "overestimate_range": (1.2, 2.0),
        "mpi_network_weight": 0.75,
    },
    "ml_training": {
        "weight": 0.22, "partition": "accelerator",
        "cores_range": (8, 64), "gpu_range": (1, 8),
        "runtime_range_h": (1, 72), "mem_factor": 1.5,
        "power_draw_w": 700,
        "overestimate_range": (1.5, 3.5),
        "mpi_network_weight": 0.12,
    },
    "genomics_blast": {
        "weight": 0.13, "partition": "highmem",
        "cores_range": (4, 64), "gpu_range": (0, 0),
        "runtime_range_h": (0.5, 8), "mem_factor": 3.0,
        "power_draw_w": 180,
        "overestimate_range": (1.3, 2.5),
        "mpi_network_weight": 0.25,
    },
    "data_analytics": {
        "weight": 0.10, "partition": "compute",
        "cores_range": (4, 32), "gpu_range": (0, 1),
        "runtime_range_h": (0.25, 4), "mem_factor": 1.0,
        "power_draw_w": 150,
        "overestimate_range": (2.0, 4.0),
        "mpi_network_weight": 0.18,
    },
    "llm_inference": {
        "weight": 0.08, "partition": "accelerator",
        "cores_range": (4, 16), "gpu_range": (2, 8),
        "runtime_range_h": (0.1, 2), "mem_factor": 2.0,
        "power_draw_w": 800,
        "overestimate_range": (1.8, 3.0),
        "mpi_network_weight": 0.10,
    },
}

USER_PROFILES = ["research_group_A", "research_group_B", "industry_partner",
                 "student_project", "facility_ops"]


@dataclass
class HPCJob:
    job_id: int
    submit_time: float        # seconds from epoch-start
    requested_cores: int
    requested_gpus: int
    requested_mem_gb: float
    requested_time_s: float   # wall-clock limit
    actual_runtime_s: float
    job_category: str
    partition: str
    user_profile: str
    power_draw_w: float
    priority: int = 0
    start_time: float = -1.0
    end_time: float = -1.0
    wait_time: float = 0.0
    status: str = "queued"


def _sample_inter_arrival(rng: np.random.Generator, hour: int) -> float:
    """Poisson inter-arrival with diurnal pattern (peak 9-17h)."""
    base_rate = 0.008  # jobs / second
    if 9 <= (hour % 24) < 17:
        rate = base_rate * 2.5
    elif 17 <= (hour % 24) < 22:
        rate = base_rate * 1.2
    else:
        rate = base_rate * 0.4
    return rng.exponential(1.0 / rate)


def generate_workload(
    num_jobs: int = 5000,
    seed: int = 42,
    start_epoch: float = 0.0,
) -> pd.DataFrame:
    """Generate a synthetic workload trace with semantic metadata."""
    rng = np.random.default_rng(seed)
    categories = list(JOB_CATEGORIES.keys())
    weights = np.array([JOB_CATEGORIES[c]["weight"] for c in categories])
    weights /= weights.sum()

    jobs: List[Dict] = []
    current_time = start_epoch

    for jid in range(num_jobs):
        cat = rng.choice(categories, p=weights)
        profile = JOB_CATEGORIES[cat]

        hour = int((current_time / 3600) % 24)
        inter_arrival = _sample_inter_arrival(rng, hour)
        current_time += inter_arrival

        cores = int(rng.integers(profile["cores_range"][0],
                                 profile["cores_range"][1] + 1))
        gpus = int(rng.integers(profile["gpu_range"][0],
                                profile["gpu_range"][1] + 1))
        mem_gb = cores * 2.0 * profile["mem_factor"] + rng.normal(0, 4)
        mem_gb = max(4.0, mem_gb)

        runtime_h = rng.uniform(*profile["runtime_range_h"])
        actual_runtime_s = runtime_h * 3600
        oe_lo, oe_hi = profile.get("overestimate_range", (1.1, 2.5))
        overestimate = rng.uniform(oe_lo, oe_hi)
        requested_time_s = actual_runtime_s * overestimate

        user = rng.choice(USER_PROFILES)

        jobs.append({
            "job_id": jid,
            "submit_time": current_time,
            "requested_cores": cores,
            "requested_gpus": gpus,
            "requested_mem_gb": round(mem_gb, 1),
            "requested_time_s": round(requested_time_s, 1),
            "actual_runtime_s": round(actual_runtime_s, 1),
            "job_category": cat,
            "partition": profile["partition"],
            "user_profile": user,
            "power_draw_w": profile["power_draw_w"]
                            + rng.normal(0, profile["power_draw_w"] * 0.05),
            "mpi_network_weight": profile.get("mpi_network_weight", 0.5),
        })

    df = pd.DataFrame(jobs)
    return df


def generate_system_metrics(
    workload_df: pd.DataFrame,
    interval_s: float = 300.0,
    seed: int = 123,
) -> pd.DataFrame:
    """
    Generate system-level time-series metrics (CPU util, GPU util,
    memory usage, power, temperature) aligned to the workload trace.
    """
    rng = np.random.default_rng(seed)
    t_start = workload_df["submit_time"].min()
    t_end = workload_df["submit_time"].max() + workload_df["actual_runtime_s"].max()
    timestamps = np.arange(t_start, t_end, interval_s)
    n = len(timestamps)

    cpu_base = 0.35 + 0.25 * np.sin(2 * np.pi * timestamps / (24 * 3600))
    gpu_base = 0.25 + 0.20 * np.sin(2 * np.pi * (timestamps - 3600) / (24 * 3600))
    mem_base = 0.40 + 0.15 * np.sin(2 * np.pi * timestamps / (24 * 3600))

    for _, job in workload_df.iterrows():
        mask = (timestamps >= job["submit_time"]) & \
               (timestamps <= job["submit_time"] + job["actual_runtime_s"])
        cpu_base[mask] += job["requested_cores"] / TOTAL_CPU_CORES * 0.3
        if job["requested_gpus"] > 0:
            gpu_base[mask] += job["requested_gpus"] / TOTAL_GPUS * 0.4

    cpu_util = np.clip(cpu_base + rng.normal(0, 0.03, n), 0, 1)
    gpu_util = np.clip(gpu_base + rng.normal(0, 0.04, n), 0, 1)
    mem_util = np.clip(mem_base + rng.normal(0, 0.02, n), 0, 1)
    power_kw = (cpu_util * 250 * TOTAL_CPU_CORES / 128
                + gpu_util * 700 * TOTAL_GPUS) / 1000 + rng.normal(0, 5, n)
    temperature_c = 22 + 35 * (cpu_util * 0.5 + gpu_util * 0.5) + rng.normal(0, 1.5, n)

    metrics_df = pd.DataFrame({
        "timestamp": timestamps,
        "cpu_utilization": cpu_util,
        "gpu_utilization": gpu_util,
        "memory_utilization": mem_util,
        "power_kw": np.clip(power_kw, 0, None),
        "temperature_c": np.clip(temperature_c, 18, 85),
    })
    return metrics_df


if __name__ == "__main__":
    wl = generate_workload(5000)
    print(f"Generated {len(wl)} jobs spanning "
          f"{(wl['submit_time'].max()-wl['submit_time'].min())/3600:.1f} hours")
    print(wl.describe())
    metrics = generate_system_metrics(wl)
    print(f"\nSystem metrics: {len(metrics)} samples "
          f"({len(metrics)*5/60:.1f} minutes at 5-min intervals)")
