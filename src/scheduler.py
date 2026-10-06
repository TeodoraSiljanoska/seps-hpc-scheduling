"""
Partition-aware schedulers modeling Slurm-style partitions + cluster-wide GRES:gpu.

- CPU cores are drawn from the job's Slurm partition (compute / accelerator / highmem).
- GPUs are a single trackable pool (GRES) shared across partitions, matching common
  Slurm configurations for accelerator workloads.

SEPS: semantic runtime adjustment + complementarity ranking + optional LSTM forecast
signals (predicted GPU util, power, temperature) for power-/load-aware backfill scoring.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional
from dataclasses import dataclass, field

from .data_generator import PARTITION_CPU_CAPACITY, TOTAL_GPUS, JOB_CATEGORIES

# Fixed category order for the one-hot complementarity baseline (ablation).
_ONEHOT_CATS: tuple = tuple(sorted(JOB_CATEGORIES.keys()))
_CAT_TO_ONEHOT_IDX: Dict[str, int] = {c: i for i, c in enumerate(_ONEHOT_CATS)}
_SEM_EMB_DIM_ONEHOT: int = 96  # match TransE concat width for comparable cosine geometry


# -----------------------------------------------------------------------
@dataclass
class PartitionedClusterState:
    """Per-partition CPU pools + cluster-wide GPU pool (GRES)."""
    free_cores: Dict[str, int] = field(default_factory=dict)
    free_gpus: int = TOTAL_GPUS
    running_jobs: List[Dict] = field(default_factory=list)
    completed_jobs: List[Dict] = field(default_factory=list)
    current_time: float = 0.0

    def __post_init__(self):
        if not self.free_cores:
            self.free_cores = {k: v for k, v in PARTITION_CPU_CAPACITY.items()}

    def can_fit(self, job: Dict) -> bool:
        part = job["partition"]
        return (self.free_cores.get(part, 0) >= job["requested_cores"]
                and self.free_gpus >= job["requested_gpus"])

    def allocate(self, job: Dict) -> None:
        part = job["partition"]
        self.free_cores[part] -= job["requested_cores"]
        self.free_gpus -= job["requested_gpus"]
        job["start_time"] = self.current_time
        job["end_time"] = self.current_time + job["actual_runtime_s"]
        job["wait_time"] = self.current_time - job["submit_time"]
        job["status"] = "running"
        self.running_jobs.append(job)

    def release_finished(self) -> None:
        still = []
        for job in self.running_jobs:
            if job["end_time"] <= self.current_time:
                self.free_cores[job["partition"]] += job["requested_cores"]
                self.free_gpus += job["requested_gpus"]
                job["status"] = "completed"
                self.completed_jobs.append(job)
            else:
                still.append(job)
        self.running_jobs = still

    def next_completion_time(self) -> float:
        if not self.running_jobs:
            return float("inf")
        return min(j["end_time"] for j in self.running_jobs)

    def estimate_reservation_time(self, head: Dict) -> float:
        if self.can_fit(head):
            return self.current_time
        need_c = head["requested_cores"]
        need_g = head["requested_gpus"]
        part = head["partition"]
        sim_c = dict(self.free_cores)
        sim_g = self.free_gpus
        for job in sorted(self.running_jobs, key=lambda j: j["end_time"]):
            sim_c[job["partition"]] += job["requested_cores"]
            sim_g += job["requested_gpus"]
            if sim_c[part] >= need_c and sim_g >= need_g:
                return job["end_time"]
        return float("inf")


def _advance(state, queue, events, event_idx_ref):
    event_idx = event_idx_ref[0]
    next_submit = (events[event_idx]["submit_time"]
                   if event_idx < len(events) else float("inf"))
    next_complete = state.next_completion_time()
    state.current_time = min(next_submit, next_complete)
    state.release_finished()
    while (event_idx < len(events)
           and events[event_idx]["submit_time"] <= state.current_time):
        queue.append(events[event_idx])
        event_idx += 1
    event_idx_ref[0] = event_idx


def _raise_if_deadlock(state, queue, events_done: bool) -> None:
    """Fail fast if queued jobs can never start (demand > partition/GRES capacity)."""
    if not queue or state.running_jobs or not events_done:
        return
    if any(state.can_fit(j) for j in queue):
        return
    raise RuntimeError(
        "Scheduling deadlock: queued jobs cannot fit any partition or the shared GPU pool "
        "(check requested_cores vs PARTITION_CPU_CAPACITY and requested_gpus vs TOTAL_GPUS)."
    )


def fcfs_schedule(jobs_df: pd.DataFrame) -> pd.DataFrame:
    jobs = jobs_df.to_dict("records")
    state = PartitionedClusterState()
    queue: List[Dict] = []
    events = sorted(jobs, key=lambda j: j["submit_time"])
    eidx = [0]
    while eidx[0] < len(events) or queue or state.running_jobs:
        _advance(state, queue, events, eidx)
        if not queue:
            continue
        i = 0
        while i < len(queue):
            if state.can_fit(queue[i]):
                state.allocate(queue.pop(i))
            else:
                i += 1
        _raise_if_deadlock(state, queue, eidx[0] >= len(events))
        if not queue and not state.running_jobs and eidx[0] >= len(events):
            break
    return pd.DataFrame(state.completed_jobs)


def backfill_schedule(jobs_df: pd.DataFrame) -> pd.DataFrame:
    jobs = jobs_df.to_dict("records")
    state = PartitionedClusterState()
    queue: List[Dict] = []
    events = sorted(jobs, key=lambda j: j["submit_time"])
    eidx = [0]
    while eidx[0] < len(events) or queue or state.running_jobs:
        _advance(state, queue, events, eidx)
        if not queue:
            continue
        while queue and state.can_fit(queue[0]):
            state.allocate(queue.pop(0))
        if not queue:
            continue
        head = queue[0]
        res_time = state.estimate_reservation_time(head)
        backfilled = []
        for i in range(1, len(queue)):
            job = queue[i]
            est_end = state.current_time + job["requested_time_s"]
            if est_end <= res_time and state.can_fit(job):
                state.allocate(job)
                backfilled.append(i)
        for i in reversed(backfilled):
            queue.pop(i)
        _raise_if_deadlock(state, queue, eidx[0] >= len(events))
        if not queue and not state.running_jobs and eidx[0] >= len(events):
            break
    return pd.DataFrame(state.completed_jobs)


def seps_schedule(
    jobs_df: pd.DataFrame,
    semantic_embeddings: np.ndarray,
    category_runtime_factors: Dict[str, float] = None,
    forecast_profile: Optional[Dict[str, float]] = None,
    embedding_mode: str = "transe",
) -> pd.DataFrame:
    """
    Semantic-enhanced EASY backfill with optional LSTM forecast profile:
      forecast_profile keys (all optional, [0,1] for util unless noted):
        - gpu_util: predicted short-horizon GPU utilization
        - cpu_util: predicted CPU utilization
        - power_kw: predicted power (kW)
        - temperature_c: predicted temperature (°C)
    """
    if category_runtime_factors is None:
        category_runtime_factors = {}
    fp = forecast_profile or {}

    jobs = jobs_df.to_dict("records")
    if embedding_mode not in ("transe", "onehot"):
        raise ValueError("embedding_mode must be 'transe' or 'onehot'")
    if embedding_mode == "transe":
        for i, job in enumerate(jobs):
            job["_sem_emb"] = semantic_embeddings[i]
    else:
        d = _SEM_EMB_DIM_ONEHOT
        k = len(_ONEHOT_CATS)
        for job in jobs:
            v = np.zeros(d, dtype=np.float64)
            ci = _CAT_TO_ONEHOT_IDX.get(job.get("job_category"), 0)
            if 0 <= ci < k:
                v[ci] = 1.0
            job["_sem_emb"] = v

    state = PartitionedClusterState()
    queue: List[Dict] = []
    events = sorted(jobs, key=lambda j: j["submit_time"])
    eidx = [0]

    pred_gpu = float(fp.get("gpu_util", 0.5))
    pred_cpu = float(fp.get("cpu_util", 0.5))
    pred_power = float(fp.get("power_kw", 400.0))
    pred_temp = float(fp.get("temperature_c", 45.0))

    def _adjusted_end(job: Dict) -> float:
        factor = category_runtime_factors.get(job["job_category"], 1.0)
        return state.current_time + job["requested_time_s"] * factor

    def _score(job: Dict, comp: float) -> float:
        """Complementarity + forecast-aware GPU/power shaping (predictive load)."""
        score = comp
        # Encourage GPU backfills when forecast says GPUs are relatively idle
        if job["requested_gpus"] > 0:
            score += 0.2 * (1.0 - pred_gpu) * (job["requested_gpus"] / 8.0)
        # Power-/thermal-aware: soften promotion of high-draw jobs under hot forecast
        pdraw = float(job.get("power_draw_w", 200.0))
        thermal_pressure = max(0.0, (pred_temp - 35.0) / 40.0)
        power_pressure = max(0.0, (pred_power - 350.0) / 400.0)
        pressure = min(1.0, 0.5 * thermal_pressure + 0.5 * power_pressure)
        score *= max(0.35, 1.0 - pressure * (pdraw / 900.0))
        # CPU-heavy MPI jobs: slight preference when CPU forecast headroom
        if job["requested_gpus"] == 0 and job["requested_cores"] >= 64:
            score += 0.08 * (1.0 - pred_cpu)
        return score

    while eidx[0] < len(events) or queue or state.running_jobs:
        _advance(state, queue, events, eidx)
        if not queue:
            continue
        while queue and state.can_fit(queue[0]):
            state.allocate(queue.pop(0))
        if not queue:
            continue
        head = queue[0]
        res_time = state.estimate_reservation_time(head)
        # One centroid for all candidates in this step (running set unchanged until
        # allocations below). Avoids O(|queue|×|running|) recomputation of np.mean.
        running_embs = [j["_sem_emb"] for j in state.running_jobs
                        if "_sem_emb" in j]
        if running_embs:
            _centroid = np.mean(running_embs, axis=0)
            _cent_n = float(np.linalg.norm(_centroid))
        else:
            _centroid = None
            _cent_n = 0.0

        def _complementarity_cached(job: Dict) -> float:
            if _centroid is None or _cent_n < 1e-8:
                return 0.5
            n1 = float(np.linalg.norm(job["_sem_emb"]))
            if n1 < 1e-8:
                return 0.5
            cos_sim = float(np.dot(job["_sem_emb"], _centroid) / (n1 * _cent_n))
            return (1.0 - cos_sim) / 2.0

        candidates = []
        for i in range(1, len(queue)):
            job = queue[i]
            adj_end = _adjusted_end(job)
            if adj_end <= res_time and state.can_fit(job):
                comp = _complementarity_cached(job)
                candidates.append((_score(job, comp), i))
        candidates.sort(reverse=True)
        backfilled = []
        for _, i in candidates:
            job = queue[i]
            if state.can_fit(job):
                state.allocate(job)
                backfilled.append(i)
        for i in sorted(backfilled, reverse=True):
            queue.pop(i)
        _raise_if_deadlock(state, queue, eidx[0] >= len(events))
        if not queue and not state.running_jobs and eidx[0] >= len(events):
            break
    return pd.DataFrame(state.completed_jobs)


def seps_no_semantic(
    jobs_df: pd.DataFrame,
    semantic_embeddings: np.ndarray,
    category_runtime_factors: Dict[str, float] = None,
) -> pd.DataFrame:
    if category_runtime_factors is None:
        category_runtime_factors = {}
    jobs = jobs_df.to_dict("records")
    state = PartitionedClusterState()
    queue: List[Dict] = []
    events = sorted(jobs, key=lambda j: j["submit_time"])
    eidx = [0]
    while eidx[0] < len(events) or queue or state.running_jobs:
        _advance(state, queue, events, eidx)
        if not queue:
            continue
        while queue and state.can_fit(queue[0]):
            state.allocate(queue.pop(0))
        if not queue:
            continue
        head = queue[0]
        res_time = state.estimate_reservation_time(head)
        backfilled = []
        for i in range(1, len(queue)):
            job = queue[i]
            factor = category_runtime_factors.get(job["job_category"], 1.0)
            adj_end = state.current_time + job["requested_time_s"] * factor
            if adj_end <= res_time and state.can_fit(job):
                state.allocate(job)
                backfilled.append(i)
        for i in reversed(backfilled):
            queue.pop(i)
        _raise_if_deadlock(state, queue, eidx[0] >= len(events))
        if not queue and not state.running_jobs and eidx[0] >= len(events):
            break
    return pd.DataFrame(state.completed_jobs)
