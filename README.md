# SEPS: Semantically-Enriched Predictive Scheduler for heterogeneous HPC systems

<!-- DOI_BADGE -->

This repository contains the discrete-event simulator, the workload trace and the results for the revised article

> T. Siljanoska Taskovska and P. Mitrevski, *Semantically-Enriched Predictive Scheduling for Heterogeneous HPC Systems: Integrating Knowledge Graph Embeddings with Temporal Prediction* (Baltic Journal of Modern Computing, revised).

SEPS extends EASY backfilling with three components:

1. **Out-of-sample category-specific runtime adjustment.** A factor \(f_c = \mathbb{E}[\text{actual runtime} / \text{requested walltime} \mid \text{category } c]\), estimated strictly on a separate historical training window (`jobs[0:3000]`), calibrates user-requested walltimes when checking backfill candidates against the head-of-queue reservation.
2. **Knowledge-graph complementarity.** TransE embeddings (d = 32) of a job's category, partition and user profile are concatenated into a 96-dimensional vector. Candidates are ranked by normalized cosine distance \((1 - \cos \theta)/2\) against the centroid embedding of currently running jobs.
3. **Causal telemetry forecasting.** A two-layer LSTM predicts CPU/GPU/memory utilisation, power and temperature 6 steps (30 min) ahead from a 24-step window using strictly causal step-by-step inference. A Transformer and a naive persistence forecast (\(x_{t+1} = x_t\)) are evaluated under the same protocol as reference baselines.

Jobs are never terminated at their adjusted runtime estimate; every job executes to its true completion (bounded by its user-requested termination walltime). When a backfilled job's actual runtime exceeds the FCFS head reservation boundary (\(t_{\text{res}}\)), SEPS permits a bounded reservation slip rather than killing active work.

## Simulated cluster

| Partition   | Nodes | Cores per node | GPUs per node | Total CPU cores | Total GPUs |
|-------------|------:|---------------:|--------------:|----------------:|-----------:|
| Compute     |   128 |            128 |             0 |          16,384 |          0 |
| Accelerator |    24 |             64 |             8 |           1,536 |        192 |
| High memory |     4 |             64 |             0 |             256 |          0 |
| **Total**   | **156** |            – |             – |      **18,176** |    **192** |

Source: `CLUSTER_CONFIG` in `src/data_generator.py`.

## Repository layout

```text
src/
  data_generator.py       cluster topology, job categories, synthetic telemetry
  pwa_swf.py              SWF trace loader, chronological slicing, GPU stress override
  semantic_enrichment.py  knowledge graph + TransE embeddings
  time_series_model.py    LSTM, Transformer, and causal step-by-step forecast builders
  scheduler.py            FCFS, EASY backfill, SEPS, overrun tracking, and 7 ablation variants
  evaluation.py           metrics (waiting time, slowdown, utilization, MPI proxy, overrun rate)
  main.py                 chronological split & multi-seed experiment driver
generate_figures.py       publication figures from results/experiment_summary.json
data/traces/              NASA Ames iPSC/860 trace (Parallel Workloads Archive)
results/                  experiment_summary_temporal_split.json, experiment_summary_gpu_stress.json, figures/
docker/                   optional single-container Slurm configuration
```

## Installation

Python 3.10 or newer:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing the results

```bash
# 1. Primary 24-seed chronological train[0:3000] -> eval[3000:6000] evaluation + 7-way ablation
python -m src.main --use-default-trace --jobs 3000 --output-tag temporal_split

# 2. High-GPU-contention stress test (45% GPU workload share, 5 seeds)
python -m src.main --use-default-trace --jobs 3000 --gpu-share 0.45 --quick --output-tag gpu_stress

# 3. Regenerate publication PNG figures in results/figures/
python generate_figures.py
```

The primary run trains $f_c$, TransE, normalization statistics $(\mu, \sigma)$, and sequence forecasters strictly on `jobs[0:3000]` and evaluates scheduling policies on the unseen slice `jobs[3000:6000]`. Submission times are compressed by `0.025` and processor requests are scaled by `56` (capped at 512 cores and partition capacity).

## Results (Chronological Out-of-Sample Split, 24 Seeds)

All numbers below are evaluated out-of-sample on `jobs[3000:6000]` across 24 seeds. FCFS and EASY backfill are deterministic; SEPS variance reflects neural network and embedding initialization.

| Metric | FCFS | EASY BF | SEPS (24 seeds) | Δ vs. EASY BF |
|---|---:|---:|---:|---:|
| Average waiting time (h) | 0.940 | 0.822 | 0.748 ± 0.011 | **-8.93%** |
| Median waiting time (h) | 0.446 | 0.183 | 0.062 ± 0.005 | **-66.1%** |
| 95th percentile waiting time (h) | 3.71 | 4.10 | 3.68 | **-10.4%** |
| Average bounded slowdown | 86.92 | 32.35 | 39.32 ± 0.89 | +21.5% |
| Median bounded slowdown, primary seed | 9.33 | 4.70 | 3.12 | **-33.6%** |
| Makespan (h) | 20.79 | 24.03 | 22.77 ± 0.03 | **-5.23%** |
| CPU utilization (%) | 56.36 | 48.76 | 51.45 ± 0.07 | +2.69 pp |
| GPU utilization (%) | 3.82 | 3.30 | 3.48 ± 0.01 | +0.18 pp |
| MPI communication pressure proxy | 0.342 | 0.296 | 0.312 ± 0.000 | +5.52% |
| Backfilled jobs | 0 | 2,294.0 | 2,299.1 ± 8.5 | +0.22% |
| Reservation overrun rate (%) | 0.0% | 0.0% | 3.64 ± 0.26% | +3.64 pp |
| Mean overrun slip (s) | 0.0 | 0.0 | 85.7 ± 21.1 | +85.7 s |

- Paired t-test on per-seed waiting-time reductions: $t(23) = 32.4$, $p < 0.0001$, 95% CI $[0.069, 0.078]$ h (SEPS outperforms EASY BF in 24/24 seeds, ranging from `0.051` to `0.093` h).

### Expanded 7-Way Ablation (Primary Seed 42)

| Configuration | Average waiting time (h) | Δ vs. EASY BF | Mean bounded slowdown | Median bounded slowdown |
|---|---:|---:|---:|---:|
| EASY backfill | 0.822 | – | 32.35 | 4.70 |
| RT-Adjust only | 0.774 | -5.75% | 40.16 | 4.55 |
| TransE + RT (No telemetry) | 0.764 | -7.07% | 40.32 | 3.01 |
| OneHot + RT + LSTM | 0.758 | -7.72% | 39.68 | 2.36 |
| SEPS (TransE + RT + Transformer) | 0.755 | -8.13% | 39.64 | 2.93 |
| SEPS (TransE + RT + LSTM) | 0.754 | -8.19% | 40.28 | 3.12 |
| TransE + RT + Persistence ($x_{t+1} = x_t$) | 0.751 | -8.64% | 40.03 | 2.91 |

### High-GPU-Contention Stress Test (`--gpu-share 0.45`, 5 Seeds)

Routing ~45% of tasks (requesting 2–8 GPUs each) to the accelerator partition increases cluster-wide GPU utilization to **22.55%–26.29%**:

| Metric | FCFS | EASY BF | SEPS (5 seeds) | Δ vs. EASY BF |
|---|---:|---:|---:|---:|
| Average waiting time (h) | 0.707 | 0.933 | 0.905 ± 0.023 | **-3.03%** |
| Median waiting time (h) | 0.040 | 0.340 | 0.212 ± 0.004 | **-37.7%** |
| Average bounded slowdown | 81.46 | 69.20 | 74.59 ± 0.97 | +7.79% |
| Median bounded slowdown, primary seed | 1.79 | 7.75 | 4.41 | **-43.1%** |
| Makespan (h) | 17.48 | 20.38 | 20.19 ± 0.07 | **-0.92%** |
| GPU utilization (%) | 26.29 | 22.55 | 22.76 ± 0.08 | +0.21 pp |
| Reservation overrun rate (%) | 0.0% | 0.0% | 4.08 ± 0.53% | +4.08 pp |

## Workload trace

`data/traces/pwa_default.swf` is the cleaned NASA Ames iPSC/860 log (`NASA-iPSC-1993-3.1-cln.swf`), included unmodified. Provenance, the required citation and download instructions are in [`data/traces/README.md`](data/traces/README.md).

## Slurm in Docker

[`docker/`](docker/README.md) contains a single-container Slurm 21.08 configuration with the three partitions and a GPU GRES definition. It is used for interface checks only.

## Citation

Please cite the article and this software. The metadata are in [`CITATION.cff`](CITATION.cff).

## License

The code is released under the MIT License ([`LICENSE`](LICENSE)). The workload trace keeps the terms of the Parallel Workloads Archive.
