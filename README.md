# SEPS: Semantically-Enriched Predictive Scheduler for heterogeneous HPC systems

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23186340.svg)](https://doi.org/10.5281/zenodo.23186340)

This repository contains the discrete-event simulator, the workload trace and the results for the article

> T. Siljanoska Taskovska and P. Mitrevski, *Semantically-Enriched Predictive Scheduling for Heterogeneous HPC Systems: Integrating Knowledge Graph Embeddings with Temporal Prediction* (submitted).

SEPS extends EASY backfilling with three components:

1. **Category-specific runtime adjustment.** A factor f_c = E[actual runtime / requested wall-time | category c] shortens the user-requested wall-time when a candidate is checked against the head-of-queue reservation.
2. **Knowledge-graph complementarity.** TransE embeddings (d = 32) of a job's category, partition and user profile are concatenated into a 96-dimensional vector. Candidates are ranked by (1 − cos θ)/2 against the mean embedding of the running jobs.
3. **Telemetry forecasting.** A two-layer LSTM predicts CPU/GPU/memory utilisation, power and temperature 6 steps (30 min) ahead from a 24-step window. A Transformer is trained under the same protocol as a reference. The forecast is used as a soft signal when ranking backfill candidates.

The EASY reservation of the head job is never violated. SEPS changes only which of the admissible candidates start first.

## Simulated cluster

| Partition   | Nodes | Cores per node | GPUs per node | Total CPU cores | Total GPUs |
|-------------|------:|---------------:|--------------:|----------------:|-----------:|
| Compute     |   128 |            128 |             0 |          16,384 |          0 |
| Accelerator |    24 |             64 |             8 |           1,536 |        192 |
| High memory |     4 |             64 |             0 |             256 |          0 |
| **Total**   | **156** |            – |             – |      **18,176** |    **192** |

Source: `CLUSTER_CONFIG` in `src/data_generator.py`.

- CPU cores are allocated from the pool of the job's partition.
- GPUs are accounted as one cluster-wide pool of 192 units, analogous to GRES:gpu.
- In the trace-driven experiments only accelerator-partition jobs request GPUs: at most 8 GPUs and 64 cores per job, i.e. one accelerator node.
- Resources are modelled per partition, not per node, so node-level fragmentation is not represented.

## Repository layout

```
src/
  data_generator.py       cluster topology, job categories, synthetic telemetry
  pwa_swf.py              SWF trace loader and semantic mapping
  semantic_enrichment.py  knowledge graph + TransE embeddings
  time_series_model.py    LSTM and Transformer forecasters
  scheduler.py            FCFS, EASY backfill, SEPS and ablation variants
  evaluation.py           metrics (waiting time, bounded slowdown, utilisation, MPI proxy)
  main.py                 multi-seed experiment driver
generate_figures.py       figures from results/experiment_summary.json
data/traces/              NASA Ames iPSC/860 trace (Parallel Workloads Archive)
results/                  reproduction run (this repository) and paper_run/ (run reported in the paper)
docker/                   optional single-container Slurm configuration
```

## Installation

Python 3.10 or newer:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements-lock.txt` pins the exact versions used for the reproduction run (Python 3.12.10, CPU-only PyTorch 2.5.1).

## Reproducing the results

```bash
python -m src.main --jobs 3000 --use-default-trace    # 24 seeds; writes results/
python generate_figures.py                            # PNG figures in results/figures/
```

The run uses the first 3,000 jobs of the trace. Submission times are compressed by 0.025 and processor requests are scaled by 56 (capped at 512 cores per job and at the partition capacity). Seeds: 42, 123, 256, 789, 1024, 1009, 1013, … (`DEFAULT_SEEDS_24` in `src/main.py`). The ablation runs on the first seed. The full run takes about 21 minutes on a 4-core laptop CPU.

Use `--quick` for a 5-seed development run. Use `--swf <file>` to run any other SWF trace; its semantic fields are synthesised in the same way.

## Results

All numbers are for 3,000 jobs and 24 seeds. FCFS and EASY backfill are deterministic, so they are identical in both runs. Only SEPS varies with the seed, through model training.

| Metric | FCFS | EASY BF | SEPS, paper run | SEPS, reproduction |
|---|---:|---:|---:|---:|
| Average waiting time (h) | 0.642 | 0.471 | 0.359 ± 0.009 | 0.358 ± 0.009 |
| Median waiting time (h) | 0.110 | 0.061 | 0.004 ± 0.001 | 0.004 ± 0.001 |
| 95th percentile of waiting time (h), primary seed | 2.03 | 1.92 | 1.82 | 1.82 |
| Average bounded slowdown | 41.45 | 20.08 | 14.79 ± 0.82 | 14.79 ± 1.02 |
| CPU utilization (%) | 51.67 | 42.29 | 42.81 ± 0.05 | 42.79 ± 0.08 |
| GPU utilization (%) | 4.27 | 3.50 | 3.5 | 3.54 ± 0.01 |
| Makespan (h) | 21.23 | 25.94 | 25.62 ± 0.03 | 25.63 ± 0.05 |
| MPI pressure index | 0.3013 | 0.2466 | 0.2496 ± 0.0003 | 0.2495 ± 0.0004 |
| Waiting-time reduction vs EASY BF | | | 23.9% | 24.1% |
| Paired t-test on per-seed reductions | | | t(23) = 58.48, 95% CI [0.108, 0.116] h | t(23) = 57.56, 95% CI [0.109, 0.118] h |
| Per-seed reduction (h), SEPS better in 24/24 seeds | | | 0.096 to 0.135 | 0.095 to 0.138 |

The ablation on the primary seed reproduces exactly:

| Configuration | Average waiting time (h) | Bounded slowdown |
|---|---:|---:|
| EASY backfill | 0.471 | 20.08 |
| RT-Adjust only | 0.436 | 21.65 |
| OneHot + RT + LSTM | 0.342 | 17.12 |
| SEPS (TransE + RT + LSTM) | 0.349 | 13.62 |

**Forecasting error depends on the PyTorch backend.** Normalised utilization MAE, mean ± std over 24 seeds:

| Channel | LSTM, paper run (MPS) | LSTM, reproduction (CPU) | Transformer, paper run (MPS) | Transformer, reproduction (CPU) |
|---|---:|---:|---:|---:|
| CPU | 0.280 ± 0.019 | 0.068 ± 0.025 | 0.068 ± 0.025 | 0.064 ± 0.026 |
| GPU | 0.213 ± 0.014 | 0.169 ± 0.019 | 0.124 ± 0.021 | 0.123 ± 0.023 |
| Memory | 0.119 ± 0.008 | 0.057 ± 0.015 | 0.051 ± 0.012 | 0.050 ± 0.012 |

- The Transformer reproduces across backends; the LSTM does not. The LSTM trained on Apple MPS has a much higher error, most likely because of backend-specific behaviour of `nn.LSTM`.
- On CPU, the LSTM is close to the Transformer on CPU and memory utilization; the Transformer remains better on GPU utilization in all 24 seeds.
- The scheduling metrics are essentially unaffected, because SEPS uses the forecast only as a soft ranking signal.

`python scripts/summarize_results.py` prints these numbers from `results/experiment_summary.json`.

## Workload trace

`data/traces/pwa_default.swf` is the cleaned NASA Ames iPSC/860 log (`NASA-iPSC-1993-3.1-cln.swf`), included unmodified. It is distributed under the terms of the Parallel Workloads Archive. Provenance, the required citation and download instructions are in [`data/traces/README.md`](data/traces/README.md).

## Slurm in Docker

[`docker/`](docker/README.md) contains a single-container Slurm 21.08 configuration with the three partitions and a GPU GRES definition. It is used for interface checks only; none of the reported numbers come from it.

## Citation

Please cite the article and this software. Version 1.0.0 is archived at Zenodo as
[10.5281/zenodo.23186340](https://doi.org/10.5281/zenodo.23186340). The concept DOI
[10.5281/zenodo.23186339](https://doi.org/10.5281/zenodo.23186339) always resolves to the latest version.
The metadata are in [`CITATION.cff`](CITATION.cff).

## License

The code is released under the MIT License ([`LICENSE`](LICENSE)). The workload trace keeps the terms of the Parallel Workloads Archive.
