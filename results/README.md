# Results (version 1.1.0)

All runs use a strict chronological split of the NASA Ames iPSC/860 trace: the runtime factors f_c, the knowledge graph,
TransE, the normalization statistics and the forecasters are fitted on `jobs[0:3000]`, and the schedulers are evaluated
on `jobs[3000:6000]`.

## Runs reported in the revised article (Apple MPS backend)

| File | Content |
|------|---------|
| `experiment_summary_temporal_split.json` | main experiment, 24 seeds: aggregated and per-seed metrics, 7-way ablation (primary seed 42), forecast MAE per seed |
| `experiment_summary.json` | same file as `experiment_summary_temporal_split.json`; read by `generate_figures.py` |
| `run_temporal_split_24seeds.log` | console log of the main experiment (local path shortened) |
| `experiment_summary_gpu_stress.json`, `run_gpu_stress_5seeds.log` | GPU stress test (`--gpu-share 0.45`, 5 seeds) |
| `workload.csv`, `system_metrics.csv` | mapped evaluation workload and synthetic telemetry of the primary seed |
| `*.pdf` | diagnostic plots written by `src/main.py` |
| `figures/*.png` | figures from `python generate_figures.py` |

The results of version 1.0.0 (evaluation on the same 3,000 jobs that were used for calibration) are archived in the
v1.0.0 release, [10.5281/zenodo.23186340](https://doi.org/10.5281/zenodo.23186340).
