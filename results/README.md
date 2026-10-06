# Results

Two runs of the same code, trace and seeds are kept here.

## `paper_run/`: the run reported in the paper

- `run_final_24seeds.log` is the console log of the 24-seed run on macOS (Apple MPS backend). Table 2 and the statistics in the paper come from this run. Only the local path in the log was shortened.
- `figures/` holds the figures in the paper, generated from that run with `generate_figures.py`.
- That run's `experiment_summary.json` was not preserved. The reproduction run below provides the full per-seed outputs.

## Reproduction run (this folder)

`python -m src.main --jobs 3000 --use-default-trace` was re-run with the published code on Windows 10, Python 3.12.10 and CPU-only PyTorch 2.5.1 (`requirements-lock.txt`).

| File | Content |
|------|---------|
| `run_reproduction_24seeds.log` | console log |
| `experiment_summary.json` | aggregated and per-seed metrics, ablation, forecast MAE per seed |
| `workload.csv`, `system_metrics.csv` | mapped 3,000-job workload and synthetic telemetry of the primary seed |
| `*.pdf` | diagnostic plots written by `src/main.py` |
| `figures/*.png` | figures from `python generate_figures.py` |
| `summary.txt` | output of `python scripts/summarize_results.py` |

## Agreement between the two runs

- **Scheduling metrics.** FCFS and EASY backfill are identical in both runs. All SEPS metrics agree within one standard deviation, and the ablation is identical. The side-by-side table is in the main [README](../README.md#results).
- **Forecast MAE.** The Transformer reproduces. The LSTM error is much lower on CPU than in the MPS paper run (CPU utilization 0.068 vs 0.280), so the LSTM forecast errors reported in the paper depend on the PyTorch backend.
