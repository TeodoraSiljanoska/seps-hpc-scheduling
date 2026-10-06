"""Print Table 2 of the paper and the paired statistics from results/experiment_summary.json.

Usage:  python scripts/summarize_results.py [path/to/experiment_summary.json]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results" / "experiment_summary.json"
d = json.loads(path.read_text(encoding="utf-8"))
agg, ps = d["aggregated"], d["primary_seed"]
S = ["fcfs", "backfill", "seps"]


def ms(sk, key, scale=1.0, nd=3):
    a = agg[sk][key]
    return f"{a['mean'] * scale:.{nd}f}±{a['std'] * scale:.{nd}f}"


def rel(key):
    b, s = agg["backfill"][key]["mean"], agg["seps"][key]["mean"]
    return f"{(s - b) / b * 100:+.1f}%"


def pp(key):
    b, s = agg["backfill"][key]["mean"], agg["seps"][key]["mean"]
    return f"{(s - b) * 100:+.2f} pp"


rows = [
    ("Average waiting time (h)", [ms(k, "avg_wait_time_s", 1 / 3600) for k in S], rel("avg_wait_time_s")),
    ("Median waiting time (h)", [ms(k, "median_wait_time_s", 1 / 3600) for k in S], rel("median_wait_time_s")),
    ("95th percentile of waiting time (h), primary seed",
     [f"{ps[k]['p95_wait_time_s'] / 3600:.2f}" for k in S],
     f"{(ps['seps']['p95_wait_time_s'] - ps['backfill']['p95_wait_time_s']) / ps['backfill']['p95_wait_time_s'] * 100:+.1f}%"),
    ("Average bounded slowdown", [ms(k, "avg_slowdown", 1, 2) for k in S], rel("avg_slowdown")),
    ("CPU utilization (%)", [ms(k, "cpu_utilization", 100, 2) for k in S], pp("cpu_utilization")),
    ("GPU utilization (%)", [ms(k, "gpu_utilization", 100, 2) for k in S], pp("gpu_utilization")),
    ("Total execution time / makespan (h)", [ms(k, "makespan_h", 1, 2) for k in S], rel("makespan_h")),
    ("MPI pressure index", [ms(k, "mean_network_contention", 1, 4) for k in S], rel("mean_network_contention")),
]
print(f"{path}  ({d['num_jobs']} jobs, {d['num_seeds']} seeds, device: {d.get('training_device')})\n")
print(f"{'Metric':<52}{'FCFS':>16}{'EASY BF':>16}{'SEPS':>16}{'SEPS vs BF':>12}")
for name, vals, delta in rows:
    print(f"{name:<52}{vals[0]:>16}{vals[1]:>16}{vals[2]:>16}{delta:>12}")

diff = np.array([r["backfill_wait_h"] - r["seps_wait_h"] for r in d["per_seed"]])
n = len(diff)
t = stats.ttest_1samp(diff, 0.0)
ci = stats.t.interval(0.95, n - 1, loc=diff.mean(), scale=stats.sem(diff))
w = stats.wilcoxon(diff)
print(f"\nPer-seed wait-time reduction EASY BF - SEPS (h): mean {diff.mean():.3f}, "
      f"range {diff.min():.3f} to {diff.max():.3f}, SEPS better in {(diff > 0).sum()}/{n} seeds")
print(f"Paired t-test: t({n - 1}) = {t.statistic:.2f}, p = {t.pvalue:.2e}, 95% CI [{ci[0]:.3f}, {ci[1]:.3f}] h")
print(f"Wilcoxon signed-rank: W = {w.statistic:.0f}, p = {w.pvalue:.2e}")

ab = d.get("ablation", {})
if ab.get("rt_adjust_only"):
    print("\nAblation (primary seed): average waiting time (h) / bounded slowdown")
    for k, label in [("backfill_standard", "EASY backfill"), ("rt_adjust_only", "RT-Adjust only"),
                     ("onehot_rt_forecast", "OneHot + RT + LSTM"), ("seps_full", "SEPS (TransE + RT + LSTM)")]:
        if ab.get(k):
            print(f"  {label:<28}{ab[k]['avg_wait_time_s'] / 3600:8.3f}{ab[k]['avg_slowdown']:10.2f}")

fc = d.get("forecasting", {})
if fc.get("lstm_mae_per_seed"):
    # Channel order of src/main.py: cpu, gpu, memory utilisation (normalised), power (kW), temperature (°C)
    channels = ["CPU utilization", "GPU utilization", "Memory utilization", "Power (kW)", "Temperature (°C)"]
    lstm = np.array(fc["lstm_mae_per_seed"], dtype=float)
    tran = np.array(fc["transformer_mae_per_seed"], dtype=float)
    print("\nForecast MAE per channel, mean±std over seeds (LSTM vs Transformer):")
    for i, ch in enumerate(channels[:lstm.shape[1]]):
        print(f"  {ch:<22}{lstm[:, i].mean():.3f}±{lstm[:, i].std():.3f}   {tran[:, i].mean():.3f}±{tran[:, i].std():.3f}"
              f"   Transformer lower in {(tran[:, i] < lstm[:, i]).sum()}/{len(lstm)} seeds")
