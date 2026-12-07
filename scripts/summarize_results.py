"""Print Table 2 of the paper and the paired statistics from an experiment summary JSON.

Usage:  python scripts/summarize_results.py [path/to/experiment_summary_<tag>.json]
        (default: results/experiment_summary_temporal_split.json)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

default = Path(__file__).resolve().parents[1] / "results" / "experiment_summary_temporal_split.json"
path = Path(sys.argv[1]) if len(sys.argv) > 1 else default
d = json.loads(path.read_text(encoding="utf-8"))
agg, ps = d["aggregated"], d["primary_seed"]
S = ["fcfs", "backfill", "seps"]


def ms(sk, key, scale=1.0, nd=3):
    a = agg[sk][key]
    return f"{a['mean'] * scale:.{nd}f}±{a['std'] * scale:.{nd}f}"


def rel(key):
    b, s = agg["backfill"][key]["mean"], agg["seps"][key]["mean"]
    return f"{(s - b) / b * 100:+.1f}%"


def pp(key, scale=100):
    b, s = agg["backfill"][key]["mean"], agg["seps"][key]["mean"]
    return f"{(s - b) * scale:+.2f} pp"


rows = [
    ("Average waiting time (h)", [ms(k, "avg_wait_time_s", 1 / 3600) for k in S], rel("avg_wait_time_s")),
    ("Median waiting time (h)", [ms(k, "median_wait_time_s", 1 / 3600) for k in S], rel("median_wait_time_s")),
    ("95th percentile of waiting time (h)", [ms(k, "p95_wait_time_s", 1 / 3600, 2) for k in S], rel("p95_wait_time_s")),
    ("Average bounded slowdown", [ms(k, "avg_slowdown", 1, 2) for k in S], rel("avg_slowdown")),
    ("Median bounded slowdown (primary seed)", [f"{ps[k]['median_slowdown']:.2f}" for k in S],
     f"{(ps['seps']['median_slowdown'] / ps['backfill']['median_slowdown'] - 1) * 100:+.1f}%"),
    ("CPU utilization (%)", [ms(k, "cpu_utilization", 100, 2) for k in S], pp("cpu_utilization")),
    ("GPU utilization (%)", [ms(k, "gpu_utilization", 100, 2) for k in S], pp("gpu_utilization")),
    ("Total execution time / makespan (h)", [ms(k, "makespan_h", 1, 2) for k in S], rel("makespan_h")),
    ("MPI pressure index", [ms(k, "mean_network_contention", 1, 4) for k in S], rel("mean_network_contention")),
    ("Backfilled jobs", [ms(k, "backfilled_jobs", 1, 1) for k in S], rel("backfilled_jobs")),
    ("Reservation overruns (% of backfilled jobs)", [ms(k, "overrun_rate_pct", 1, 2) for k in S], pp("overrun_rate_pct", 1)),
    ("Mean overrun slip (s)", [ms(k, "mean_overrun_slip_s", 1, 1) for k in S], ""),
]
print(f"{path.name}  (tag {d.get('tag')}, {d.get('temporal_split')}, gpu_share {d.get('gpu_share_override')}, "
      f"{d['num_seeds']} seeds)\n")
print(f"{'Metric':<46}{'FCFS':>16}{'EASY BF':>16}{'SEPS':>16}{'SEPS vs BF':>12}")
for name, vals, delta in rows:
    print(f"{name:<46}{vals[0]:>16}{vals[1]:>16}{vals[2]:>16}{delta:>12}")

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
    base = ab["backfill_standard"]["avg_wait_time_s"]
    print("\nAblation (primary seed): average waiting time (h), change vs EASY BF, average / median bounded slowdown")
    for k, label in [("backfill_standard", "EASY backfill"), ("rt_adjust_only", "RT-Adjust only"),
                     ("transe_rt_no_telemetry", "TransE + RT (no telemetry)"), ("onehot_rt_lstm", "OneHot + RT + LSTM"),
                     ("seps_transformer", "SEPS (TransE + RT + Transformer)"), ("seps_lstm", "SEPS (TransE + RT + LSTM)"),
                     ("transe_rt_persistence", "TransE + RT + Persistence")]:
        a = ab.get(k)
        if a:
            print(f"  {label:<34}{a['avg_wait_time_s'] / 3600:8.3f}{(a['avg_wait_time_s'] / base - 1) * 100:+8.2f}%"
                  f"{a['avg_slowdown']:9.2f}{a.get('median_slowdown', float('nan')):8.2f}")

fc = d.get("forecasting", {})
if fc.get("lstm_mae_per_seed"):
    # Channel order of src/main.py: cpu, gpu, memory utilisation (normalised), power (kW), temperature (°C)
    channels = ["CPU utilization", "GPU utilization", "Memory utilization", "Power (kW)", "Temperature (°C)"]
    lstm = np.array(fc["lstm_mae_per_seed"], dtype=float)
    tran = np.array(fc["transformer_mae_per_seed"], dtype=float)
    print("\nHeld-out forecast MAE per channel, mean±std over seeds (LSTM vs Transformer):")
    for i, ch in enumerate(channels[:lstm.shape[1]]):
        print(f"  {ch:<22}{lstm[:, i].mean():.3f}±{lstm[:, i].std():.3f}   {tran[:, i].mean():.3f}±{tran[:, i].std():.3f}"
              f"   Transformer lower in {(tran[:, i] < lstm[:, i]).sum()}/{len(lstm)} seeds")
