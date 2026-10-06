"""
SEPS experiment runner: optional PWA/SWF trace, multi-seed evaluation,
LSTM forecast profile wired into SEPS backfill scoring, network contention.
"""
from __future__ import annotations

import sys, json, time, argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_generator import generate_workload, generate_system_metrics
from src.pwa_swf import load_pwa_swf
from src.time_series_model import (
    LSTMForecaster, TransformerForecaster,
    prepare_data, train_model, evaluate_model,
)
from src.semantic_enrichment import (
    HPCKnowledgeGraph, train_transe, SemanticEncoder,
)
from src.scheduler import (
    fcfs_schedule, backfill_schedule, seps_schedule, seps_no_semantic,
)
from src.evaluation import (
    compute_scheduling_metrics,
    plot_wait_time_comparison, plot_utilization_comparison,
    plot_slowdown_cdf, plot_training_history,
    plot_forecast_vs_actual, plot_category_wait_time, RESULTS_DIR,
)
from src.torch_device import get_training_device

# 24 seeds for paired multi-seed statistics.
DEFAULT_SEEDS_24 = [
    42, 123, 256, 789, 1024, 1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049,
    1051, 1061, 1063, 1069, 1087, 1091, 1093, 1097, 1103, 1109, 1117,
]
DEFAULT_SEEDS_QUICK = [42, 123, 256, 789, 1024]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PWA_SWF = PROJECT_ROOT / "data" / "traces" / "pwa_default.swf"


def resolve_swf_path(cli_swf: str | None, use_default_file: bool) -> str | None:
    if cli_swf:
        return cli_swf
    if use_default_file and DEFAULT_PWA_SWF.is_file():
        return str(DEFAULT_PWA_SWF)
    return None


def compute_runtime_factors(workload: pd.DataFrame) -> dict:
    workload = workload.copy()
    workload["ratio"] = workload["actual_runtime_s"] / workload["requested_time_s"]
    return workload.groupby("job_category")["ratio"].mean().to_dict()


def build_forecast_profile(lstm_eval: dict) -> dict:
    """Aggregate LSTM test predictions (1st horizon step) for SEPS scoring."""
    pred = lstm_eval["predictions"]
    if pred.size == 0:
        return {}
    step0 = pred[:, 0, :]
    m = step0.mean(axis=0)
    return {
        "cpu_util": float(np.clip(m[0], 0.0, 1.0)),
        "gpu_util": float(np.clip(m[1], 0.0, 1.0)),
        "power_kw": float(max(0.0, m[3])),
        "temperature_c": float(m[4]),
    }


def run_single_seed(
    workload: pd.DataFrame,
    seed: int,
    run_ablation: bool = False,
    verbose: bool = True,
):
    device = get_training_device()
    if verbose:
        print(f"\n--- Seed {seed} ---", flush=True)
        print(f"  Training device (LSTM/Transformer): {device}", flush=True)

    metrics = generate_system_metrics(workload, seed=seed + 100)

    kg = HPCKnowledgeGraph()
    kg.build_from_workload(workload)
    transe = train_transe(kg, embedding_dim=32, epochs=200, seed=seed)
    encoder = SemanticEncoder(kg, transe)
    sem_embeddings = encoder.encode_workload(workload)

    rt_factors = compute_runtime_factors(workload)
    if verbose:
        print(f"  Runtime factors (sample): "
              f"{ {k: round(v, 3) for k, v in list(rt_factors.items())[:4]} }",
              flush=True)

    feature_cols = ["cpu_utilization", "gpu_utilization",
                    "memory_utilization", "power_kw", "temperature_c"]
    train_dl, val_dl, test_dl, mu, sigma = prepare_data(
        metrics, feature_cols, 24, 6)

    lstm = LSTMForecaster(input_dim=5, hidden_dim=128, num_layers=2,
                          output_dim=5, horizon=6)
    t0 = time.time()
    lstm_hist = train_model(lstm, train_dl, val_dl, epochs=50, device=device)
    lstm_time = time.time() - t0
    lstm_eval = evaluate_model(lstm, test_dl, mu, sigma, device)

    transformer = TransformerForecaster(input_dim=5, d_model=64, nhead=4,
                                        num_layers=3, output_dim=5, horizon=6)
    t0 = time.time()
    tf_hist = train_model(transformer, train_dl, val_dl, epochs=50, device=device)
    tf_time = time.time() - t0
    tf_eval = evaluate_model(transformer, test_dl, mu, sigma, device)

    forecast_profile = build_forecast_profile(lstm_eval)
    if verbose:
        print(f"  LSTM MAE (CPU): {lstm_eval['mae'][0]:.4f}, "
              f"forecast profile: {forecast_profile}", flush=True)

    t_sched = time.perf_counter()
    if verbose:
        print("  Scheduler: FCFS ...", flush=True)
    fcfs_r = fcfs_schedule(workload)
    if verbose:
        print(f"    FCFS finished in {time.perf_counter() - t_sched:.1f}s", flush=True)
    t_sched = time.perf_counter()
    if verbose:
        print("  Scheduler: Backfill ...", flush=True)
    bf_r = backfill_schedule(workload)
    if verbose:
        print(f"    Backfill finished in {time.perf_counter() - t_sched:.1f}s", flush=True)
    t_sched = time.perf_counter()
    if verbose:
        print("  Scheduler: SEPS (partitioned + GRES, semantic backfill) ...", flush=True)
    seps_r = seps_schedule(workload, sem_embeddings, rt_factors, forecast_profile)
    if verbose:
        print(f"    SEPS finished in {time.perf_counter() - t_sched:.1f}s", flush=True)

    fcfs_m = compute_scheduling_metrics(fcfs_r, "FCFS")
    bf_m = compute_scheduling_metrics(bf_r, "Backfill")
    seps_m = compute_scheduling_metrics(seps_r, "SEPS")

    if verbose:
        print(f"  FCFS wait: {fcfs_m['avg_wait_time_s']/3600:.1f}h, "
              f"Backfill: {bf_m['avg_wait_time_s']/3600:.1f}h, "
              f"SEPS: {seps_m['avg_wait_time_s']/3600:.1f}h", flush=True)
        print(f"  Network contention (mean): FCFS={fcfs_m.get('mean_network_contention',0):.4f}, "
              f"BF={bf_m.get('mean_network_contention',0):.4f}, "
              f"SEPS={seps_m.get('mean_network_contention',0):.4f}", flush=True)

    result = {
        "seed": seed,
        "training_device": device,
        "fcfs": fcfs_m, "backfill": bf_m, "seps": seps_m,
        "runtime_factors": rt_factors,
        "forecast_profile": forecast_profile,
        "lstm_mae": lstm_eval["mae"].tolist(),
        "transformer_mae": tf_eval["mae"].tolist(),
        "lstm_time": lstm_time, "transformer_time": tf_time,
        "kg_entities": kg.num_entities, "kg_triples": len(kg.triples),
    }

    if run_ablation:
        abl_r = seps_no_semantic(workload, sem_embeddings, rt_factors)
        result["ablation_no_semantic"] = compute_scheduling_metrics(
            abl_r, "RT-Adjust-Only")
        # Same policy stack as SEPS but complementarity uses 7-dim one-hot (no TransE).
        oh_r = seps_schedule(
            workload, sem_embeddings, rt_factors, forecast_profile,
            embedding_mode="onehot",
        )
        result["ablation_onehot"] = compute_scheduling_metrics(
            oh_r, "OneHot+RT+Forecast-shape")

    artifacts = (workload, metrics, lstm_hist, tf_hist,
                 lstm_eval, tf_eval, fcfs_r, bf_r, seps_r)
    return result, artifacts


# Map legacy small-processor SWF traces onto the simulated micro-exascale capacity; otherwise
# mean wait ≈ 0 and scheduler comparison collapses (disclose both factors in §4.1).
DEFAULT_SWF_SUBMIT_TIME_SCALE = 0.025
DEFAULT_SWF_PROCESSOR_DEMAND_SCALE = 56.0


def run_experiment(
    num_jobs=3000,
    seeds=None,
    swf_path=None,
    swf_submit_time_scale=None,
    swf_processor_demand_scale=None,
):
    if seeds is None:
        seeds = list(DEFAULT_SEEDS_24)

    print("=" * 60, flush=True)
    print(f"SEPS Experiment — jobs × {len(seeds)} seeds", flush=True)
    st_scale = swf_submit_time_scale
    pd_scale = swf_processor_demand_scale
    if swf_path:
        if st_scale is None:
            st_scale = DEFAULT_SWF_SUBMIT_TIME_SCALE
        if pd_scale is None:
            pd_scale = DEFAULT_SWF_PROCESSOR_DEMAND_SCALE
        print(f"  Workload: PWA/SWF trace: {swf_path}", flush=True)
        print(
            f"  SWF submit-time scale: {st_scale} (1.0 = raw trace; <1 compresses arrivals)",
            flush=True,
        )
        print(
            f"  SWF processor demand scale: {pd_scale} (1.0 = raw counts; >1 maps to larger model)",
            flush=True,
        )
    else:
        st_scale = 1.0
        pd_scale = 1.0
        print(f"  Workload: synthetic ({num_jobs} jobs)", flush=True)
        if DEFAULT_PWA_SWF.is_file():
            print(
                f"  Note: place a trace at {DEFAULT_PWA_SWF} or pass --swf to use PWA data.",
                flush=True,
            )
    print("=" * 60, flush=True)

    all_results = []
    primary_art = None

    for i, seed in enumerate(seeds):
        if swf_path:
            wl = load_pwa_swf(
                swf_path,
                max_jobs=num_jobs,
                seed=seed,
                submit_time_scale=st_scale,
                processor_demand_scale=pd_scale,
            )
        else:
            wl = generate_workload(num_jobs=num_jobs, seed=seed)
        res, art = run_single_seed(
            wl, seed, run_ablation=(i == 0), verbose=True)
        all_results.append(res)
        if i == 0:
            primary_art = art

    sched_keys = ["fcfs", "backfill", "seps"]
    met_keys = ["avg_wait_time_s", "median_wait_time_s", "avg_slowdown",
                "cpu_utilization", "gpu_utilization", "makespan_h",
                "mean_network_contention"]

    agg = {}
    for sk in sched_keys:
        agg[sk] = {}
        for mk in met_keys:
            vals = [r[sk][mk] for r in all_results if mk in r[sk]]
            if vals:
                agg[sk][mk] = {"mean": float(np.mean(vals)),
                               "std": float(np.std(vals))}

    print("\n" + "=" * 60, flush=True)
    print("AGGREGATED RESULTS (mean ± std)", flush=True)
    print("=" * 60, flush=True)
    for mk in met_keys:
        print(f"\n{mk}:", flush=True)
        for sk in sched_keys:
            if mk not in agg[sk]:
                continue
            m, s = agg[sk][mk]["mean"], agg[sk][mk]["std"]
            if "time" in mk and mk != "mean_network_contention":
                print(f"  {sk:>10s}: {m/3600:8.1f}h  (±{s/3600:.1f}h)", flush=True)
            elif "util" in mk:
                print(f"  {sk:>10s}: {m*100:8.1f}%  (±{s*100:.1f}%)", flush=True)
            elif mk == "mean_network_contention":
                print(f"  {sk:>10s}: {m:8.4f}  (±{s:.4f})", flush=True)
            else:
                print(f"  {sk:>10s}: {m:8.2f}  (±{s:.2f})", flush=True)

    bf_w = agg["backfill"]["avg_wait_time_s"]["mean"]
    seps_w = agg["seps"]["avg_wait_time_s"]["mean"]
    if bf_w > 1e-6:
        wait_imp = (bf_w - seps_w) / bf_w * 100
    else:
        wait_imp = 0.0
        print(
            "\nNote: mean backfill wait ~0 (under-subscribed trace or very light load); "
            "percent improvement vs backfill is undefined — use a denser PWA trace or "
            "synthetic generator for queueing-heavy evaluation.",
            flush=True,
        )
    bf_net = agg["backfill"]["mean_network_contention"]["mean"]
    seps_net = agg["seps"]["mean_network_contention"]["mean"]
    net_imp = (bf_net - seps_net) / max(bf_net, 1e-9) * 100

    print(f"\nSEPS vs Backfill — avg wait reduction: {wait_imp:.1f}%", flush=True)
    print(f"SEPS vs Backfill — network contention reduction: {net_imp:.1f}%", flush=True)

    (wl, met, lh, th, le, te, fcfs_r, bf_r, seps_r) = primary_art
    feature_cols = ["cpu_utilization", "gpu_utilization",
                    "memory_utilization", "power_kw", "temperature_c"]
    plot_training_history(lh, "LSTM", "lstm_training.pdf")
    plot_training_history(th, "Transformer", "transformer_training.pdf")
    plot_forecast_vs_actual(te["predictions"], te["ground_truth"],
                            feature_cols, "forecast_vs_actual.pdf")
    rd = {"FCFS": fcfs_r, "Backfill": bf_r, "SEPS": seps_r}
    r0 = all_results[0]
    plot_wait_time_comparison(rd)
    plot_utilization_comparison([r0["fcfs"], r0["backfill"], r0["seps"]])
    plot_slowdown_cdf(rd)
    plot_category_wait_time(rd)
    wl.to_csv(RESULTS_DIR / "workload.csv", index=False)
    met.to_csv(RESULTS_DIR / "system_metrics.csv", index=False)

    summary = {
        "num_jobs": len(wl),
        "num_seeds": len(seeds),
        "seeds": seeds,
        "workload_source": "pwa_swf" if swf_path else "synthetic",
        "swf_path": swf_path,
        "swf_submit_time_scale": st_scale if swf_path else 1.0,
        "swf_processor_demand_scale": pd_scale if swf_path else 1.0,
        "training_device": all_results[0].get("training_device", "cpu"),
        "aggregated": agg,
        "improvements": {
            "wait_time_reduction_vs_backfill_pct": round(wait_imp, 2),
            "network_contention_reduction_vs_backfill_pct": round(net_imp, 2),
        },
        "primary_seed": {
            "fcfs": r0["fcfs"], "backfill": r0["backfill"], "seps": r0["seps"],
        },
        "ablation": {
            "backfill_standard": r0["backfill"],
            "rt_adjust_only": r0.get("ablation_no_semantic", {}),
            "onehot_rt_forecast": r0.get("ablation_onehot", {}),
            "seps_full": r0["seps"],
        },
        "runtime_factors": r0["runtime_factors"],
        "forecast_profile_example": r0.get("forecast_profile"),
        "forecasting": {
            "lstm_mae_per_seed": [r["lstm_mae"] for r in all_results],
            "transformer_mae_per_seed": [r["transformer_mae"]
                                         for r in all_results],
        },
        "per_seed": [
            {"seed": r["seed"],
             "fcfs_wait_h": r["fcfs"]["avg_wait_time_s"] / 3600,
             "backfill_wait_h": r["backfill"]["avg_wait_time_s"] / 3600,
             "seps_wait_h": r["seps"]["avg_wait_time_s"] / 3600,
             "fcfs_net": r["fcfs"].get("mean_network_contention"),
             "backfill_net": r["backfill"].get("mean_network_contention"),
             "seps_net": r["seps"].get("mean_network_contention")}
            for r in all_results
        ],
    }
    with open(RESULTS_DIR / "experiment_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nSaved to {RESULTS_DIR}", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="SEPS evaluation: default 24 seeds; use --quick for 5 seeds (dev).",
    )
    ap.add_argument("--jobs", type=int, default=3000)
    ap.add_argument("--swf", type=str, default=None,
                    help="Path to PWA Standard Workload Format (.swf) trace")
    ap.add_argument(
        "--use-default-trace",
        action="store_true",
        help=f"If {DEFAULT_PWA_SWF.name} exists (run scripts/fetch_pwa_trace.sh), use it.",
    )
    ap.add_argument(
        "--quick",
        action="store_true",
        help="Only 5 seeds (fast iteration; not for the reported statistics).",
    )
    ap.add_argument(
        "--swf-submit-scale",
        type=float,
        default=None,
        metavar="S",
        help=(
            "SWF only: scale factor for (submit_time - first_submit); "
            f"<1 compresses the submission timeline (default when using SWF: "
            f"{DEFAULT_SWF_SUBMIT_TIME_SCALE}). Use 1.0 for raw calendar spacing."
        ),
    )
    ap.add_argument(
        "--swf-processor-scale",
        type=float,
        default=None,
        metavar="P",
        help=(
            "SWF only: multiply processor counts from the trace before scheduling "
            f"(default when using SWF: {DEFAULT_SWF_PROCESSOR_DEMAND_SCALE}). "
            "Use 1.0 for raw widths."
        ),
    )
    args = ap.parse_args()
    swf = resolve_swf_path(args.swf, args.use_default_trace)
    seeds = DEFAULT_SEEDS_QUICK if args.quick else DEFAULT_SEEDS_24
    run_experiment(
        num_jobs=args.jobs,
        seeds=seeds,
        swf_path=swf,
        swf_submit_time_scale=args.swf_submit_scale,
        swf_processor_demand_scale=args.swf_processor_scale,
    )
