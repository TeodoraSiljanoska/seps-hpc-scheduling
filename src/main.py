"""
SEPS experiment runner: strict temporal train/eval split (zero leakage),
multi-seed evaluation, causal forecast profiles (LSTM, Transformer, Persistence),
expanded 6-way ablation, and configurable GPU contention stress testing.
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
    prepare_data, train_model, evaluate_model, build_causal_forecast_series,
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

DEFAULT_SEEDS_24 = [
    42, 123, 256, 789, 1024, 1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049,
    1051, 1061, 1063, 1069, 1087, 1091, 1093, 1097, 1103, 1109, 1117,
]
DEFAULT_SEEDS_QUICK = [42, 123, 256, 789, 1024]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PWA_SWF = PROJECT_ROOT / "data" / "traces" / "pwa_default.swf"

DEFAULT_SWF_SUBMIT_TIME_SCALE = 0.025
DEFAULT_SWF_PROCESSOR_DEMAND_SCALE = 56.0


def resolve_swf_path(cli_swf: str | None, use_default_file: bool) -> str | None:
    if cli_swf:
        return cli_swf
    if use_default_file and DEFAULT_PWA_SWF.is_file():
        return str(DEFAULT_PWA_SWF)
    return None


def compute_runtime_factors(train_workload: pd.DataFrame) -> dict:
    df = train_workload.copy()
    df["ratio"] = df["actual_runtime_s"] / df["requested_time_s"]
    return df.groupby("job_category")["ratio"].mean().to_dict()


def run_single_seed(
    train_workload: pd.DataFrame,
    eval_workload: pd.DataFrame,
    seed: int,
    run_ablation: bool = False,
    verbose: bool = True,
):
    device = get_training_device()
    if verbose:
        print(f"\n--- Seed {seed} (device={device}) ---", flush=True)

    train_metrics = generate_system_metrics(train_workload, seed=seed + 100)
    eval_metrics = generate_system_metrics(eval_workload, seed=seed + 200)

    kg = HPCKnowledgeGraph()
    kg.build_from_workload(train_workload)
    transe = train_transe(kg, embedding_dim=32, epochs=200, seed=seed)
    encoder = SemanticEncoder(kg, transe)
    eval_sem_embeddings = encoder.encode_workload(eval_workload)

    rt_factors = compute_runtime_factors(train_workload)
    if verbose:
        print(f"  Out-of-sample f_c: "
              f"{ {k: round(v, 3) for k, v in rt_factors.items()} }", flush=True)

    feature_cols = ["cpu_utilization", "gpu_utilization",
                    "memory_utilization", "power_kw", "temperature_c"]
    train_dl, val_dl, test_dl, mu, sigma = prepare_data(
        train_metrics, feature_cols, 24, 6)

    torch.manual_seed(seed)
    lstm = LSTMForecaster(input_dim=5, hidden_dim=128, num_layers=2,
                          output_dim=5, horizon=6)
    t0 = time.time()
    lstm_hist = train_model(lstm, train_dl, val_dl, epochs=50, device=device)
    lstm_time = time.time() - t0
    lstm_eval = evaluate_model(lstm, test_dl, mu, sigma, device)

    torch.manual_seed(seed)
    transformer = TransformerForecaster(input_dim=5, d_model=64, nhead=4,
                                        num_layers=3, output_dim=5, horizon=6)
    t0 = time.time()
    tf_hist = train_model(transformer, train_dl, val_dl, epochs=50, device=device)
    tf_time = time.time() - t0
    tf_eval = evaluate_model(transformer, test_dl, mu, sigma, device)

    lstm_causal_fp = build_causal_forecast_series(
        eval_metrics, feature_cols, mode="lstm", model=lstm,
        mu=mu, sigma=sigma, window=24, device=device
    )

    if verbose:
        print(f"  Held-out MAE (CPU): LSTM={lstm_eval['mae'][0]:.4f}, "
              f"Transformer={tf_eval['mae'][0]:.4f}", flush=True)

    fcfs_r = fcfs_schedule(eval_workload)
    bf_r = backfill_schedule(eval_workload)
    seps_r = seps_schedule(eval_workload, eval_sem_embeddings, rt_factors, lstm_causal_fp)

    fcfs_m = compute_scheduling_metrics(fcfs_r, "FCFS")
    bf_m = compute_scheduling_metrics(bf_r, "Backfill")
    seps_m = compute_scheduling_metrics(seps_r, "SEPS")

    if verbose:
        print(f"  Wait (h): FCFS={fcfs_m['avg_wait_time_s']/3600:.3f}, "
              f"EASY-BF={bf_m['avg_wait_time_s']/3600:.3f}, "
              f"SEPS={seps_m['avg_wait_time_s']/3600:.3f} | "
              f"Overruns: {seps_m['overrun_jobs']}/{seps_m['backfilled_jobs']} "
              f"({seps_m['overrun_rate_pct']:.1f}%, mean slip {seps_m['mean_overrun_slip_s']:.1f}s)",
              flush=True)

    result = {
        "seed": seed,
        "training_device": device,
        "fcfs": fcfs_m, "backfill": bf_m, "seps": seps_m,
        "runtime_factors": rt_factors,
        "lstm_mae": lstm_eval["mae"].tolist(),
        "transformer_mae": tf_eval["mae"].tolist(),
        "lstm_time": lstm_time, "transformer_time": tf_time,
        "kg_entities": kg.num_entities, "kg_triples": len(kg.triples),
    }

    if run_ablation:
        abl_rt = seps_no_semantic(eval_workload, eval_sem_embeddings, rt_factors)
        result["ablation_rt_only"] = compute_scheduling_metrics(abl_rt, "RT-Adjust-Only")

        abl_oh = seps_schedule(
            eval_workload, eval_sem_embeddings, rt_factors, lstm_causal_fp,
            embedding_mode="onehot",
        )
        result["ablation_onehot"] = compute_scheduling_metrics(abl_oh, "OneHot+RT+LSTM")

        abl_no_tel = seps_schedule(
            eval_workload, eval_sem_embeddings, rt_factors, forecast_profile=None,
            embedding_mode="transe",
        )
        result["ablation_transe_rt_no_telemetry"] = compute_scheduling_metrics(
            abl_no_tel, "TransE+RT (No Telemetry)"
        )

        pers_fp = build_causal_forecast_series(
            eval_metrics, feature_cols, mode="persistence"
        )
        abl_pers = seps_schedule(
            eval_workload, eval_sem_embeddings, rt_factors, pers_fp,
            embedding_mode="transe",
        )
        result["ablation_transe_rt_persistence"] = compute_scheduling_metrics(
            abl_pers, "TransE+RT+Persistence"
        )

        tf_causal_fp = build_causal_forecast_series(
            eval_metrics, feature_cols, mode="transformer", model=transformer,
            mu=mu, sigma=sigma, window=24, device=device
        )
        abl_tf = seps_schedule(
            eval_workload, eval_sem_embeddings, rt_factors, tf_causal_fp,
            embedding_mode="transe",
        )
        result["ablation_transe_rt_transformer"] = compute_scheduling_metrics(
            abl_tf, "TransE+RT+Transformer"
        )

    artifacts = (eval_workload, eval_metrics, lstm_hist, tf_hist,
                 lstm_eval, tf_eval, fcfs_r, bf_r, seps_r)
    return result, artifacts


def run_experiment(
    num_jobs=3000,
    seeds=None,
    swf_path=None,
    swf_submit_time_scale=None,
    swf_processor_demand_scale=None,
    gpu_share_override=None,
    output_tag="temporal_split",
):
    if seeds is None:
        seeds = list(DEFAULT_SEEDS_24)

    st_scale = swf_submit_time_scale if swf_path else 1.0
    pd_scale = swf_processor_demand_scale if swf_path else 1.0
    if swf_path:
        if st_scale is None:
            st_scale = DEFAULT_SWF_SUBMIT_TIME_SCALE
        if pd_scale is None:
            pd_scale = DEFAULT_SWF_PROCESSOR_DEMAND_SCALE

    print("=" * 65, flush=True)
    print(f"SEPS Experiment [{output_tag}] — {num_jobs} train + {num_jobs} eval jobs x {len(seeds)} seeds", flush=True)
    if gpu_share_override is not None:
        print(f"  High-GPU Stress Mode: gpu_share_override={gpu_share_override}", flush=True)
    print("=" * 65, flush=True)

    all_results = []
    primary_art = None

    for i, seed in enumerate(seeds):
        if swf_path:
            train_wl = load_pwa_swf(
                swf_path,
                max_jobs=num_jobs,
                start_job_offset=0,
                seed=seed,
                submit_time_scale=st_scale,
                processor_demand_scale=pd_scale,
                gpu_share_override=gpu_share_override,
            )
            eval_wl = load_pwa_swf(
                swf_path,
                max_jobs=num_jobs,
                start_job_offset=num_jobs,
                seed=seed,
                submit_time_scale=st_scale,
                processor_demand_scale=pd_scale,
                gpu_share_override=gpu_share_override,
            )
        else:
            train_wl = generate_workload(num_jobs=num_jobs, seed=seed)
            eval_wl = generate_workload(num_jobs=num_jobs, seed=seed + 5000)

        res, art = run_single_seed(
            train_wl, eval_wl, seed, run_ablation=(i == 0), verbose=True
        )
        all_results.append(res)
        if i == 0:
            primary_art = art

    sched_keys = ["fcfs", "backfill", "seps"]
    met_keys = [
        "avg_wait_time_s", "median_wait_time_s", "p95_wait_time_s",
        "avg_slowdown", "cpu_utilization", "gpu_utilization", "makespan_h",
        "mean_network_contention", "backfilled_jobs", "overrun_jobs",
        "overrun_rate_pct", "mean_overrun_slip_s",
    ]

    agg = {}
    for sk in sched_keys:
        agg[sk] = {}
        for mk in met_keys:
            vals = [r[sk][mk] for r in all_results if mk in r[sk]]
            if vals:
                agg[sk][mk] = {"mean": float(np.mean(vals)),
                               "std": float(np.std(vals))}

    bf_w = agg["backfill"]["avg_wait_time_s"]["mean"]
    seps_w = agg["seps"]["avg_wait_time_s"]["mean"]
    wait_imp = (bf_w - seps_w) / max(bf_w, 1e-6) * 100

    bf_sd = agg["backfill"]["avg_slowdown"]["mean"]
    seps_sd = agg["seps"]["avg_slowdown"]["mean"]
    sd_imp = (bf_sd - seps_sd) / max(bf_sd, 1e-6) * 100

    print("\n" + "=" * 65, flush=True)
    print(f"SUMMARY [{output_tag}]: Wait reduction = {wait_imp:.2f}%, Slowdown reduction = {sd_imp:.2f}%", flush=True)
    print("=" * 65, flush=True)


    r0 = all_results[0]
    summary = {
        "tag": output_tag,
        "temporal_split": f"train[0:{num_jobs}] -> eval[{num_jobs}:{2*num_jobs}]",
        "gpu_share_override": gpu_share_override,
        "num_jobs": num_jobs,
        "num_seeds": len(seeds),
        "seeds": seeds,
        "aggregated": agg,
        "improvements": {
            "wait_time_reduction_vs_backfill_pct": round(wait_imp, 2),
            "slowdown_reduction_vs_backfill_pct": round(sd_imp, 2),
        },
        "primary_seed": {
            "fcfs": r0["fcfs"], "backfill": r0["backfill"], "seps": r0["seps"],
        },
        "ablation": {
            "backfill_standard": r0["backfill"],
            "rt_adjust_only": r0.get("ablation_rt_only", {}),
            "onehot_rt_lstm": r0.get("ablation_onehot", {}),
            "transe_rt_no_telemetry": r0.get("ablation_transe_rt_no_telemetry", {}),
            "transe_rt_persistence": r0.get("ablation_transe_rt_persistence", {}),
            "seps_lstm": r0["seps"],
            "seps_transformer": r0.get("ablation_transe_rt_transformer", {}),
        },
        "runtime_factors_train": r0["runtime_factors"],
        "forecasting": {
            "lstm_mae_per_seed": [r["lstm_mae"] for r in all_results],
            "transformer_mae_per_seed": [r["transformer_mae"] for r in all_results],
        },
        "per_seed": [
            {"seed": r["seed"],
             "fcfs_wait_h": r["fcfs"]["avg_wait_time_s"] / 3600,
             "backfill_wait_h": r["backfill"]["avg_wait_time_s"] / 3600,
             "seps_wait_h": r["seps"]["avg_wait_time_s"] / 3600,
             "backfill_sd": r["backfill"]["avg_slowdown"],
             "seps_sd": r["seps"]["avg_slowdown"],
             "overrun_rate_pct": r["seps"]["overrun_rate_pct"],
             "mean_overrun_slip_s": r["seps"]["mean_overrun_slip_s"]}
            for r in all_results
        ],
    }

    out_json = RESULTS_DIR / f"experiment_summary_{output_tag}.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"Saved summary to {out_json}", flush=True)

    if output_tag == "temporal_split":
        (wl, met, lh, th, le, te, fcfs_r, bf_r, seps_r) = primary_art
        feature_cols = ["cpu_utilization", "gpu_utilization",
                        "memory_utilization", "power_kw", "temperature_c"]
        plot_training_history(lh, "LSTM", "lstm_training.pdf")
        plot_training_history(th, "Transformer", "transformer_training.pdf")
        plot_forecast_vs_actual(te["predictions"], te["ground_truth"],
                                feature_cols, "forecast_vs_actual.pdf")
        rd = {"FCFS": fcfs_r, "Backfill": bf_r, "SEPS": seps_r}
        plot_wait_time_comparison(rd)
        plot_utilization_comparison([r0["fcfs"], r0["backfill"], r0["seps"]])
        plot_slowdown_cdf(rd)
        plot_category_wait_time(rd)
        wl.to_csv(RESULTS_DIR / "workload.csv", index=False)
        met.to_csv(RESULTS_DIR / "system_metrics.csv", index=False)
        with open(RESULTS_DIR / "experiment_summary.json", "w") as f:
            json.dump(summary, f, indent=2, default=str)

    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="SEPS Revision Evaluation")
    ap.add_argument("--jobs", type=int, default=3000)
    ap.add_argument("--swf", type=str, default=None)
    ap.add_argument("--use-default-trace", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--swf-submit-scale", type=float, default=None)
    ap.add_argument("--swf-processor-scale", type=float, default=None)
    ap.add_argument("--gpu-share", type=float, default=None)
    ap.add_argument("--output-tag", type=str, default="temporal_split")
    args = ap.parse_args()

    swf = resolve_swf_path(args.swf, args.use_default_trace)
    seeds = DEFAULT_SEEDS_QUICK if args.quick else DEFAULT_SEEDS_24
    run_experiment(
        num_jobs=args.jobs,
        seeds=seeds,
        swf_path=swf,
        swf_submit_time_scale=args.swf_submit_scale,
        swf_processor_demand_scale=args.swf_processor_scale,
        gpu_share_override=args.gpu_share,
        output_tag=args.output_tag,
    )
