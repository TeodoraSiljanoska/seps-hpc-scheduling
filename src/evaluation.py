"""
Evaluation metrics and visualization for HPC scheduling experiments.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List

from .data_generator import TOTAL_CPU_CORES, TOTAL_GPUS

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
})


def compute_scheduling_metrics(result_df: pd.DataFrame,
                                label: str = "") -> Dict:
    """Compute standard HPC scheduling quality metrics plus overrun stats."""
    if result_df.empty:
        return {"label": label}

    wait = result_df["wait_time"].values
    runtime = result_df["actual_runtime_s"].values
    slowdown = np.where(runtime > 0, (wait + runtime) / runtime, 1.0)
    makespan = result_df["end_time"].max() - result_df["submit_time"].min()

    core_hours_used = (result_df["requested_cores"]
                       * result_df["actual_runtime_s"]).sum() / 3600
    total_core_hours = TOTAL_CPU_CORES * makespan / 3600

    gpu_hours_used = (result_df["requested_gpus"]
                      * result_df["actual_runtime_s"]).sum() / 3600
    total_gpu_hours = TOTAL_GPUS * makespan / 3600

    bf_count = (int(result_df["is_backfilled"].sum())
                if "is_backfilled" in result_df.columns else 0)
    ov_count = (int(result_df["reservation_overrun"].sum())
                if "reservation_overrun" in result_df.columns else 0)
    ov_rate = float(100.0 * ov_count / max(1, bf_count)) if bf_count > 0 else 0.0
    mean_slip = (
        float(result_df.loc[result_df["reservation_overrun"], "overrun_slip_s"].mean())
        if ("reservation_overrun" in result_df.columns
            and result_df["reservation_overrun"].any())
        else 0.0
    )

    return {
        "label": label,
        "num_jobs": len(result_df),
        "avg_wait_time_s": float(np.mean(wait)),
        "median_wait_time_s": float(np.median(wait)),
        "p95_wait_time_s": float(np.percentile(wait, 95)),
        "max_wait_time_s": float(np.max(wait)),
        "avg_slowdown": float(np.mean(slowdown)),
        "median_slowdown": float(np.median(slowdown)),
        "makespan_h": makespan / 3600,
        "cpu_utilization": core_hours_used / total_core_hours
                           if total_core_hours > 0 else 0,
        "gpu_utilization": gpu_hours_used / total_gpu_hours
                           if total_gpu_hours > 0 else 0,
        "mean_network_contention": compute_mean_network_contention(result_df),
        "mpi_communication_pressure": compute_mean_network_contention(result_df),
        "backfilled_jobs": bf_count,
        "overrun_jobs": ov_count,
        "overrun_rate_pct": ov_rate,
        "mean_overrun_slip_s": mean_slip,
    }


def compute_mean_network_contention(result_df: pd.DataFrame) -> float:
    if result_df.empty:
        return 0.0
    jobs = result_df.to_dict("records")
    events = []
    for j in jobs:
        events.append(j["start_time"])
        events.append(j["end_time"])
    t0 = float(result_df["submit_time"].min())
    t1 = float(result_df["end_time"].max())
    if t1 <= t0:
        return 0.0
    times = sorted(set([t0, t1] + events))
    integral = 0.0
    for i in range(len(times) - 1):
        ta, tb = times[i], times[i + 1]
        if tb <= ta:
            continue
        mid = (ta + tb) / 2.0
        c = sum(
            float(jj["requested_cores"]) * float(jj.get("mpi_network_weight", 0.5))
            for jj in jobs
            if jj["start_time"] <= mid < jj["end_time"]
        )
        integral += (tb - ta) * (c / TOTAL_CPU_CORES)
    return float(integral / (t1 - t0))


def comparison_table(metrics_list: List[Dict]) -> pd.DataFrame:
    df = pd.DataFrame(metrics_list)
    df = df.set_index("label")
    display_cols = [
        "num_jobs", "avg_wait_time_s", "median_wait_time_s",
        "p95_wait_time_s", "avg_slowdown", "makespan_h",
        "cpu_utilization", "gpu_utilization",
    ]
    return df[[c for c in display_cols if c in df.columns]]


def plot_wait_time_comparison(results: Dict[str, pd.DataFrame],
                               filename: str = "wait_time_comparison.pdf"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    labels = list(results.keys())
    wait_data = [r["wait_time"].values / 3600 for r in results.values()]

    ax = axes[0]
    bp = ax.boxplot(wait_data, tick_labels=labels, patch_artist=True, showfliers=False)
    colors = ["#4C72B0", "#DD8452", "#55A868"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_ylabel("Wait Time (hours)")
    ax.set_title("Job Wait Time Distribution")
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    means = [np.mean(w) for w in wait_data]
    medians = [np.median(w) for w in wait_data]
    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w/2, means, w, label="Mean", color=colors, alpha=0.8)
    ax.bar(x + w/2, medians, w, label="Median", color=colors, alpha=0.5, hatch="//")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Wait Time (hours)")
    ax.set_title("Average vs Median Wait Time")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename)
    plt.close()


def plot_utilization_comparison(metrics_list: List[Dict],
                                 filename: str = "utilization_comparison.pdf"):
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = [m["label"] for m in metrics_list]
    cpu = [m["cpu_utilization"] * 100 for m in metrics_list]
    gpu = [m["gpu_utilization"] * 100 for m in metrics_list]

    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w/2, cpu, w, label="CPU Utilization", color="#4C72B0")
    ax.bar(x + w/2, gpu, w, label="GPU Utilization", color="#DD8452")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Utilization (%)")
    ax.set_title("Resource Utilization by Scheduler")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 100)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename)
    plt.close()


def plot_slowdown_cdf(results: Dict[str, pd.DataFrame],
                       filename: str = "slowdown_cdf.pdf"):
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["#4C72B0", "#DD8452", "#55A868"]

    for (label, df), color in zip(results.items(), colors):
        runtime = df["actual_runtime_s"].values
        wait = df["wait_time"].values
        slowdown = np.where(runtime > 0, (wait + runtime) / runtime, 1.0)
        sorted_sd = np.sort(slowdown)
        cdf = np.arange(1, len(sorted_sd) + 1) / len(sorted_sd)
        ax.plot(sorted_sd, cdf, label=label, color=color, linewidth=2)

    ax.set_xlabel("Bounded Slowdown")
    ax.set_ylabel("CDF")
    ax.set_title("Cumulative Distribution of Job Slowdown")
    ax.set_xlim(0.9, 20)
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename)
    plt.close()


def plot_training_history(history: Dict, model_name: str = "model",
                           filename: str = "training_loss.pdf"):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history["train_loss"], label="Train Loss", color="#4C72B0")
    ax.plot(history["val_loss"], label="Validation Loss", color="#DD8452")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title(f"{model_name} Training Convergence")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename)
    plt.close()


def plot_forecast_vs_actual(predictions: np.ndarray, ground_truth: np.ndarray,
                             feature_names: list = None,
                             filename: str = "forecast_vs_actual.pdf"):
    n_features = predictions.shape[-1]
    if feature_names is None:
        feature_names = [f"Feature {i}" for i in range(n_features)]

    n_samples = min(200, len(predictions))
    fig, axes = plt.subplots(n_features, 1, figsize=(12, 3 * n_features), sharex=True)
    if n_features == 1:
        axes = [axes]

    for i, (ax, name) in enumerate(zip(axes, feature_names)):
        ax.plot(ground_truth[:n_samples, 0, i], label="Actual", color="#4C72B0", alpha=0.8)
        ax.plot(predictions[:n_samples, 0, i], label="Predicted", color="#DD8452", alpha=0.8, linestyle="--")
        ax.set_ylabel(name)
        ax.legend(loc="upper right")
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Sample Index")
    fig.suptitle("Forecasting: Predicted vs Actual System Metrics", y=1.01)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename)
    plt.close()


def plot_category_wait_time(results: Dict[str, pd.DataFrame],
                             filename: str = "category_wait_time.pdf"):
    fig, ax = plt.subplots(figsize=(10, 5))
    dfs = []
    for label, df in results.items():
        tmp = df[["job_category", "wait_time"]].copy()
        tmp["scheduler"] = label
        tmp["wait_time_h"] = tmp["wait_time"] / 3600
        dfs.append(tmp)
    combined = pd.concat(dfs)

    sns.barplot(data=combined, x="job_category", y="wait_time_h",
                hue="scheduler", ax=ax, palette=["#4C72B0", "#DD8452", "#55A868"])
    ax.set_xlabel("Job Category")
    ax.set_ylabel("Mean Wait Time (hours)")
    ax.set_title("Wait Time by Job Category and Scheduler")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename)
    plt.close()
