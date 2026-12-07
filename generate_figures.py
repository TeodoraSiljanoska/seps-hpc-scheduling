"""
Generate publication-quality PNG figures from experimental results.
Supports the 7-way ablation study and leakage-free temporal split outputs.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = os.path.join(os.path.dirname(__file__), "results")
FIGS = os.path.join(RESULTS, "figures")
os.makedirs(FIGS, exist_ok=True)

with open(os.path.join(RESULTS, "experiment_summary.json")) as f:
    data = json.load(f)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 10,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
})

COLORS = {"FCFS": "#2166AC", "Backfill": "#B2182B", "SEPS": "#1B7837"}

def fig_wait_time():
    agg = data["aggregated"]
    labels = ["FCFS", "EASY Backfill", "SEPS"]
    keys = ["fcfs", "backfill", "seps"]
    means = [agg[k]["avg_wait_time_s"]["mean"] / 3600 for k in keys]
    stds = [agg[k]["avg_wait_time_s"]["std"] / 3600 for k in keys]
    cols = [COLORS["FCFS"], COLORS["Backfill"], COLORS["SEPS"]]

    fig, ax = plt.subplots(figsize=(5.5, 4))
    bars = ax.bar(labels, means, yerr=stds, capsize=6,
                  color=cols, alpha=0.85, edgecolor="black", linewidth=0.8)
    ax.set_ylabel("Average Wait Time (hours)")
    ax.set_title("(a) Average Wait Time Across Schedulers")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    pad = max(means) * 0.03
    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + s + pad,
                f"{m:.3f}±{s:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, max(means) * 1.25)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig_wait_time.png"))
    plt.close()

def fig_slowdown():
    agg = data["aggregated"]
    labels = ["FCFS", "EASY Backfill", "SEPS"]
    keys = ["fcfs", "backfill", "seps"]
    means = [agg[k]["avg_slowdown"]["mean"] for k in keys]
    stds = [agg[k]["avg_slowdown"]["std"] for k in keys]
    cols = [COLORS["FCFS"], COLORS["Backfill"], COLORS["SEPS"]]

    fig, ax = plt.subplots(figsize=(5.5, 4))
    bars = ax.bar(labels, means, yerr=stds, capsize=6,
                  color=cols, alpha=0.85, edgecolor="black", linewidth=0.8)
    ax.set_ylabel("Average Bounded Slowdown")
    ax.set_title("(b) Average Bounded Slowdown Across Schedulers")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    pad = max(means) * 0.03
    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + s + pad,
                f"{m:.2f}±{s:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, max(means) * 1.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig_slowdown.png"))
    plt.close()

def fig_per_seed():
    seeds = data["per_seed"]
    x = np.arange(len(seeds))
    w = 0.25

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x - w, [s["fcfs_wait_h"] for s in seeds], w,
           label="FCFS", color=COLORS["FCFS"], alpha=0.85, edgecolor="black", linewidth=0.5)
    ax.bar(x, [s["backfill_wait_h"] for s in seeds], w,
           label="EASY Backfill", color=COLORS["Backfill"], alpha=0.85, edgecolor="black", linewidth=0.5)
    ax.bar(x + w, [s["seps_wait_h"] for s in seeds], w,
           label="SEPS", color=COLORS["SEPS"], alpha=0.85, edgecolor="black", linewidth=0.5)

    ax.set_xlabel("Random Seed")
    ax.set_ylabel("Average Wait Time (hours)")
    ax.set_title("Per-Seed Average Wait Time Consistency")
    ax.set_xticks(x)
    ax.set_xticklabels([str(s["seed"]) for s in seeds], rotation=45, fontsize=8)
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig_per_seed.png"))
    plt.close()

def fig_runtime_factors():
    rf = data.get("runtime_factors_train") or data.get("runtime_factors")
    cats = sorted(rf.keys(), key=lambda k: rf[k])
    vals = [rf[c] for c in cats]
    nice = [c.replace("_", " ").title() for c in cats]

    fig, ax = plt.subplots(figsize=(7, 4))
    colors_grad = plt.cm.RdYlGn(np.linspace(0.15, 0.85, len(cats)))
    bars = ax.barh(nice, vals, color=colors_grad, edgecolor="black", linewidth=0.5)
    ax.set_xlabel("Runtime Factor  f_c  (actual / requested)")
    ax.set_title("Out-of-Sample Per-Category Runtime Adjustment Factors")
    ax.axvline(x=1.0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xlim(0, 1.1)
    for bar, v in zip(bars, vals):
        ax.text(v + 0.015, bar.get_y() + bar.get_height()/2,
                f"{v:.3f}", va="center", fontsize=9)
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig_runtime_factors.png"))
    plt.close()

def fig_ablation():
    abl = data["ablation"]
    entries = [
        ("EASY\nBackfill", abl.get("backfill_standard"), COLORS["Backfill"]),
        ("RT-Adjust\nOnly", abl.get("rt_adjust_only"), "#FDB863"),
        ("One-hot+\nRT+LSTM", abl.get("onehot_rt_lstm") or abl.get("onehot_rt_forecast"), "#B2ABD2"),
        ("TransE+RT\n(No Tel.)", abl.get("transe_rt_no_telemetry"), "#80CDC1"),
        ("TransE+RT\n+Persist.", abl.get("transe_rt_persistence"), "#4393C3"),
        ("SEPS\n(LSTM)", abl.get("seps_lstm") or abl.get("seps_full"), COLORS["SEPS"]),
        ("SEPS\n(Transf.)", abl.get("seps_transformer"), "#006837"),
    ]
    labels, wait, slow, cols = [], [], [], []
    for lbl, d, c in entries:
        if d and "avg_wait_time_s" in d:
            labels.append(lbl)
            wait.append(d["avg_wait_time_s"] / 3600)
            slow.append(d["avg_slowdown"])
            cols.append(c)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.5))

    bars1 = ax1.bar(labels, wait, color=cols, alpha=0.85,
                    edgecolor="black", linewidth=0.8)
    ax1.set_ylabel("Average Wait Time (hours)")
    ax1.set_title("(a) Wait Time Across Ablation Variants")
    ax1.tick_params(axis="x", labelsize=8.5)
    ax1.grid(axis="y", alpha=0.3, linestyle="--")
    w_pad = max(wait) * 0.025
    for b, v in zip(bars1, wait):
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + w_pad,
                 f"{v:.3f}h", ha="center", fontsize=8)
    ax1.set_ylim(0, max(wait) * 1.18)

    bars2 = ax2.bar(labels, slow, color=cols, alpha=0.85,
                    edgecolor="black", linewidth=0.8)
    ax2.set_ylabel("Average Bounded Slowdown")
    ax2.set_title("(b) Bounded Slowdown Across Ablation Variants")
    ax2.tick_params(axis="x", labelsize=8.5)
    ax2.grid(axis="y", alpha=0.3, linestyle="--")
    s_pad = max(slow) * 0.025
    for b, v in zip(bars2, slow):
        ax2.text(b.get_x() + b.get_width()/2, b.get_height() + s_pad,
                 f"{v:.2f}", ha="center", fontsize=8)
    ax2.set_ylim(0, max(slow) * 1.18)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig_ablation.png"))
    plt.close()

def fig_forecasting():
    lstm = np.array(data["forecasting"]["lstm_mae_per_seed"])
    tran = np.array(data["forecasting"]["transformer_mae_per_seed"])
    feat = ["CPU Util.", "GPU Util.", "Mem. Util."]
    lstm_m = lstm[:, :3].mean(axis=0)
    lstm_s = lstm[:, :3].std(axis=0)
    tran_m = tran[:, :3].mean(axis=0)
    tran_s = tran[:, :3].std(axis=0)

    x = np.arange(len(feat))
    w = 0.35
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(x - w/2, lstm_m, w, yerr=lstm_s, capsize=5,
           label="LSTM", color="#2166AC", alpha=0.85, edgecolor="black", linewidth=0.5)
    ax.bar(x + w/2, tran_m, w, yerr=tran_s, capsize=5,
           label="Transformer", color="#B2182B", alpha=0.85, edgecolor="black", linewidth=0.5)
    ax.set_ylabel("Mean Absolute Error (MAE)")
    ax.set_title("Forecasting Model Performance Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(feat)
    ax.legend()
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig_forecasting.png"))
    plt.close()

def fig_network_contention():
    agg = data.get("aggregated", {})
    if not all(
        "mean_network_contention" in agg.get(k, {})
        for k in ("fcfs", "backfill", "seps")
    ):
        return
    labels = ["FCFS", "EASY Backfill", "SEPS"]
    keys = ["fcfs", "backfill", "seps"]
    means = [agg[k]["mean_network_contention"]["mean"] for k in keys]
    stds = [agg[k]["mean_network_contention"]["std"] for k in keys]
    cols = [COLORS["FCFS"], COLORS["Backfill"], COLORS["SEPS"]]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    bars = ax.bar(labels, means, yerr=stds, capsize=6,
                  color=cols, alpha=0.85, edgecolor="black", linewidth=0.8)
    ax.set_ylabel("Mean network-intensity proxy (time avg.)")
    ax.set_title("Network / MPI Intensity Proxy by Scheduler")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    pad = max(means) * 0.03
    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + s + pad,
                f"{m:.3f}±{s:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, max(means) * 1.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig_network_contention.png"))
    plt.close()

if __name__ == "__main__":
    fig_wait_time()
    fig_slowdown()
    fig_per_seed()
    fig_runtime_factors()
    fig_ablation()
    fig_forecasting()
    fig_network_contention()
    print(f"All figures saved to {FIGS}")
