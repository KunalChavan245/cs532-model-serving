"""Plots for the report. Reads results/summary.csv and results/raw/*.json.

CHANGED vs. the original:
  * exp1-exp3 are load sweeps now -> latency / goodput / SLO attainment vs OFFERED LOAD (the
    standard serving-systems figure; a single bar per strategy at one rate hides the knee).
  * No dual y-axis (the old autoscaling plot put workers and queue depth on twin axes):
    every measure gets its own panel on a shared time axis.
  * Colors follow the strategy (same strategy = same color in every figure) and each series
    also has its own marker shape, so nothing depends on color alone.
  * SLO lines come from the data instead of a hard-coded 250 ms.
"""
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = "results"
RAW_DIR = os.path.join(RESULTS_DIR, "raw")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")

# Validated categorical palette (dataviz skill default, light mode), assigned in fixed order
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
MARKERS = ["o", "s", "^", "D", "v"]
ORDER = {
    "exp1_batching": ["none", "fixed", "adaptive", "length_aware", "fixed_bs4"],
    "exp2_length_aware": ["none", "fixed", "length_aware"],
    "exp3_load_balancing": ["round_robin", "jsq", "power_of_two"],
    "exp4_autoscaling": ["static_1w", "autoscaled_1to4w", "static_4w"],
    "exp4_autoscaling_azure": ["static_1w", "autoscaled_1to4w", "static_4w"],
}
INK, INK_2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
# A point whose load generator fell this far behind schedule measures the client, not the server
CLIENT_LAG_LIMIT_MS = 1000.0

plt.rcParams.update({
    "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.titlesize": 11, "axes.titleweight": "bold",
    "legend.frameon": False, "font.size": 10,
})


def _style(group: str, label: str):
    labels = ORDER.get(group, [])
    i = labels.index(label) if label in labels else len(labels) % len(SLOTS)
    return SLOTS[i % len(SLOTS)], MARKERS[i % len(MARKERS)]


def _labels_in_order(sub: pd.DataFrame, group: str):
    present = list(dict.fromkeys(sub["label"]))
    return [l for l in ORDER.get(group, []) if l in present] + \
           [l for l in present if l not in ORDER.get(group, [])]


def _plot_sweep(df: pd.DataFrame, group: str, title: str, out_file: str) -> None:
    sub = df[df["exp_group"] == group]
    if sub.empty:
        return
    slo = float(sub["slo_ms"].iloc[0]) if "slo_ms" in sub else 250.0
    panels = [("p99_ms", "p99 latency (ms, log scale)"),
              ("goodput_rps", "Goodput (req/s meeting SLO)"),
              ("slo_attainment_pct", "SLO attainment (%)")]
    if group == "exp1_batching":
        # NEW: these two explain the other three -- where each strategy's capacity tops out,
        # and how big its batches actually got
        panels += [("throughput_rps", "Throughput (req/s completed)"),
                   ("avg_batch_size", "Average batch size")]
    if group == "exp2_length_aware" and "padding_waste_frac" in sub:
        panels.append(("padding_waste_frac", "Padding waste (share of token slots)"))
    panels = [(c, n) for c, n in panels if c in sub.columns]

    ncols = 3 if len(panels) > 4 else len(panels)
    nrows = int(np.ceil(len(panels) / ncols))
    fig, grid = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 4.0 * nrows), squeeze=False)
    axes = grid.ravel()
    for ax in axes[len(panels):]:
        ax.set_visible(False)
    axes = axes[: len(panels)]
    fig.suptitle(title, fontsize=12, fontweight="bold", color=INK)
    client_limited = False
    for label in _labels_in_order(sub, group):
        g = sub[sub["label"] == label].groupby("target_rps")
        color, marker = _style(group, label)
        x = np.array(sorted(g.groups.keys()))
        for ax, (col, _) in zip(axes, panels):
            mean = g[col].mean().reindex(x).to_numpy()
            std = g[col].std().reindex(x).fillna(0.0).to_numpy()
            ax.errorbar(x, mean, yerr=std, color=color, marker=marker, markersize=6,
                        linewidth=2, capsize=3, label=label)
            if "max_send_lag_ms" in sub.columns:
                # NEW: hollow marker = client-limited point (load generator fell > 1 s behind)
                bad = g["max_send_lag_ms"].mean().reindex(x).to_numpy() > CLIENT_LAG_LIMIT_MS
                if bad.any():
                    client_limited = True
                    ax.scatter(x[bad], mean[bad], s=48, marker=marker, facecolor="white",
                               edgecolor=color, linewidth=1.8, zorder=5)

    for ax, (col, name) in zip(axes, panels):
        ax.set_title(name, color=INK)
        ax.set_xlabel("Offered load (req/s)")
        if col == "p99_ms":
            ax.set_yscale("log")
            ax.axhline(slo, color=INK_2, linestyle=":", linewidth=1.2)
            ax.annotate(f"SLO {slo:.0f} ms", xy=(0.98, slo), xycoords=("axes fraction", "data"),
                        xytext=(0, 4), textcoords="offset points", color=INK_2, fontsize=9,
                        ha="right")
        if col in ("goodput_rps", "throughput_rps"):
            lim = max(sub["target_rps"].max(), 1.0)
            ax.plot([0, lim], [0, lim], color=INK_2, linestyle=":", linewidth=1.2)
            ax.annotate(f"{col.split('_')[0]} = offered", xy=(lim, lim), xytext=(-8, 0),
                        textcoords="offset points", ha="right", va="top", color=INK_2, fontsize=9)
        if col == "slo_attainment_pct":
            ax.set_ylim(0, 105)
    axes[0].legend(loc="upper left")
    plt.tight_layout()
    if client_limited:
        fig.text(0.01, 0.003, "Hollow markers: the load generator fell more than 1 s behind schedule "
                 "(client-limited), so these points understate server throughput.",
                 color=INK_2, fontsize=9, ha="left", va="bottom")
        plt.subplots_adjust(bottom=0.12 if len(axes) <= 4 else 0.1)
    plt.savefig(os.path.join(PLOTS_DIR, out_file), dpi=180)
    plt.close()
    print(f"Generated {out_file}")


def _plot_bars(df: pd.DataFrame, group: str, title: str, out_file: str) -> None:
    sub = df[df["exp_group"] == group]
    if sub.empty:
        return
    labels = _labels_in_order(sub, group)
    panels = [("p95_ms", "p95 latency (ms)"), ("slo_attainment_pct", "SLO attainment (%)"),
              ("cpu_core_seconds_per_1k_req", "Cost (allocated core-s per 1k req)")]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    fig.suptitle(title, fontsize=12, fontweight="bold", color=INK)
    x = np.arange(len(labels))
    for ax, (col, name) in zip(axes, panels):
        g = sub.groupby("label")[col]
        mean, std = g.mean().reindex(labels), g.std().reindex(labels).fillna(0.0)
        colors = [_style(group, l)[0] for l in labels]
        ax.bar(x, mean, yerr=std, capsize=4, color=colors, width=0.6, edgecolor="white", linewidth=2)
        for xi, m in zip(x, mean):
            ax.annotate(f"{m:.0f}", (xi, m), xytext=(0, 3), textcoords="offset points",
                        ha="center", color=INK, fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_title(name, color=INK)
        ax.grid(axis="x", visible=False)
        if col == "slo_attainment_pct":
            ax.set_ylim(0, 110)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, out_file), dpi=180)
    plt.close()
    print(f"Generated {out_file}")


def _plot_autoscaling_timeseries(group: str = "exp4_autoscaling", title: str = "bursty traffic") -> None:
    runs = {}
    for label in ORDER[group]:
        hits = sorted(glob.glob(os.path.join(RAW_DIR, f"{group}__{label}__*__run1.json")))
        if hits:
            with open(hits[0]) as f:
                runs[label] = json.load(f)
    if "autoscaled_1to4w" not in runs:
        return

    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    fig.suptitle(f"Experiment 4: autoscaling under {title} (run 1)", fontsize=12,
                 fontweight="bold", color=INK)
    slo = runs["autoscaled_1to4w"]["summary"].get("slo_ms", 250.0) if "summary" in runs["autoscaled_1to4w"] else 250.0

    for label, data in runs.items():
        ts = data.get("gateway_metrics", {}).get("time_series", [])
        if not ts:
            continue
        t0 = ts[0]["timestamp"]
        t = [r["timestamp"] - t0 for r in ts]
        color, marker = _style(group, label)
        if label == "autoscaled_1to4w":  # same seed -> identical arrivals in every config
            axes[0].plot(t, [r["arrival_rps"] for r in ts], color=INK_2, linewidth=2)
            axes[2].plot(t, [r["queue_depth"] for r in ts], color=color, linewidth=2, label=label)
            for e in data["gateway_metrics"].get("scaling_events", []):
                for ax in axes:
                    ax.axvline(e["timestamp"] - t0, color=GRID if e["action"] == "scale_down" else INK_2,
                               linestyle="--", linewidth=1)
        axes[1].step(t, [r["ready_workers"] for r in ts], where="post", color=color, linewidth=2,
                     label=label)
        axes[3].plot(t, [r["recent_p95_ms"] for r in ts], color=color, linewidth=2,
                     marker=marker, markersize=4, markevery=5, label=label)

    axes[0].set_ylabel("Arrivals (req/s)")
    axes[1].set_ylabel("Ready workers")
    axes[2].set_ylabel("Queued + in-flight\n(autoscaled)")
    axes[3].set_ylabel("Recent p95 (ms)")
    axes[3].axhline(slo, color=INK_2, linestyle=":", linewidth=1.2)
    axes[3].annotate(f"SLO {slo:.0f} ms", xy=(0.01, slo), xycoords=("axes fraction", "data"),
                     xytext=(0, 4), textcoords="offset points", color=INK_2, fontsize=9)
    axes[3].set_xlabel("Elapsed time (s)   dashed lines: scale-up (dark) / scale-down (light)")
    axes[1].legend(loc="upper right")
    axes[3].legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, f"{group}_timeseries.png"), dpi=180)
    plt.close()
    print(f"Generated {group}_timeseries.png")


def main() -> None:
    os.makedirs(PLOTS_DIR, exist_ok=True)
    csv_path = os.path.join(RESULTS_DIR, "summary.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Run run_experiments.py first to generate {csv_path}")

    df = pd.read_csv(csv_path)
    _plot_sweep(df, "exp1_batching", "Experiment 1: batching strategies (SST-2, 1 worker)",
                "exp1_batching.png")
    _plot_sweep(df, "exp2_length_aware",
                "Experiment 2: fixed vs length-aware batching (mixed SST-2 + IMDb)",
                "exp2_length_aware.png")
    _plot_sweep(df, "exp3_load_balancing",
                "Experiment 3: load balancing, heterogeneous workers [4, 2, 1 threads]",
                "exp3_load_balancing.png")
    _plot_bars(df, "exp4_autoscaling", "Experiment 4: static vs autoscaled pool (bursty)",
               "exp4_autoscaling_summary.png")
    _plot_autoscaling_timeseries("exp4_autoscaling", "bursty traffic")
    _plot_bars(df, "exp4_autoscaling_azure", "Experiment 4: static vs autoscaled pool (Azure trace)",
               "exp4_autoscaling_azure_summary.png")
    _plot_autoscaling_timeseries("exp4_autoscaling_azure", "the Azure Functions 2021 trace")


if __name__ == "__main__":
    main()
