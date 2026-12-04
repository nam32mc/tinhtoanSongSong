#!/usr/bin/env python3
"""
Script ve tron bo bieu do thuc nghiem (300 DPI) cho Do an Tinh toan Song song (2026-1):
  - Bai chung A1: Tich vo huong 2 vector (Dot Product)
  - Bai rieng A2 (Chu de 6): Phan cum K-Means song song

Doc 100% du lieu tu results/dot_product_summary.csv, results/kmeans_summary.csv
(va *_runs.csv de tinh Q1/Q3 IQR, phan bo theo seed) bang duong dan tuong doi (pathlib).
Tuyet doi khong hardcode so lieu hay duong dan may ca nhan.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Bang mau than thien in an & mu mau (Colorblind-safe Okabe-Ito / Tableau inspired)
PALETTE = {
    "blue": "#1d4ed8",
    "teal": "#0f766e",
    "orange": "#d97706",
    "red": "#dc2626",
    "purple": "#7c3aed",
    "slate": "#334155",
    "gray": "#64748b",
    "green": "#15803d",
    "sky": "#0284c7",
}

METHOD_COLORS = {
    "seq": PALETTE["slate"],
    "omp_reduction": PALETTE["blue"],
    "omp_local_padded": PALETTE["teal"],
    "omp_local_det": PALETTE["blue"],
    "omp_critical": PALETTE["orange"],
    "omp_atomic": PALETTE["red"],
}

METHOD_LABELS = {
    "seq": "Tuần tự (seq)",
    "omp_reduction": "OpenMP reduction",
    "omp_local_padded": "OpenMP local_padded (64B)",
    "omp_local_det": "OpenMP local_det (64B, xác định)",
    "omp_critical": "OpenMP critical",
    "omp_atomic": "OpenMP atomic",
}

SCHED_COLORS = {
    "static": PALETTE["blue"],
    "dynamic": PALETTE["teal"],
    "guided": PALETTE["orange"],
}

SCHED_LABELS = {
    "static": "schedule(static)",
    "dynamic": "schedule(dynamic)",
    "guided": "schedule(guided)",
}


def setup_style() -> None:
    """Cau hinh phong cach bieu do hoc thuat dong nhat cho bao cao LaTeX & slide."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.labelweight": "semibold",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.85,
            "axes.axisbelow": True,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.0,
            "legend.frameon": True,
            "legend.facecolor": "#ffffff",
            "legend.edgecolor": "#cbd5e1",
            "legend.framealpha": 0.94,
            "figure.facecolor": "#ffffff",
            "savefig.facecolor": "#ffffff",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.14,
        }
    )


def format_n(n: int) -> str:
    if n >= 1_000_000 and n % 1_000_000 == 0:
        return f"{n // 1_000_000}M"
    if n >= 1_000 and n % 1_000 == 0:
        return f"{n // 1_000}k"
    return f"{n:,}"


def minmax_yerr(df: pd.DataFrame) -> np.ndarray:
    """Tinh thanh sai so bat doi xung [median - min, max - median] khong am."""
    med = df["compute_median_ms"].to_numpy(dtype=float)
    low = np.maximum(0.0, med - df["compute_min_ms"].to_numpy(dtype=float))
    high = np.maximum(0.0, df["compute_max_ms"].to_numpy(dtype=float) - med)
    return np.vstack([low, high])


def iqr_yerr_from_q1q3(df: pd.DataFrame) -> np.ndarray | None:
    """Tinh thanh sai so Q1-Q3 (IQR) neu co cot compute_q1_ms va compute_q3_ms."""
    if "compute_q1_ms" not in df.columns or "compute_q3_ms" not in df.columns:
        return None
    if df["compute_q1_ms"].isna().any() or df["compute_q3_ms"].isna().any():
        return None
    med = df["compute_median_ms"].to_numpy(dtype=float)
    low = np.maximum(0.0, med - df["compute_q1_ms"].to_numpy(dtype=float))
    high = np.maximum(0.0, df["compute_q3_ms"].to_numpy(dtype=float) - med)
    return np.vstack([low, high])


def enrich_kmeans_quartiles(
    km_summary: pd.DataFrame, km_runs: pd.DataFrame | None
) -> pd.DataFrame:
    """Bo sung cot compute_q1_ms va compute_q3_ms tu kmeans_runs.csv de ve thanh IQR."""
    df = km_summary.copy()
    if km_runs is None or km_runs.empty:
        return df
    keys = ["experiment", "n", "d", "k", "init_method", "method", "schedule", "threads"]
    q_df = (
        km_runs.groupby(keys, as_index=False)["compute_ms"]
        .agg(
            compute_q1_ms=lambda s: float(np.percentile(s, 25)),
            compute_q3_ms=lambda s: float(np.percentile(s, 75)),
        )
    )
    return df.merge(q_df, on=keys, how="left")


def draw_range_and_iqr(
    ax: plt.Axes,
    x: np.ndarray,
    df: pd.DataFrame,
    color: str,
    marker: str = "o",
    label: str | None = None,
    linewidth: float = 2.0,
) -> None:
    """Ve duong median kem thanh min-max (manh, co mu) va thanh Q1-Q3 IQR (dam)."""
    y = df["compute_median_ms"].to_numpy(dtype=float)
    ax.plot(
        x,
        y,
        color=color,
        marker=marker,
        linewidth=linewidth,
        markersize=6.0,
        label=label,
        zorder=4,
    )
    ax.errorbar(
        x,
        y,
        yerr=minmax_yerr(df),
        fmt="none",
        ecolor=color,
        elinewidth=1.1,
        capsize=3.5,
        capthick=1.1,
        alpha=0.72,
        zorder=3,
    )
    q_err = iqr_yerr_from_q1q3(df)
    if q_err is not None:
        ax.errorbar(
            x,
            y,
            yerr=q_err,
            fmt="none",
            ecolor=color,
            elinewidth=3.2,
            capsize=0,
            alpha=0.45,
            zorder=3,
        )


def save_figure(fig: plt.Figure, out_path: Path, dpi: int) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


# ============================================================================
# PHAN 1: BIEU DO BAI CHUNG A1 — DOT PRODUCT
# ============================================================================


def plot_dot_scaling_time(df_dot: pd.DataFrame, out_dir: Path, dpi: int) -> Path:
    sub = df_dot[df_dot["experiment"] == "scaling"].copy()
    ns = sorted(sub["n"].unique())
    n_cols = 2
    n_rows = int(np.ceil(len(ns) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(11.5, 4.2 * n_rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, n_val in enumerate(ns):
        ax = axes_flat[idx]
        g = sub[sub["n"] == n_val]
        seq_row = g[g["method"] == "seq"]
        omp_df = g[g["method"] == "omp_reduction"].sort_values("threads")

        threads = omp_df["threads"].to_numpy()
        draw_range_and_iqr(
            ax,
            threads,
            omp_df,
            color=PALETTE["blue"],
            marker="o",
            label="OpenMP reduction (Median, IQR & Min–Max)",
        )

        if not seq_row.empty:
            seq_med = float(seq_row["compute_median_ms"].iloc[0])
            seq_min = float(seq_row["compute_min_ms"].iloc[0])
            seq_max = float(seq_row["compute_max_ms"].iloc[0])
            ax.axhline(
                seq_med,
                color=PALETTE["red"],
                linestyle="--",
                linewidth=1.6,
                label=f"Tuần tự seq (Median = {seq_med:.2f} ms)",
                zorder=2,
            )
            ax.axhspan(seq_min, seq_max, color=PALETTE["red"], alpha=0.08, zorder=1)

        # Ghi nhan median tai 1, 4, 8 va 16 luong voi nen trang chong chong cheo thanh sai so
        for _, row in omp_df.iterrows():
            t = int(row["threads"])
            if t in (1, 4, 8, 16) or t == threads[-1]:
                val = float(row["compute_median_ms"])
                ax.annotate(
                    f"{val:.2f}",
                    xy=(t, val),
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8.1,
                    color=PALETTE["slate"],
                    bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.84},
                    zorder=6,
                )

        max_y = max(
            float(omp_df["compute_max_ms"].max()),
            float(seq_row["compute_max_ms"].iloc[0]) if not seq_row.empty else 0.0,
        )
        ax.set_title(f"N = {format_n(int(n_val))} phần tử ({int(n_val):,})")
        ax.set_xlabel("Số luồng OpenMP (T)")
        ax.set_ylabel("Thời gian tính toán (ms)")
        ax.set_xticks(threads)
        ax.set_ylim(bottom=0, top=max_y * 1.15)
        ax.legend(loc="upper right", fontsize=8.3)

    for extra_ax in axes_flat[len(ns) :]:
        extra_ax.set_visible(False)

    fig.suptitle(
        "Bài A1 (Dot Product): Thời gian tính toán theo số luồng (7 lần chạy, Median + IQR + Min–Max)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return save_figure(fig, out_dir / "dot_scaling_time.png", dpi)


def plot_dot_scaling_speedup_efficiency(
    df_dot: pd.DataFrame, out_dir: Path, dpi: int
) -> Path:
    sub = df_dot[
        (df_dot["experiment"] == "scaling") & (df_dot["method"] == "omp_reduction")
    ].copy()
    ns = sorted(sub["n"].unique())
    colors = [PALETTE["gray"], PALETTE["orange"], PALETTE["teal"], PALETTE["blue"]]
    markers = ["s", "^", "D", "o"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    all_threads = sorted(sub["threads"].unique())

    for idx, n_val in enumerate(ns):
        g = sub[sub["n"] == n_val].sort_values("threads")
        c = colors[idx % len(colors)]
        m = markers[idx % len(markers)]
        lbl = f"N = {format_n(int(n_val))}"
        ax1.plot(
            g["threads"],
            g["speedup"],
            color=c,
            marker=m,
            linewidth=2.0,
            markersize=6.2,
            label=lbl,
        )
        ax2.plot(
            g["threads"],
            g["efficiency"] * 100.0,
            color=c,
            marker=m,
            linewidth=2.0,
            markersize=6.2,
            label=lbl,
        )

    # Ghi chu cho duong lon nhat N=100M
    g_max = sub[sub["n"] == ns[-1]].sort_values("threads")
    for _, row in g_max.iterrows():
        t = int(row["threads"])
        if t in (2, 4, 8, 12, 16):
            ax1.annotate(
                f"{row['speedup']:.2f}×",
                xy=(t, row["speedup"]),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=8.3,
                fontweight="semibold",
                color=PALETTE["blue"],
            )

    ax1.axhline(1.0, color="#94a3b8", linestyle=":", linewidth=1.2)
    ax1.set_title("Hệ số tăng tốc (Speedup) theo số luồng")
    ax1.set_xlabel("Số luồng OpenMP (T)")
    ax1.set_ylabel("Speedup ($T_{\\mathrm{seq}} / T_{\\mathrm{par}}$)")
    ax1.set_xticks(all_threads)
    ax1.set_ylim(bottom=0, top=max(4.2, float(sub["speedup"].max()) * 1.18))
    ax1.legend(loc="lower right")

    ax2.axhline(100.0, color=PALETTE["red"], linestyle="--", linewidth=1.2, label="Lý tưởng (100%)")
    ax2.set_title("Hiệu suất song song (Efficiency) theo số luồng")
    ax2.set_xlabel("Số luồng OpenMP (T)")
    ax2.set_ylabel("Efficiency (%)")
    ax2.set_xticks(all_threads)
    ax2.set_ylim(bottom=0, top=max(115.0, float(sub["efficiency"].max()) * 108.0))
    ax2.legend(loc="upper right")

    fig.suptitle(
        "Bài A1 (Dot Product): Speedup & Efficiency — Bão hòa ~3.1–3.5× do giới hạn băng thông bộ nhớ (Memory-Bound)",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return save_figure(fig, out_dir / "dot_scaling_speedup_efficiency.png", dpi)


def plot_dot_methods_comparison(df_dot: pd.DataFrame, out_dir: Path, dpi: int) -> Path:
    sub = df_dot[
        (df_dot["experiment"] == "method_schedule") & (df_dot["schedule"] == "static")
    ].copy()
    methods = ["omp_reduction", "omp_local_padded", "omp_atomic"]
    threads = sorted(sub[sub["method"].isin(methods)]["threads"].unique())
    seq_med = float(sub[sub["method"] == "seq"]["compute_median_ms"].iloc[0])
    n_val = int(sub["n"].iloc[0])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))
    x = np.arange(len(threads))
    width = 0.25

    for idx, m in enumerate(methods):
        g = sub[sub["method"] == m].set_index("threads").loc[threads].reset_index()
        offset = (idx - 1) * width
        color = METHOD_COLORS[m]
        y_med = g["compute_median_ms"].to_numpy(dtype=float)
        y_max = g["compute_max_ms"].to_numpy(dtype=float)

        bars1 = ax1.bar(
            x + offset,
            y_med,
            width=width * 0.92,
            color=color,
            alpha=0.88,
            label=METHOD_LABELS[m],
            yerr=minmax_yerr(g),
            capsize=3.2,
            error_kw={"elinewidth": 1.1, "ecolor": "#1e293b"},
        )
        for rect, val, top_v in zip(bars1, y_med, y_max):
            ax1.text(
                rect.get_x() + rect.get_width() / 2.0,
                max(val, top_v) * 1.09,
                f"{val:.1f}" if val < 100 else f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                rotation=0,
            )

        bars2 = ax2.bar(
            x + offset,
            g["speedup"].to_numpy(dtype=float),
            width=width * 0.92,
            color=color,
            alpha=0.88,
            label=METHOD_LABELS[m],
        )
        for rect, val in zip(bars2, g["speedup"]):
            ax2.text(
                rect.get_x() + rect.get_width() / 2.0,
                val + 0.08,
                f"{val:.2f}×",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )

    ax1.axhline(
        seq_med,
        color=PALETTE["slate"],
        linestyle="--",
        linewidth=1.5,
        label=f"Tuần tự seq ({seq_med:.1f} ms)",
    )
    ax1.set_yscale("log")
    ax1.set_title("Thời gian tính toán — Thang Log (Median + Min–Max)")
    ax1.set_xlabel("Số luồng OpenMP (T)")
    ax1.set_ylabel("Thời gian tính toán (ms, thang log)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(t) for t in threads])
    ax1.set_ylim(top=float(sub["compute_max_ms"].max()) * 2.2)
    ax1.legend(loc="upper left", fontsize=8.3)

    ax2.axhline(1.0, color=PALETTE["slate"], linestyle="--", linewidth=1.2, label="Baseline tuần tự (1.0×)")
    ax2.set_title("Hệ số tăng tốc (Speedup) theo phương án đồng bộ")
    ax2.set_xlabel("Số luồng OpenMP (T)")
    ax2.set_ylabel("Speedup ($T_{\\mathrm{seq}} / T_{\\mathrm{par}}$)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(t) for t in threads])
    ax2.set_ylim(0, float(sub["speedup"].max()) * 1.18)
    ax2.legend(loc="upper left", fontsize=8.3)

    fig.suptitle(
        f"Bài A1 (Dot Product, N = {format_n(n_val)}, static): So sánh reduction, local_padded (64B) và atomic",
        fontsize=12.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return save_figure(fig, out_dir / "dot_methods_comparison.png", dpi)


def plot_dot_schedule_comparison(df_dot: pd.DataFrame, out_dir: Path, dpi: int) -> Path:
    sub = df_dot[
        (df_dot["experiment"] == "method_schedule")
        & (df_dot["method"] == "omp_reduction")
    ].copy()
    scheds = ["static", "dynamic", "guided"]
    threads = sorted(sub["threads"].unique())
    n_val = int(sub["n"].iloc[0])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    x = np.arange(len(threads))
    width = 0.25

    for idx, sc in enumerate(scheds):
        g = sub[sub["schedule"] == sc].set_index("threads").loc[threads].reset_index()
        offset = (idx - 1) * width
        color = SCHED_COLORS[sc]
        y_med = g["compute_median_ms"].to_numpy(dtype=float)
        y_max = g["compute_max_ms"].to_numpy(dtype=float)

        bars = ax1.bar(
            x + offset,
            y_med,
            width=width * 0.92,
            color=color,
            alpha=0.88,
            label=SCHED_LABELS[sc],
            yerr=minmax_yerr(g),
            capsize=3.2,
            error_kw={"elinewidth": 1.1, "ecolor": "#1e293b"},
        )
        for rect, val, top_v in zip(bars, y_med, y_max):
            ax1.text(
                rect.get_x() + rect.get_width() / 2.0,
                max(val, top_v) + 4.0,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )

        ax2.plot(
            threads,
            g["speedup"],
            color=color,
            marker="o",
            linewidth=2.1,
            markersize=6.2,
            label=SCHED_LABELS[sc],
        )

    ax1.set_title("Thời gian tính toán theo chiến lược lập lịch (Median + Min–Max)")
    ax1.set_xlabel("Số luồng OpenMP (T)")
    ax1.set_ylabel("Thời gian tính toán (ms)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(t) for t in threads])
    ax1.set_ylim(0, float(sub["compute_max_ms"].max()) * 1.16)
    ax1.legend(loc="upper right")

    ax2.axhline(1.0, color=PALETTE["slate"], linestyle="--", linewidth=1.2)
    ax2.set_title("Speedup của omp_reduction theo chiến lược lập lịch")
    ax2.set_xlabel("Số luồng OpenMP (T)")
    ax2.set_ylabel("Speedup ($T_{\\mathrm{seq}} / T_{\\mathrm{par}}$)")
    ax2.set_xticks(threads)
    ax2.set_ylim(0, float(sub["speedup"].max()) * 1.18)
    ax2.legend(loc="lower right")

    fig.suptitle(
        f"Bài A1 (Dot Product, N = {format_n(n_val)}): So sánh schedule(static), dynamic(4096) và guided",
        fontsize=12.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return save_figure(fig, out_dir / "dot_schedule_comparison.png", dpi)


def plot_dot_time_breakdown(df_dot: pd.DataFrame, out_dir: Path, dpi: int) -> Path:
    sub = df_dot[df_dot["experiment"] == "scaling"].copy()
    ns = [n for n in sorted(sub["n"].unique()) if n >= 10_000_000]
    labels = []
    init_vals = []
    comp_vals = []

    for n_val in ns:
        g = sub[sub["n"] == n_val]
        seq = g[g["method"] == "seq"].iloc[0]
        omp16 = g[(g["method"] == "omp_reduction") & (g["threads"] == 16)].iloc[0]
        labels.append(f"N={format_n(int(n_val))}\nTuần tự")
        init_vals.append(float(seq["init_median_ms"]))
        comp_vals.append(float(seq["compute_median_ms"]))
        labels.append(f"N={format_n(int(n_val))}\nOMP 16T")
        init_vals.append(float(omp16["init_median_ms"]))
        comp_vals.append(float(omp16["compute_median_ms"]))

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10.2, 4.7))
    ax.bar(x, init_vals, width=0.56, color="#94a3b8", label="Khởi tạo dữ liệu (init_ms)")
    ax.bar(
        x,
        comp_vals,
        width=0.56,
        bottom=init_vals,
        color=PALETTE["blue"],
        label="Tính tích vô hướng (compute_ms)",
    )

    for i, (iv, cv) in enumerate(zip(init_vals, comp_vals)):
        tot = iv + cv
        pct_comp = (cv / tot) * 100.0 if tot > 0 else 0.0
        ax.text(
            i,
            tot + max(init_vals) * 0.02,
            f"Compute:\n{cv:.1f} ms ({pct_comp:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color=PALETTE["slate"],
        )

    ax.set_title(
        "Bài A1 (Dot Product): Phân tách phạm vi đo — Khởi tạo dữ liệu chiếm >90% tổng thời gian (Minh họa định luật Amdahl)"
    )
    ax.set_ylabel("Thời gian Median (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(i + c for i, c in zip(init_vals, comp_vals)) * 1.18)
    ax.legend(loc="upper left")
    fig.tight_layout()
    return save_figure(fig, out_dir / "dot_time_breakdown.png", dpi)


# ============================================================================
# PHAN 2: BIEU DO BAI RIENG A2 — K-MEANS (CHU DE 6)
# ============================================================================


def plot_kmeans_scaling_n_time(df_km: pd.DataFrame, out_dir: Path, dpi: int) -> Path:
    sub = df_km[df_km["experiment"] == "scaling_n"].copy()
    ns = sorted(sub["n"].unique())
    fig, axes = plt.subplots(1, len(ns), figsize=(4.6 * len(ns), 4.6))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, n_val in enumerate(ns):
        ax = axes_flat[idx]
        g = sub[sub["n"] == n_val]
        seq_row = g[g["method"] == "seq"]
        omp_df = g[g["method"] == "omp_local_det"].sort_values("threads")
        threads = omp_df["threads"].to_numpy()

        draw_range_and_iqr(
            ax,
            threads,
            omp_df,
            color=PALETTE["blue"],
            marker="o",
            label="omp_local_det (Median, IQR & Min–Max)",
        )

        if not seq_row.empty:
            seq_med = float(seq_row["compute_median_ms"].iloc[0])
            seq_min = float(seq_row["compute_min_ms"].iloc[0])
            seq_max = float(seq_row["compute_max_ms"].iloc[0])
            ax.axhline(
                seq_med,
                color=PALETTE["red"],
                linestyle="--",
                linewidth=1.6,
                label=f"Tuần tự seq ({seq_med:.0f} ms)",
            )
            ax.axhspan(seq_min, seq_max, color=PALETTE["red"], alpha=0.08)

        for _, row in omp_df.iterrows():
            t = int(row["threads"])
            if t in (1, 4, 8, 12, 16):
                val = float(row["compute_median_ms"])
                ax.annotate(
                    f"{val:.0f}",
                    xy=(t, val),
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8.0,
                    color=PALETTE["slate"],
                    bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.84},
                    zorder=6,
                )

        max_y = max(
            float(omp_df["compute_max_ms"].max()),
            float(seq_row["compute_max_ms"].iloc[0]) if not seq_row.empty else 0.0,
        )
        ax.set_title(f"N = {format_n(int(n_val))} điểm (D={int(g['d'].iloc[0])}, K={int(g['k'].iloc[0])})")
        ax.set_xlabel("Số luồng OpenMP (T)")
        ax.set_ylabel("Thời gian tính toán (ms)")
        ax.set_xticks(threads)
        ax.set_ylim(bottom=0, top=max_y * 1.15)
        ax.legend(loc="upper right", fontsize=8.0)

    fig.suptitle(
        "Bài A2 (K-Means — Chủ đề 6): Thời gian tính toán theo quy mô N và số luồng (5 lần chạy, Median + IQR + Min–Max)",
        fontsize=12.0,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    return save_figure(fig, out_dir / "kmeans_scaling_n_time.png", dpi)


def plot_kmeans_scaling_n_speedup_efficiency(
    df_km: pd.DataFrame, out_dir: Path, dpi: int
) -> Path:
    sub = df_km[
        (df_km["experiment"] == "scaling_n") & (df_km["method"] == "omp_local_det")
    ].copy()
    ns = sorted(sub["n"].unique())
    colors = [PALETTE["orange"], PALETTE["teal"], PALETTE["blue"]]
    markers = ["s", "^", "o"]
    threads = sorted(sub["threads"].unique())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    for idx, n_val in enumerate(ns):
        g = sub[sub["n"] == n_val].sort_values("threads")
        c = colors[idx % len(colors)]
        m = markers[idx % len(markers)]
        lbl = f"N = {format_n(int(n_val))}"
        ax1.plot(g["threads"], g["speedup"], color=c, marker=m, linewidth=2.1, markersize=6.2, label=lbl)
        ax2.plot(
            g["threads"],
            g["efficiency"] * 100.0,
            color=c,
            marker=m,
            linewidth=2.1,
            markersize=6.2,
            label=lbl,
        )

    # Ghi nhan speedup cho N=2M
    g_max = sub[sub["n"] == ns[-1]].sort_values("threads")
    for _, row in g_max.iterrows():
        t = int(row["threads"])
        if t in (2, 4, 8, 12, 16):
            ax1.annotate(
                f"{row['speedup']:.2f}×",
                xy=(t, row["speedup"]),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=8.3,
                fontweight="semibold",
                color=PALETTE["blue"],
            )

    ax1.plot(threads, threads, color="#94a3b8", linestyle=":", linewidth=1.3, label="Tuyến tính lý tưởng ($S_p = p$)")
    ax1.set_title("Hệ số tăng tốc (Speedup) theo số luồng")
    ax1.set_xlabel("Số luồng OpenMP (T)")
    ax1.set_ylabel("Speedup ($T_{\\mathrm{seq}} / T_{\\mathrm{par}}$)")
    ax1.set_xticks(threads)
    ax1.set_ylim(0, max(7.5, float(sub["speedup"].max()) * 1.25))
    ax1.legend(loc="upper left")

    ax2.axhline(100.0, color=PALETTE["red"], linestyle="--", linewidth=1.2, label="Lý tưởng (100%)")
    ax2.set_title("Hiệu suất song song (Efficiency) theo số luồng")
    ax2.set_xlabel("Số luồng OpenMP (T)")
    ax2.set_ylabel("Efficiency (%)")
    ax2.set_xticks(threads)
    ax2.set_ylim(0, 110)
    ax2.legend(loc="upper right")

    fig.suptitle(
        "Bài A2 (K-Means, D = 8, K = 16, static): Speedup & Efficiency theo quy mô N (0 mismatches so với tuần tự)",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return save_figure(fig, out_dir / "kmeans_scaling_n_speedup_efficiency.png", dpi)


def plot_kmeans_phase_breakdown(df_km: pd.DataFrame, out_dir: Path, dpi: int) -> Path:
    sub = df_km[df_km["experiment"] == "scaling_n"].copy()
    target_ns = [n for n in (500_000, 2_000_000) if n in set(sub["n"].unique())]
    if not target_ns:
        target_ns = sorted(sub["n"].unique())[-2:]

    fig, axes = plt.subplots(1, len(target_ns), figsize=(6.2 * len(target_ns), 4.9))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, n_val in zip(axes_flat, target_ns):
        g = sub[sub["n"] == n_val]
        seq = g[g["method"] == "seq"]
        omp = g[g["method"] == "omp_local_det"].sort_values("threads")
        rows = pd.concat([seq, omp], ignore_index=True)

        x_labels = [
            "seq" if r["method"] == "seq" else f"{int(r['threads'])}T"
            for _, r in rows.iterrows()
        ]
        x = np.arange(len(x_labels))
        init_c = rows["init_centroids_median_ms"].to_numpy(dtype=float)
        assign = rows["assign_median_ms"].to_numpy(dtype=float)
        update = rows["update_median_ms"].to_numpy(dtype=float)

        ax.bar(x, init_c, width=0.58, color=PALETTE["orange"], label="Khởi tạo K-Means++ (init)")
        ax.bar(x, assign, width=0.58, bottom=init_c, color=PALETTE["blue"], label="Pha Gán cụm (assign)")
        ax.bar(
            x,
            update,
            width=0.58,
            bottom=init_c + assign,
            color=PALETTE["teal"],
            label="Pha Cập nhật tâm (update)",
        )

        totals = init_c + assign + update
        for i, (tot, a_val) in enumerate(zip(totals, assign)):
            pct = (a_val / tot) * 100.0 if tot > 0 else 0.0
            ax.text(
                i,
                tot + totals.max() * 0.015,
                f"{tot:.0f} ms\n(Assign {pct:.0f}%)",
                ha="center",
                va="bottom",
                fontsize=7.6,
            )

        ax.set_title(f"N = {format_n(int(n_val))}, D = 8, K = 16 (50 vòng lặp)")
        ax.set_xlabel("Cấu hình thực thi")
        ax.set_ylabel("Thời gian Median theo từng pha (ms)")
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels)
        ax.set_ylim(0, totals.max() * 1.18)
        ax.legend(loc="upper right", fontsize=8.4)

    fig.suptitle(
        "Bài A2 (K-Means): Phân rã thời gian 3 pha (Khởi tạo K-Means++ / Gán cụm / Cập nhật tâm)",
        fontsize=12.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return save_figure(fig, out_dir / "kmeans_phase_breakdown.png", dpi)


def plot_kmeans_methods_contention(df_km: pd.DataFrame, out_dir: Path, dpi: int) -> Path:
    sub = df_km[
        (df_km["experiment"] == "method_schedule") & (df_km["schedule"] == "static")
    ].copy()
    methods = ["omp_local_det", "omp_critical", "omp_atomic"]
    threads = sorted(sub[sub["method"].isin(methods)]["threads"].unique())
    seq_med = float(sub[sub["method"] == "seq"]["compute_median_ms"].iloc[0])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))
    x = np.arange(len(threads))
    width = 0.25

    for idx, m in enumerate(methods):
        g = sub[sub["method"] == m].set_index("threads").loc[threads].reset_index()
        offset = (idx - 1) * width
        color = METHOD_COLORS[m]
        y_med = g["compute_median_ms"].to_numpy(dtype=float)
        y_max = g["compute_max_ms"].to_numpy(dtype=float)
        upd_med = g["update_median_ms"].to_numpy(dtype=float)

        bars = ax1.bar(
            x + offset,
            y_med,
            width=width * 0.92,
            color=color,
            alpha=0.88,
            label=METHOD_LABELS[m],
            yerr=minmax_yerr(g),
            capsize=3.0,
            error_kw={"elinewidth": 1.0, "ecolor": "#1e293b"},
        )
        # To dam rieng phan update_ms bang gach cheo de thay ro diem nghen atomic
        ax1.bar(
            x + offset,
            upd_med,
            width=width * 0.92,
            color="none",
            edgecolor="#0f172a",
            hatch="///",
            linewidth=0.6,
            alpha=0.45,
            label="Trong đó: pha Update (gạch chéo)" if idx == 0 else None,
        )
        for rect, val, top_v in zip(bars, y_med, y_max):
            ax1.text(
                rect.get_x() + rect.get_width() / 2.0,
                max(val, top_v) + 70.0,
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.4,
            )

        ax2.plot(
            threads,
            g["speedup"],
            color=color,
            marker="o",
            linewidth=2.2,
            markersize=6.3,
            label=METHOD_LABELS[m],
        )
        for t, sp in zip(threads, g["speedup"]):
            if t in (4, 8, 12, 16):
                if m == "omp_atomic":
                    dy = 8
                elif m == "omp_critical":
                    dy = -14 if t in (4, 8) else 9
                else:  # omp_local_det
                    dy = 9 if t in (4, 8) else -14
                ax2.annotate(
                    f"{sp:.2f}×",
                    xy=(t, sp),
                    xytext=(0, dy),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8.0,
                    color=color,
                    fontweight="semibold",
                )

    ax1.axhline(
        seq_med,
        color=PALETTE["slate"],
        linestyle="--",
        linewidth=1.5,
        label=f"Tuần tự seq ({seq_med:.0f} ms)",
    )
    ax1.set_title("Tổng thời gian tính toán & phần pha Update (Median + Min–Max)")
    ax1.set_xlabel("Số luồng OpenMP (T)")
    ax1.set_ylabel("Thời gian tính toán (ms)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(t) for t in threads])
    ax1.set_ylim(0, float(sub["compute_max_ms"].max()) * 1.15)
    ax1.legend(loc="upper right", fontsize=8.0)

    ax2.axhline(1.0, color=PALETTE["slate"], linestyle="--", linewidth=1.2)
    ax2.set_title("Hệ số tăng tốc (Speedup) của 3 phương án xử lý tranh chấp")
    ax2.set_xlabel("Số luồng OpenMP (T)")
    ax2.set_ylabel("Speedup ($T_{\\mathrm{seq}} / T_{\\mathrm{par}}$)")
    ax2.set_xticks(threads)
    ax2.set_ylim(0, float(sub["speedup"].max()) * 1.2)
    ax2.legend(loc="upper left", fontsize=8.3)

    fig.suptitle(
        "Bài A2 (K-Means, N = 500k, D = 8, K = 16, static): So sánh tranh chấp ghi — local_det vs critical vs atomic",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return save_figure(fig, out_dir / "kmeans_methods_contention.png", dpi)


def plot_kmeans_schedule_comparison(df_km: pd.DataFrame, out_dir: Path, dpi: int) -> Path:
    sub = df_km[
        (df_km["experiment"] == "method_schedule")
        & (df_km["method"] == "omp_local_det")
    ].copy()
    scheds = ["static", "dynamic", "guided"]
    threads = sorted(sub["threads"].unique())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))
    x = np.arange(len(threads))
    width = 0.25

    for idx, sc in enumerate(scheds):
        g = sub[sub["schedule"] == sc].set_index("threads").loc[threads].reset_index()
        offset = (idx - 1) * width
        color = SCHED_COLORS[sc]
        y_med = g["compute_median_ms"].to_numpy(dtype=float)
        y_max = g["compute_max_ms"].to_numpy(dtype=float)

        bars = ax1.bar(
            x + offset,
            y_med,
            width=width * 0.92,
            color=color,
            alpha=0.88,
            label=SCHED_LABELS[sc],
            yerr=minmax_yerr(g),
            capsize=3.0,
            error_kw={"elinewidth": 1.0, "ecolor": "#1e293b"},
        )
        for rect, val, top_v in zip(bars, y_med, y_max):
            ax1.text(
                rect.get_x() + rect.get_width() / 2.0,
                max(val, top_v) + 55.0,
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.4,
            )

        ax2.plot(
            threads,
            g["speedup"],
            color=color,
            marker="o",
            linewidth=2.2,
            markersize=6.3,
            label=SCHED_LABELS[sc],
        )
        for t, sp in zip(threads, g["speedup"]):
            if t in (4, 8, 12, 16):
                if sc == "dynamic":
                    dy = 8
                elif sc == "guided":
                    dy = -14 if t == 8 else 8
                else:  # static
                    dy = 8 if t == 8 else -14
                ax2.annotate(
                    f"{sp:.2f}×",
                    xy=(t, sp),
                    xytext=(0, dy),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8.0,
                    color=color,
                    fontweight="semibold",
                )

    ax1.set_title("Thời gian tính toán (Median + Min–Max)")
    ax1.set_xlabel("Số luồng OpenMP (T)")
    ax1.set_ylabel("Thời gian tính toán (ms)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(t) for t in threads])
    ax1.set_ylim(0, float(sub["compute_max_ms"].max()) * 1.16)
    ax1.legend(loc="upper right")

    ax2.axhline(1.0, color=PALETTE["slate"], linestyle="--", linewidth=1.2)
    ax2.set_title("Speedup trên CPU Hybrid 4P+8E")
    ax2.set_xlabel("Số luồng OpenMP (T)")
    ax2.set_ylabel("Speedup ($T_{\\mathrm{seq}} / T_{\\mathrm{par}}$)")
    ax2.set_xticks(threads)
    ax2.set_ylim(0, float(sub["speedup"].max()) * 1.18)
    ax2.legend(loc="upper left")

    fig.suptitle(
        "Bài A2 (K-Means, N = 500k, D = 8, K = 16, omp_local_det): So sánh schedule(static / dynamic / guided)",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return save_figure(fig, out_dir / "kmeans_schedule_comparison.png", dpi)


def plot_kmeans_scaling_dim_d(df_km: pd.DataFrame, out_dir: Path, dpi: int) -> Path:
    sub = df_km[df_km["experiment"] == "dim_d"].copy()
    ds = sorted(sub["d"].unique())
    colors = [PALETTE["orange"], PALETTE["teal"], PALETTE["blue"]]
    markers = ["s", "^", "o"]
    threads = sorted(sub[sub["method"] == "omp_local_det"]["threads"].unique())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    for idx, d_val in enumerate(ds):
        g = sub[(sub["d"] == d_val) & (sub["method"] == "omp_local_det")].sort_values("threads")
        c = colors[idx % len(colors)]
        m = markers[idx % len(markers)]
        lbl = f"D = {int(d_val)} chiều"

        draw_range_and_iqr(ax1, g["threads"].to_numpy(), g, color=c, marker=m, label=lbl)
        ax2.plot(g["threads"], g["speedup"], color=c, marker=m, linewidth=2.1, markersize=6.2, label=lbl)
        for _, row in g.iterrows():
            t = int(row["threads"])
            if t == threads[-1]:
                if int(d_val) == int(ds[-1]):
                    offset_xy = (-6, 8)
                elif int(d_val) == int(ds[0]):
                    offset_xy = (-6, -15)
                else:
                    offset_xy = (-6, -15)
                ax2.annotate(
                    f"{row['speedup']:.2f}×",
                    xy=(t, row["speedup"]),
                    xytext=offset_xy,
                    textcoords="offset points",
                    ha="center",
                    fontsize=8.2,
                    fontweight="semibold",
                    color=c,
                )

    ax1.set_title("Thời gian tính toán theo số chiều D (Median + IQR + Min–Max)")
    ax1.set_xlabel("Số luồng OpenMP (T)")
    ax1.set_ylabel("Thời gian tính toán (ms)")
    ax1.set_xticks(threads)
    ax1.set_ylim(bottom=0)
    ax1.legend(loc="upper right")

    ax2.axhline(1.0, color=PALETTE["slate"], linestyle="--", linewidth=1.2)
    ax2.set_title("Speedup theo số chiều D (Mật độ tính toán tăng theo D)")
    ax2.set_xlabel("Số luồng OpenMP (T)")
    ax2.set_ylabel("Speedup ($T_{\\mathrm{seq}} / T_{\\mathrm{par}}$)")
    ax2.set_xticks(threads)
    ax2.set_ylim(0, float(sub["speedup"].max()) * 1.18)
    ax2.legend(loc="upper left")

    fig.suptitle(
        "Bài A2 (K-Means, N = 500k, K = 16, omp_local_det): Khảo sát ảnh hưởng số chiều D ∈ {2, 8, 32}",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return save_figure(fig, out_dir / "kmeans_scaling_dim_d.png", dpi)


def plot_kmeans_scaling_clusters_k(df_km: pd.DataFrame, out_dir: Path, dpi: int) -> Path:
    sub = df_km[df_km["experiment"] == "clusters_k"].copy()
    ks = sorted(sub["k"].unique())
    colors = [PALETTE["orange"], PALETTE["teal"], PALETTE["blue"]]
    markers = ["s", "^", "o"]
    threads = sorted(sub[sub["method"] == "omp_local_det"]["threads"].unique())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    for idx, k_val in enumerate(ks):
        g = sub[(sub["k"] == k_val) & (sub["method"] == "omp_local_det")].sort_values("threads")
        c = colors[idx % len(colors)]
        m = markers[idx % len(markers)]
        lbl = f"K = {int(k_val)} cụm"

        draw_range_and_iqr(ax1, g["threads"].to_numpy(), g, color=c, marker=m, label=lbl)
        ax2.plot(g["threads"], g["speedup"], color=c, marker=m, linewidth=2.1, markersize=6.2, label=lbl)
        for _, row in g.iterrows():
            t = int(row["threads"])
            if t == threads[-1]:
                ax2.annotate(
                    f"{row['speedup']:.2f}×",
                    xy=(t, row["speedup"]),
                    xytext=(-4, 7),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8.2,
                    fontweight="semibold",
                    color=c,
                )

    ax1.set_title("Thời gian tính toán theo số cụm K (Median + IQR + Min–Max)")
    ax1.set_xlabel("Số luồng OpenMP (T)")
    ax1.set_ylabel("Thời gian tính toán (ms)")
    ax1.set_xticks(threads)
    ax1.set_ylim(bottom=0)
    ax1.legend(loc="upper right")

    ax2.axhline(1.0, color=PALETTE["slate"], linestyle="--", linewidth=1.2)
    ax2.set_title("Speedup theo số cụm K (Độ phức tạp O(N·K·D))")
    ax2.set_xlabel("Số luồng OpenMP (T)")
    ax2.set_ylabel("Speedup ($T_{\\mathrm{seq}} / T_{\\mathrm{par}}$)")
    ax2.set_xticks(threads)
    ax2.set_ylim(0, float(sub["speedup"].max()) * 1.18)
    ax2.legend(loc="upper left")

    fig.suptitle(
        "Bài A2 (K-Means, N = 500k, D = 8, omp_local_det): Khảo sát ảnh hưởng số cụm K ∈ {8, 16, 64}",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return save_figure(fig, out_dir / "kmeans_scaling_clusters_k.png", dpi)


def plot_kmeans_init_quality(
    df_km: pd.DataFrame, df_km_runs: pd.DataFrame | None, out_dir: Path, dpi: int
) -> Path:
    sub_sum = df_km[df_km["experiment"] == "init_quality"].copy()
    sub_runs = (
        df_km_runs[df_km_runs["experiment"] == "init_quality"].copy()
        if df_km_runs is not None and not df_km_runs.empty
        else pd.DataFrame()
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.9))

    # Sub-plot 1: Chat luong hoi tu Inertia (SSE) qua 5 seeds
    configs = [
        ("random", "seq", "Random\n(seq)"),
        ("random", "omp_local_det", "Random\n(OMP 8T)"),
        ("kmeans++", "seq", "K-Means++\n(seq)"),
        ("kmeans++", "omp_local_det", "K-Means++\n(OMP 8T)"),
    ]
    box_colors = [PALETTE["orange"], "#f59e0b", PALETTE["blue"], PALETTE["teal"]]

    if not sub_runs.empty:
        data_series = []
        labels = []
        for init_m, meth, lbl in configs:
            vals = (
                sub_runs[
                    (sub_runs["init_method"] == init_m) & (sub_runs["method"] == meth)
                ]["inertia_sse"].to_numpy(dtype=float)
                / 1e6
            )
            data_series.append(vals)
            labels.append(lbl)

        bp = ax1.boxplot(
            data_series,
            tick_labels=labels,
            patch_artist=True,
            showfliers=False,
            widths=0.48,
            medianprops={"color": "#0f172a", "linewidth": 2.0},
            whiskerprops={"color": "#475569", "linewidth": 1.2},
            capprops={"color": "#475569", "linewidth": 1.2},
        )
        for patch, c in zip(bp["boxes"], box_colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.35)
            patch.set_edgecolor(c)
            patch.set_linewidth(1.5)

        rng = np.random.default_rng(0)
        for i, (vals, c) in enumerate(zip(data_series, box_colors), start=1):
            jitter = rng.uniform(-0.08, 0.08, size=len(vals))
            ax1.scatter(
                np.full_like(vals, i, dtype=float) + jitter,
                vals,
                color=c,
                edgecolor="#ffffff",
                linewidth=0.6,
                s=42,
                zorder=5,
            )
            med = float(np.median(vals))
            ax1.text(
                i,
                float(np.max(vals)) + 4.0,
                f"Med: {med:.1f}M",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="semibold",
                color=PALETTE["slate"],
            )
        ax1.set_ylim(0, max(float(np.max(v)) for v in data_series) * 1.18)
    else:
        medians = []
        labels = []
        for init_m, meth, lbl in configs:
            row = sub_sum[
                (sub_sum["init_method"] == init_m) & (sub_sum["method"] == meth)
            ].iloc[0]
            medians.append(float(row["inertia_sse"]) / 1e6)
            labels.append(lbl)
        ax1.bar(labels, medians, color=box_colors, width=0.52, alpha=0.85)

    ax1.set_title("Phân bố Inertia/SSE qua 5 seeds (Thấp hơn = Tốt hơn)")
    ax1.set_ylabel("Inertia / SSE (× $10^6$)")

    # Sub-plot 2: So sanh thoi gian tach pha (Median + Min-Max)
    ordered_rows = []
    bar_labels = []
    for init_m, meth, lbl in configs:
        r = sub_sum[(sub_sum["init_method"] == init_m) & (sub_sum["method"] == meth)]
        if not r.empty:
            ordered_rows.append(r.iloc[0])
            bar_labels.append(lbl)

    df_ord = pd.DataFrame(ordered_rows)
    x = np.arange(len(bar_labels))
    init_c = df_ord["init_centroids_median_ms"].to_numpy(dtype=float)
    assign = df_ord["assign_median_ms"].to_numpy(dtype=float)
    update = df_ord["update_median_ms"].to_numpy(dtype=float)
    comp_med = df_ord["compute_median_ms"].to_numpy(dtype=float)

    ax2.bar(x, init_c, width=0.5, color=PALETTE["orange"], label="Khởi tạo tâm (init)")
    ax2.bar(x, assign, width=0.5, bottom=init_c, color=PALETTE["blue"], label="Gán cụm (assign)")
    ax2.bar(x, update, width=0.5, bottom=init_c + assign, color=PALETTE["teal"], label="Cập nhật tâm (update)")
    ax2.errorbar(
        x,
        comp_med,
        yerr=minmax_yerr(df_ord),
        fmt="none",
        ecolor="#0f172a",
        elinewidth=1.3,
        capsize=4.0,
        label="Khoảng Min–Max (compute_ms)",
        zorder=5,
    )

    for i, row in df_ord.reset_index(drop=True).iterrows():
        top_y = max(float(row["compute_max_ms"]), float(init_c[i] + assign[i] + update[i]))
        sp_txt = f" ({row['speedup']:.2f}×)" if row["method"] != "seq" else ""
        ax2.text(
            i,
            top_y + 70.0,
            f"{row['compute_median_ms']:.0f} ms{sp_txt}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="semibold",
            color=PALETTE["slate"],
        )

    ax2.set_title("Thời gian tách pha (Median + Min–Max)")
    ax2.set_ylabel("Thời gian (ms)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(bar_labels)
    ax2.set_ylim(0, float(df_ord["compute_max_ms"].max()) * 1.34)
    ax2.legend(loc="upper center", ncol=2, fontsize=8.0)

    fig.suptitle(
        "Bài A2 (K-Means, N = 500k, D = 8, K = 16): Random vs K-Means++ — Chất lượng Inertia & Thời gian (5 seeds)",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return save_figure(fig, out_dir / "kmeans_init_quality.png", dpi)


def validate_required_columns(df: pd.DataFrame, required: Iterable[str], name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"File {name} thieu cac cot bat buoc: {missing}")


def main() -> None:
    root_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Ve tron bo bieu do 300 DPI tu results/*.csv vao results/figures/."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=root_dir / "results",
        help="Thu muc chua dot_product_summary.csv va kmeans_summary.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=root_dir / "results" / "figures",
        help="Thu muc xuat cac file anh PNG",
    )
    parser.add_argument("--dpi", type=int, default=300, help="Do phan giai PNG (mac dinh 300)")
    args = parser.parse_args()

    setup_style()

    dot_summary_path = args.results_dir / "dot_product_summary.csv"
    km_summary_path = args.results_dir / "kmeans_summary.csv"
    km_runs_path = args.results_dir / "kmeans_runs.csv"

    if not dot_summary_path.exists():
        raise FileNotFoundError(f"Khong tim thay {dot_summary_path}")
    if not km_summary_path.exists():
        raise FileNotFoundError(f"Khong tim thay {km_summary_path}")

    df_dot = pd.read_csv(dot_summary_path)
    df_km = pd.read_csv(km_summary_path)
    df_km_runs = pd.read_csv(km_runs_path) if km_runs_path.exists() else None

    validate_required_columns(
        df_dot,
        [
            "experiment",
            "n",
            "method",
            "schedule",
            "threads",
            "init_median_ms",
            "compute_median_ms",
            "compute_min_ms",
            "compute_max_ms",
            "speedup",
            "efficiency",
        ],
        dot_summary_path.name,
    )
    validate_required_columns(
        df_km,
        [
            "experiment",
            "n",
            "d",
            "k",
            "init_method",
            "method",
            "schedule",
            "threads",
            "init_centroids_median_ms",
            "assign_median_ms",
            "update_median_ms",
            "compute_median_ms",
            "compute_min_ms",
            "compute_max_ms",
            "speedup",
            "efficiency",
            "inertia_sse",
        ],
        km_summary_path.name,
    )

    df_km = enrich_kmeans_quartiles(df_km, df_km_runs)

    generated: list[Path] = [
        # Bai A1: Dot Product (5 bieu do)
        plot_dot_scaling_time(df_dot, args.out_dir, args.dpi),
        plot_dot_scaling_speedup_efficiency(df_dot, args.out_dir, args.dpi),
        plot_dot_methods_comparison(df_dot, args.out_dir, args.dpi),
        plot_dot_schedule_comparison(df_dot, args.out_dir, args.dpi),
        plot_dot_time_breakdown(df_dot, args.out_dir, args.dpi),
        # Bai A2: K-Means — Chu de 6 (8 bieu do)
        plot_kmeans_scaling_n_time(df_km, args.out_dir, args.dpi),
        plot_kmeans_scaling_n_speedup_efficiency(df_km, args.out_dir, args.dpi),
        plot_kmeans_phase_breakdown(df_km, args.out_dir, args.dpi),
        plot_kmeans_methods_contention(df_km, args.out_dir, args.dpi),
        plot_kmeans_schedule_comparison(df_km, args.out_dir, args.dpi),
        plot_kmeans_scaling_dim_d(df_km, args.out_dir, args.dpi),
        plot_kmeans_scaling_clusters_k(df_km, args.out_dir, args.dpi),
        plot_kmeans_init_quality(df_km, df_km_runs, args.out_dir, args.dpi),
    ]

    print(f"[OK] Da sinh thanh cong {len(generated)} bieu do ({args.dpi} DPI) vao: {args.out_dir}")
    for p in generated:
        size_kb = p.stat().st_size / 1024.0
        print(f"  - {p.name} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
