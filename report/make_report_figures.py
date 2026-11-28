"""Generate unified, high-legibility competition report figures.

Produces four full-width (2-panel) figures designed for zero-zoom legibility
inside report/QHorizon_2026_Report.pdf:
  1. figures/report_main_benchmark.png       (25-split scores + log-scale compute time)
  2. figures/report_encoding_diagnostics.png (Split-0 VQC loss + Kernel similarity spread)
  3. figures/report_scaling_and_data.png     (Exp 1 all 4 models + Exp 2 all 4 models)
  4. figures/report_moons_and_exp6.png       (768-pt make_moons boundaries + Exp 5/6 bars)

Run:
    MPLCONFIGDIR=/tmp/mpl .venv/bin/python report/make_report_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import PimaPreprocessor, load_pima
from src.evaluate import get_splits
from src.experiment_qkernel import make_moons_dataset
from src.model_logreg import make_model as make_logreg_model
from src.model_qkernel import (
    compute_kernel_matrix,
    kernel_stats,
    make_model as make_qkernel_model,
)
from src.model_vqc import make_model as make_vqc_model

RESULTS_DIR = REPO_ROOT / "results"
EXP_D_DIR = RESULTS_DIR / "experiments"
FIGURES_DIR = REPO_ROOT / "figures"

# Harmonious academic color palette shared across every report chart.
COL_LOGREG = "#475569"   # Slate
COL_RBF = "#6D28D9"      # Deep Indigo/Violet
COL_QK_ZZ = "#0E7C7B"    # Deep Teal
COL_VQC_ZZ = "#DC2626"   # Crimson
COL_ANGLE = "#2563EB"    # Royal Blue
COL_EXP6_A = "#D97706"   # Warm Amber
COL_EXP6_B = "#991B1B"   # Dark Maroon

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 9.8,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 8.6,
        "axes.edgecolor": "#94A3B8",
        "axes.linewidth": 0.8,
    }
)


def make_main_benchmark_figure() -> Path:
    """Create figures/report_main_benchmark.png from the six 25-split CSVs."""
    specs = [
        ("Logistic Regression", "logreg.csv", COL_LOGREG, False),
        ("RBF SVM", "rbf_svm.csv", COL_RBF, False),
        ("Quantum Kernel (ZZ)", "qkernel.csv", COL_QK_ZZ, False),
        ("VQC (ZZ, 2 layers)", "vqc_zz_25.csv", COL_VQC_ZZ, False),
        ("Quantum Kernel (Angle RY)*", "qkernel_angle.csv", COL_ANGLE, True),
        ("VQC (Angle RX, 2 layers)*", "vqc_angle_25.csv", COL_ANGLE, True),
    ]
    rows = []
    for label, fname, color, is_followup in specs:
        df = pd.read_csv(RESULTS_DIR / fname)
        rows.append(
            {
                "label": label,
                "color": color,
                "followup": is_followup,
                "bacc_m": float(df["balanced_accuracy"].mean()) * 100.0,
                "bacc_s": float(df["balanced_accuracy"].std(ddof=1)) * 100.0,
                "acc_m": float(df["accuracy"].mean()) * 100.0,
                "acc_s": float(df["accuracy"].std(ddof=1)) * 100.0,
                "time_m": float(df["train_time_sec"].mean()),
            }
        )

    fig, (ax_sc, ax_tm) = plt.subplots(
        1, 2, figsize=(11.4, 3.90), dpi=220, sharey=True,
        gridspec_kw={"width_ratios": [1.55, 1.0]}, layout="constrained",
    )

    y = np.array([6.2, 5.2, 4.2, 3.2, 1.3, 0.3])
    bar_h = 0.36

    for idx, r in enumerate(rows):
        yi = y[idx]
        hatch = "//" if r["followup"] else None
        b_lbl = "Balanced accuracy (mean ± SD)" if idx == 0 else None
        a_lbl = "Raw accuracy (mean ± SD)" if idx == 0 else None

        ax_sc.barh(
            yi + bar_h / 2, r["bacc_m"], height=bar_h, xerr=r["bacc_s"], capsize=3.5,
            color=r["color"], alpha=0.92, hatch=hatch, edgecolor="#1E293B" if hatch else "none",
            error_kw={"ecolor": "#111827", "elinewidth": 1.3}, label=b_lbl,
        )
        ax_sc.barh(
            yi - bar_h / 2, r["acc_m"], height=bar_h, xerr=r["acc_s"], capsize=3.0,
            color=r["color"], alpha=0.40, hatch=hatch, edgecolor="#334155" if hatch else "none",
            error_kw={"ecolor": "#475569", "elinewidth": 1.0}, label=a_lbl,
        )
        ax_sc.text(
            r["bacc_m"] + r["bacc_s"] + 0.8, yi + bar_h / 2,
            f"{r['bacc_m']:.1f}% ± {r['bacc_s']:.1f}%",
            va="center", ha="left", fontsize=8.8, fontweight="bold", color="#111827",
        )
        ax_sc.text(
            r["acc_m"] + r["acc_s"] + 0.8, yi - bar_h / 2,
            f"{r['acc_m']:.1f}%",
            va="center", ha="left", fontsize=8.3, color="#475569",
        )

        ax_tm.barh(
            yi, r["time_m"], height=0.52, color=r["color"],
            alpha=0.88 if not r["followup"] else 0.72, hatch=hatch,
            edgecolor="#1E293B" if hatch else "none",
        )
        t_str = f"{r['time_m']:.2f} s" if r["time_m"] < 10.0 else f"{r['time_m']:.1f} s ({r['time_m']/60:.1f} min)"
        ax_tm.text(
            r["time_m"] * 1.25, yi, t_str,
            va="center", ha="left", fontsize=8.8, fontweight="bold", color="#1E293B",
        )

    ax_sc.axvline(50.0, linestyle="--", linewidth=1.3, color="#64748B", label="Balanced floor (50.0%)")
    ax_sc.axvline(500.0 / 768.0 * 100.0, linestyle=":", linewidth=1.6, color="#DC2626", label="Majority accuracy floor (65.1%)")
    ax_sc.axhline(2.35, linestyle="-.", linewidth=1.0, color="#94A3B8")
    ax_tm.axhline(2.35, linestyle="-.", linewidth=1.0, color="#94A3B8")

    ax_sc.text(46.0, 6.76, "Planned Main Models", fontsize=8.6, fontweight="bold", color="#1E3A5F")
    ax_sc.text(46.0, 1.98, "Post-Exp 3 Follow-Ups (*)", fontsize=8.6, fontweight="bold", color="#1E3A5F")

    ax_sc.set_yticks(y)
    ax_sc.set_yticklabels([r["label"] for r in rows], fontweight="bold")
    ax_sc.set(
        xlabel="Score Across 25 Stratified Splits (%)",
        title="25-Split Classification Performance (8 Features / Qubits)",
        xlim=(45.0, 91.5),
        ylim=(-0.45, 7.15),
    )
    ax_sc.grid(axis="x", alpha=0.25)

    ax_tm.set_xscale("log")
    ax_tm.set(
        xlabel="Mean Tune + Fit Time per Split (s, log scale)",
        title="Compute Cost per Split (VQC ~1,600x Slower)",
        xlim=(0.08, 4500.0),
    )
    ax_tm.grid(axis="x", which="both", alpha=0.22)

    handles, labels = ax_sc.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside upper center", ncol=4,
        frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
    )

    out = FIGURES_DIR / "report_main_benchmark.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved {out}")
    return out


def make_encoding_diagnostics_figure() -> Path:
    """Create figures/report_encoding_diagnostics.png on Split-0 training data only."""
    X, y = load_pima()
    train_idx, _ = get_splits(X, y)[0]
    X_tr = PimaPreprocessor(n_features=8).fit_transform(X.iloc[train_idx], y[train_idx])
    y_tr = y[train_idx]

    vqc_zz = make_vqc_model(encoding="zz", n_layers=2, lr=0.02, epochs=20, random_state=42).fit(X_tr, y_tr)
    vqc_ang = make_vqc_model(encoding="angle", n_layers=2, lr=0.02, epochs=20, random_state=42).fit(X_tr, y_tr)

    zz_loss = list(vqc_zz.loss_history_)
    ang_loss = list(vqc_ang.loss_history_)
    epochs = np.arange(1, len(zz_loss) + 1)

    K_zz_1 = compute_kernel_matrix(X_tr, encoding="zz", reps=2, gamma=1.0, polish=True)
    K_zz_05 = compute_kernel_matrix(X_tr, encoding="zz", reps=2, gamma=0.5, polish=True)
    K_ang_1 = compute_kernel_matrix(X_tr, encoding="angle", reps=2, gamma=1.0, polish=True)

    st_zz1, st_zz05, st_ang1 = kernel_stats(K_zz_1), kernel_stats(K_zz_05), kernel_stats(K_ang_1)
    mask = ~np.eye(len(X_tr), dtype=bool)

    fig, (ax_loss, ax_hist) = plt.subplots(
        1, 2, figsize=(11.4, 3.85), dpi=220, layout="constrained"
    )

    coin_flip = float(np.log(2.0))
    ax_loss.axhline(coin_flip, linestyle=":", linewidth=1.7, color="#475569", label=f"Coin-flip loss (ln 2 = {coin_flip:.3f})")
    ax_loss.plot(
        epochs, zz_loss, marker="o", markersize=4.8, linewidth=2.4, color=COL_VQC_ZZ,
        label=f"ZZ Feature Map ({zz_loss[0]:.3f} -> {zz_loss[-1]:.3f})",
    )
    ax_loss.plot(
        epochs, ang_loss, marker="s", markersize=4.6, linewidth=2.4, color=COL_ANGLE,
        label=f"Simple Angle RX ({ang_loss[0]:.3f} -> {ang_loss[-1]:.3f})",
    )
    ax_loss.set(
        xlabel="Training Epoch (Mini-Batch Adam, Batch Size 32)",
        ylabel="Balanced Binary Cross-Entropy Loss",
        title="Why ZZ Underfit in VQC: Training Loss Over Epochs",
        xticks=[1, 5, 10, 15, 20], xlim=(0.5, 20.5), ylim=(0.55, 0.712),
    )
    ax_loss.grid(alpha=0.25)
    ax_loss.legend(loc="lower left", framealpha=0.95)

    bins = np.linspace(0.0, 1.0, 41)
    for arr, col, alpha_fill, lbl in (
        (K_zz_1[mask], COL_VQC_ZZ, 0.30, f"ZZ, gamma=1.0 (mean={st_zz1['mean']:.3f}, var={st_zz1['var']:.4f})"),
        (K_zz_05[mask], COL_QK_ZZ, 0.34, f"ZZ, gamma=0.5 [chosen 25/25] (mean={st_zz05['mean']:.3f}, var={st_zz05['var']:.4f})"),
        (K_ang_1[mask], COL_ANGLE, 0.28, f"Angle RY, gamma=1.0 (mean={st_ang1['mean']:.3f}, var={st_ang1['var']:.4f})"),
    ):
        ax_hist.hist(arr, bins=bins, density=True, histtype="stepfilled", alpha=alpha_fill, color=col, label=lbl)
        ax_hist.hist(arr, bins=bins, density=True, histtype="step", linewidth=1.5, color=col)

    ax_hist.annotate(
        "gamma = 1.0 collapse:\nmost pairs pile near 0",
        xy=(0.055, 11.5), xytext=(0.28, 12.0), fontsize=8.8, fontweight="bold", color="#991B1B",
        arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.4),
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FEF2F2", edgecolor="#FCA5A5", alpha=0.94),
    )
    ax_hist.set(
        xlabel="Pairwise Quantum State Overlap K(x_i, x_j)",
        ylabel="Probability Density",
        title="Why Tuning Saved Quantum Kernel: Off-Diagonal Spread",
        xlim=(0.0, 1.0),
    )
    ax_hist.grid(alpha=0.25)
    ax_hist.legend(loc="upper right", framealpha=0.95)

    out = FIGURES_DIR / "report_encoding_diagnostics.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"VQC loss: ZZ {zz_loss[0]:.4f}->{zz_loss[-1]:.4f}, Angle {ang_loss[0]:.4f}->{ang_loss[-1]:.4f}")
    print(f"Saved {out}")
    return out


def make_scaling_and_data_figure() -> Path:
    """Create figures/report_scaling_and_data.png combining Exp 1 and Exp 2 (all 4 models)."""
    fig, (ax_q, ax_n) = plt.subplots(1, 2, figsize=(11.4, 3.90), dpi=220, layout="constrained")

    # Left Panel: Exp 1 (4, 6, 8 columns, first 5 splits)
    exp1_models = [
        ("Logistic Regression", COL_LOGREG, "o", -0.15, ("exp1_logreg_q4.csv", "exp1_logreg_q6.csv", "logreg.csv")),
        ("RBF SVM", COL_RBF, "D", -0.05, ("exp1_rbf_svm_q4.csv", "exp1_rbf_svm_q6.csv", "rbf_svm.csv")),
        ("Quantum Kernel (ZZ)", COL_QK_ZZ, "s", +0.05, ("exp1_qkernel_q4.csv", "exp1_qkernel_q6.csv", "qkernel.csv")),
        ("VQC (ZZ)", COL_VQC_ZZ, "^", +0.15, ("experiments/exp1_vqc_q4_5ex.csv", "experiments/exp1_vqc_q6_5ex.csv", "vqc_zz_25.csv")),
    ]
    ks = np.array([4, 6, 8], dtype=float)
    for label, col, marker, offset, (f4, f6, f8) in exp1_models:
        dfs = [
            pd.read_csv(RESULTS_DIR / f4),
            pd.read_csv(RESULTS_DIR / f6),
            pd.read_csv(RESULTS_DIR / f8).iloc[:5],
        ]
        m = [float(d["balanced_accuracy"].mean()) * 100.0 for d in dfs]
        s = [float(d["balanced_accuracy"].std(ddof=1)) * 100.0 for d in dfs]
        ax_q.errorbar(
            ks + offset, m, yerr=s, marker=marker, markersize=6.0, linewidth=2.2,
            capsize=4, color=col, label=label,
        )

    ax_q.axhline(50.0, linestyle="--", linewidth=1.3, color="#64748B", label="Balanced floor (50.0%)")
    ax_q.text(
        6.0, 52.3,
        "ZZ kernel variance (gamma=1.0) drops 7.0x from 4q to 8q (0.0491 -> 0.0070)",
        ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#0F2942",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0FDFA", edgecolor="#99F6E4", alpha=0.95),
    )
    ax_q.set(
        xlabel="Top Clinical Columns Kept (= Qubits)",
        ylabel="Balanced Accuracy (%, First 5 Splits)",
        title="Experiment 1: Feature & Qubit Scaling (All 4 Models)",
        xticks=[4, 6, 8], xlim=(3.3, 8.7), ylim=(48.0, 83.5),
    )
    ax_q.grid(alpha=0.25)

    # Right Panel: Exp 2 (30, 60, 120, 200 training patients, 10 draws)
    sizes = [30, 60, 120, 200]
    x_idx = np.arange(len(sizes), dtype=float)
    rbf_all = pd.read_csv(RESULTS_DIR / "exp2_trainsize_rbf.csv")

    exp2_series = [
        (COL_LOGREG, "o", -0.09, [pd.read_csv(RESULTS_DIR / f"exp2_logreg_n{sz}.csv") for sz in sizes]),
        (COL_RBF, "D", -0.03, [rbf_all[rbf_all["n_train"] == sz] for sz in sizes]),
        (COL_QK_ZZ, "s", +0.03, [pd.read_csv(RESULTS_DIR / f"exp2_qkernel_n{sz}.csv") for sz in sizes]),
        (COL_VQC_ZZ, "^", +0.09, [pd.read_csv(EXP_D_DIR / f"exp2_vqc_n{sz}_10draws.csv") for sz in sizes]),
    ]
    for col, marker, offset, dfs in exp2_series:
        m = [float(d["balanced_accuracy"].mean()) * 100.0 for d in dfs]
        s = [float(d["balanced_accuracy"].std(ddof=1)) * 100.0 for d in dfs]
        ax_n.errorbar(
            x_idx + offset, m, yerr=s, marker=marker, markersize=6.0, linewidth=2.2,
            capsize=4, color=col,
        )

    ax_n.axhline(50.0, linestyle="--", linewidth=1.3, color="#64748B")
    ax_n.set(
        xlabel="Training Patients per Draw (Fixed 154-Patient Test Set)",
        ylabel="Balanced Accuracy (%, 10 Draws ± SD)",
        title="Experiment 2: Data Efficiency (All 4 Models)",
        xticks=x_idx, xticklabels=[str(s) for s in sizes], xlim=(-0.45, 3.45), ylim=(48.0, 78.0),
    )
    ax_n.grid(alpha=0.25)

    handles, labels = ax_q.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside upper center", ncol=5,
        frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
    )

    out = FIGURES_DIR / "report_scaling_and_data.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved {out}")
    return out


def make_moons_and_exp6_figure() -> Path:
    """Create figures/report_moons_and_exp6.png for 768-pt make_moons and Exp 6 VQC."""
    X_m, y_m = make_moons_dataset()
    train_idx, test_idx = get_splits(X_m, y_m)[0]
    prep = PimaPreprocessor(n_features=2, zero_as_missing_cols=()).fit(X_m[train_idx], y_m[train_idx])
    X_tr_scaled = prep.transform(X_m[train_idx])

    zz_df = pd.read_csv(RESULTS_DIR / "exp5_qkernel_moons.csv")
    lr_df = pd.read_csv(RESULTS_DIR / "exp5_logreg_moons.csv")
    zz_params = json.loads(str(zz_df.iloc[0]["best_params"]))
    lr_params = json.loads(str(lr_df.iloc[0]["best_params"]))

    zz_clf = make_qkernel_model(encoding="zz", **zz_params).fit(X_tr_scaled, y_m[train_idx])
    lr_clf = make_logreg_model(**lr_params).fit(X_tr_scaled, y_m[train_idx])

    fig, (ax_bnd, ax_bar) = plt.subplots(
        1, 2, figsize=(11.4, 3.95), dpi=220,
        gridspec_kw={"width_ratios": [1.0, 1.32]}, layout="constrained",
    )

    x0_min, x0_max = float(X_m[:, 0].min()) - 0.3, float(X_m[:, 0].max()) + 0.3
    x1_min, x1_max = float(X_m[:, 1].min()) - 0.3, float(X_m[:, 1].max()) + 0.3
    xx0, xx1 = np.meshgrid(np.linspace(x0_min, x0_max, 110), np.linspace(x1_min, x1_max, 110))
    grid_scaled = prep.transform(np.column_stack([xx0.ravel(), xx1.ravel()]))
    zz_scores = zz_clf.decision_function(grid_scaled).reshape(xx0.shape)
    lr_scores = lr_clf.decision_function(grid_scaled).reshape(xx0.shape)

    ax_bnd.contourf(xx0, xx1, (zz_scores > 0).astype(float), levels=[-0.5, 0.5, 1.5], colors=["#2563EB", "#D97706"], alpha=0.20)
    c_zz = ax_bnd.contour(xx0, xx1, zz_scores, levels=[0.0], colors=["#111827"], linewidths=2.3)
    c_lr = ax_bnd.contour(xx0, xx1, lr_scores, levels=[0.0], colors=["#334155"], linestyles="--", linewidths=1.9)

    for cls_val, col, lbl in ((0, "#2563EB", "Class 0 (test)"), (1, "#D97706", "Class 1 (test)")):
        tr_m, te_m = y_m[train_idx] == cls_val, y_m[test_idx] == cls_val
        ax_bnd.scatter(X_m[train_idx][tr_m, 0], X_m[train_idx][tr_m, 1], c=col, s=11, alpha=0.20, edgecolors="none")
        ax_bnd.scatter(X_m[test_idx][te_m, 0], X_m[test_idx][te_m, 1], c=col, s=26, alpha=0.95, edgecolors="white", linewidths=0.5, label=lbl)

    h_b, l_b = ax_bnd.get_legend_handles_labels()
    h_b.extend([c_zz.legend_elements()[0][0], c_lr.legend_elements()[0][0]])
    l_b.extend(["ZZ Kernel boundary", "Logistic Regression line"])
    ax_bnd.legend(h_b, l_b, loc="upper right", fontsize=8.0, framealpha=0.94)
    ax_bnd.set(
        xlabel="Artificial Moon Coordinate x0",
        ylabel="Artificial Moon Coordinate x1",
        title="Artificial make_moons (n = 768): Split-0 Boundaries",
        xlim=(x0_min, x0_max), ylim=(x1_min, x1_max),
    )
    ax_bnd.grid(alpha=0.22)

    # Right Panel: All 6 Exp 5 models + Exp 6 Runs A & B (horizontal bars for max legibility)
    bar_specs = [
        ("RBF SVM", RESULTS_DIR / "exp5_rbf_svm_moons.csv", COL_RBF, False),
        ("Quantum Kernel (ZZ)", RESULTS_DIR / "exp5_qkernel_moons.csv", COL_QK_ZZ, False),
        ("Quantum Kernel (Angle)", RESULTS_DIR / "exp5_qkernel_angle_moons.csv", COL_ANGLE, False),
        ("Logistic Regression", RESULTS_DIR / "exp5_logreg_moons.csv", COL_LOGREG, False),
        ("VQC (Angle RX)", EXP_D_DIR / "exp5_vqc_angle_moons768_5ex.csv", "#60A5FA", False),
        ("VQC (ZZ baseline)", EXP_D_DIR / "exp5_vqc_zz_moons768_5ex.csv", COL_VQC_ZZ, False),
        ("Exp 6A: VQC ZZ + Final Rot*", EXP_D_DIR / "exp6_vqc_zz_rot_moons768_5ex.csv", COL_EXP6_A, True),
        ("Exp 6B: VQC ZZ 100-200 Ep.*", EXP_D_DIR / "exp6_vqc_zz_long_moons768_5ex.csv", COL_EXP6_B, True),
    ]
    y_pos = np.array([8.1, 7.1, 6.1, 5.1, 4.1, 3.1, 1.2, 0.2])
    means, stds, cols, hatches, lbls = [], [], [], [], []
    for lbl, path, col, is_exp6 in bar_specs:
        d = pd.read_csv(path)
        means.append(float(d["balanced_accuracy"].mean()) * 100.0)
        stds.append(float(d["balanced_accuracy"].std(ddof=1)) * 100.0)
        cols.append(col)
        hatches.append("//" if is_exp6 else None)
        lbls.append(lbl)

    for idx in range(len(bar_specs)):
        ax_bar.barh(
            y_pos[idx], means[idx], height=0.60, xerr=stds[idx], capsize=3.5,
            color=cols[idx], alpha=0.90, hatch=hatches[idx],
            edgecolor="#1E293B" if hatches[idx] else "none",
            error_kw={"ecolor": "#111827", "elinewidth": 1.3},
        )
        ax_bar.text(
            means[idx] + stds[idx] + 0.9, y_pos[idx],
            f"{means[idx]:.1f}% ± {stds[idx]:.1f}%",
            va="center", ha="left", fontsize=8.5, fontweight="bold", color="#111827",
        )

    ax_bar.axvline(50.0, linestyle=":", linewidth=1.6, color="#DC2626")
    ax_bar.text(50.8, 8.62, "Chance floor (50.0%)", fontsize=8.0, fontweight="bold", color="#DC2626", va="center", ha="left")
    ax_bar.axhline(2.28, linestyle="-.", linewidth=1.1, color="#64748B")
    ax_bar.text(51.2, 1.88, "Post-Hoc Exp 6 (*)", fontsize=8.4, fontweight="bold", color="#9A3412")
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(lbls, fontweight="bold")
    ax_bar.set(
        xlabel="Balanced Accuracy Across 5 Splits (%)",
        title="Artificial make_moons (n = 768): Exp 5 & Exp 6 VQC",
        xlim=(45.0, 115.0),
        ylim=(-0.55, 9.05),
    )
    ax_bar.grid(axis="x", alpha=0.25)

    out = FIGURES_DIR / "report_moons_and_exp6.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved {out}")
    return out


def make_wiring_crop_figures() -> list[Path]:
    """Crop Layer-2 wiring diagrams cleanly while keeping qubit labels and Layer-1 continuation dots."""
    out_paths: list[Path] = []
    for src_name, dst_name in (
        ("wiring_default.png", "report_wiring_default.png"),
        ("wiring_chain.png", "report_wiring_chain.png"),
    ):
        src = FIGURES_DIR / "experiments" / src_name
        dst = FIGURES_DIR / dst_name
        im = Image.open(src).convert("RGB")
        px = im.load()

        # Find exact horizontal wire y-centers in the clean gap right of Layer 1 (x = 200).
        dark_ys = [y for y in range(110, 1275) if sum(px[200, y]) < 350]
        wire_centers: list[float] = []
        run: list[int] = []
        for y in dark_ys:
            if not run or y <= run[-1] + 4:
                run.append(y)
            else:
                wire_centers.append(sum(run) / len(run))
                run = [y]
        if run:
            wire_centers.append(sum(run) / len(run))

        y0, y1 = 98, 1286
        h_crop = y1 - y0
        left_strip = im.crop((68, y0, 182, y1))
        right_strip = im.crop((1568, y0, 3088, y1))

        gap_w = 42
        stitched = Image.new("RGB", (left_strip.width + gap_w + right_strip.width, h_crop), (255, 255, 255))
        stitched.paste(left_strip, (0, 0))
        stitched.paste(right_strip, (left_strip.width + gap_w, 0))

        draw = ImageDraw.Draw(stitched)
        gx0 = left_strip.width
        for wy in wire_centers:
            cy = int(round(wy - y0))
            for dx in (11, 21, 31):
                r = 3
                draw.ellipse((gx0 + dx - r, cy - r, gx0 + dx + r, cy + r), fill=(100, 116, 139))

        stitched.save(dst)
        print(f"Saved {dst} ({stitched.size})")
        out_paths.append(dst)
    return out_paths


if __name__ == "__main__":
    make_main_benchmark_figure()
    make_encoding_diagnostics_figure()
    make_scaling_and_data_figure()
    make_moons_and_exp6_figure()
    make_wiring_crop_figures()
