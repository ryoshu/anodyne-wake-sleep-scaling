"""Generate publication-quality figures for Geometric Wake-Sleep Scaling & Belief Revision."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.dpi": 180,
        }
    )


def make_fig1_wake_sleep(ws_data: dict, out_path: Path) -> None:
    methods = ws_data["methods"]
    cfg = ws_data["config"]

    palette = {
        "wake_sleep_250": ("#1b9e77", "-", "o", "Wake–Sleep (every 250)"),
        "wake_sleep_500": ("#2b8cbe", "-", "s", "Wake–Sleep (every 500)"),
        "online_c_inv": ("#7570b3", "--", "^", "Online $C^{-1}$-LoRA (no Sleep)"),
        "vr_whiten_lora": ("#e6ab02", "-.", "D", "VR-WhitenLoRA"),
        "rls_edit": ("#d95f02", ":", "v", "RLSEdit (IJCAI 2026)"),
    }

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), constrained_layout=True)

    # Panel (a): Sawtooth WT-PPL (log scale)
    ax = axes[0, 0]
    for m, (color, ls, marker, label) in palette.items():
        if m not in methods:
            continue
        ckpts = methods[m]["checkpoints"]
        xs = [c["B"] for c in ckpts]
        ys = [c["wikitext_ppl"] for c in ckpts]
        ax.plot(xs, ys, color=color, linestyle=ls, marker=marker, markersize=4.5, linewidth=2.0, label=label)
    ax.axhline(cfg["base_wikitext_ppl"], color="black", linestyle=":", linewidth=1.2, alpha=0.7, label=f"Base ({cfg['base_wikitext_ppl']:.2f})")
    ax.axhline(15.0, color="#1b9e77", linestyle="--", linewidth=1.0, alpha=0.55, label="Gate (PPL < 15.0)")
    ax.set_yscale("log")
    ax.set_title("(a) WikiText-2 Perplexity (Sawtooth Sleep Healing)")
    ax.set_xlabel("Sequential Edits (B)")
    ax.set_ylabel("Perplexity (log scale, lower is better)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)

    # Panel (b): Old50 Retention
    ax = axes[0, 1]
    for m, (color, ls, marker, label) in palette.items():
        if m not in methods:
            continue
        ckpts = [c for c in methods[m]["checkpoints"] if c["phase"] != "pre_sleep"]
        xs = [c["B"] for c in ckpts]
        ys = [c["old50_acc"] * 100.0 for c in ckpts]
        ax.plot(xs, ys, color=color, linestyle=ls, marker=marker, markersize=5, linewidth=2.0, label=label)
    ax.axhline(80.0, color="#1b9e77", linestyle="--", linewidth=1.0, alpha=0.55)
    ax.set_title("(b) Long-Horizon Retention (Edits 1–50)")
    ax.set_xlabel("Sequential Edits (B)")
    ax.set_ylabel("Old50 Canonical Recall (%)")
    ax.set_ylim(0, 105)

    # Panel (c): ARC-Easy Reasoning
    ax = axes[1, 0]
    for m, (color, ls, marker, label) in palette.items():
        if m not in methods:
            continue
        ckpts = [c for c in methods[m]["checkpoints"] if c["arc_easy"] is not None and c["phase"] != "pre_sleep"]
        xs = [c["B"] for c in ckpts]
        ys = [c["arc_easy"] * 100.0 for c in ckpts]
        ax.plot(xs, ys, color=color, linestyle=ls, marker=marker, markersize=5, linewidth=2.0, label=label)
    ax.axhline(cfg["base_arc_easy"] * 100.0, color="black", linestyle=":", linewidth=1.2, alpha=0.7, label=f"Base ({cfg['base_arc_easy']*100:.1f}%)")
    ax.set_title("(c) General Reasoning Preservation (ARC-Easy, N=200)")
    ax.set_xlabel("Sequential Edits (B)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(15, 80)

    # Panel (d): Unrelated Regressions (/100)
    ax = axes[1, 1]
    for m, (color, ls, marker, label) in palette.items():
        if m not in methods:
            continue
        ckpts = [c for c in methods[m]["checkpoints"] if c["phase"] != "pre_sleep"]
        xs = [c["B"] for c in ckpts]
        ys = [c["regs"] for c in ckpts]
        ax.plot(xs, ys, color=color, linestyle=ls, marker=marker, markersize=5, linewidth=2.0, label=label)
    ax.set_title("(d) Unrelated Knowledge Regressions (/100 Disjoint Facts)")
    ax.set_xlabel("Sequential Edits (B)")
    ax.set_ylabel("Regressions (lower is better)")
    ax.set_ylim(0, 82)

    fig.suptitle("Geometric Wake–Sleep Continual Editing (Llama-3.2-3B, Layers 6–10, B = 2,000)", fontsize=13, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_fig2_subspace(ws_data: dict, out_path: Path) -> None:
    ws250 = ws_data["methods"]["wake_sleep_250"]
    cum = ws250["cumulative_subspace"]
    diags = ws250["sleep_diagnostics"]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), constrained_layout=True)

    # Panel (a): Spectral energy breakdown (Top 10%, Mid 40%, Bottom 50%)
    ax = axes[0]
    wake_top = cum["wake_top10_energy"] * 100.0
    wake_bot = cum["wake_bottom50_energy"] * 100.0
    wake_mid = max(0.0, 100.0 - wake_top - wake_bot)

    sleep_top = cum["sleep_top10_energy"] * 100.0
    sleep_bot = cum["sleep_bottom50_energy"] * 100.0
    sleep_mid = max(0.0, 100.0 - sleep_top - sleep_bot)

    labels = ["Wake ($\\Delta W_{\\mathrm{wake}}$)\n2,000 Edits", "Sleep ($\\Delta W_{\\mathrm{sleep}}$)\n8 WikiText-2 Cycles"]
    x = np.arange(2)
    width = 0.5

    p1 = ax.bar(x, [wake_top, sleep_top], width, label="Top-10% Eigenspace of $C$", color="#d95f02")
    p2 = ax.bar(x, [wake_mid, sleep_mid], width, bottom=[wake_top, sleep_top], label="Mid-40% Eigenspace", color="#a6bddb")
    p3 = ax.bar(
        x,
        [wake_bot, sleep_bot],
        width,
        bottom=[wake_top + wake_mid, sleep_top + sleep_mid],
        label="Bottom-50% Eigenspace of $C$",
        color="#1b9e77",
    )

    ax.text(0, wake_bot / 2 + wake_top + wake_mid, f"{wake_bot:.1f}%", ha="center", va="center", color="white", fontweight="bold")
    ax.text(1, sleep_top / 2, f"{sleep_top:.1f}%\n(1,116×)", ha="center", va="center", color="white", fontweight="bold")
    ax.text(1, sleep_top + sleep_mid + sleep_bot / 2, f"{sleep_bot:.1f}%", ha="center", va="center", color="white", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Frobenius Energy Fraction (%)")
    ax.set_ylim(0, 108)
    ax.set_title(
        f"(a) Subspace Separation (1,205× $C$-Weighted Ratio)\n"
        f"Wake={cum['wake_c_weighted_ratio']:.3f} vs. Sleep={cum['sleep_c_weighted_ratio']:.1f}"
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False)

    # Panel (b): Per-cycle Wake-Sleep cosine overlap and key stability
    ax = axes[1]
    cycles = [d["B"] for d in diags]
    cos_vals = [d["abs_cosine_full"] for d in diags]
    key_cos = [d["probe_key_cosine_post_sleep"] for d in diags]

    ax.bar(cycles, cos_vals, width=120, color="#7570b3", alpha=0.85, label="$|\\cos(\\Delta W_{\\mathrm{wake}}, \\Delta W_{\\mathrm{sleep}})|$")
    ax.set_xlabel("Sleep Cycle Checkpoint (B)")
    ax.set_ylabel("Weight Cosine Overlap (lower = orthogonal)", color="#7570b3")
    ax.set_ylim(0, 0.005)
    ax.set_xticks(cycles)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(cycles, key_cos, color="#1b9e77", marker="o", linewidth=2.0, label="Post-Sleep Key Cosine")
    ax2.set_ylabel("Probe Key Stability (cosine)", color="#1b9e77")
    ax2.set_ylim(0.990, 1.001)
    ax.set_title("(b) Near-Orthogonal Updates & Key Stability Across 8 Sleep Cycles")

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_fig3_belief_rev(br_data: dict, out_path: Path) -> None:
    methods_order = ["online_c_inv", "online_c_inv_dd_085", "coord_dd_090", "coord_dd_unwrite_090", "rls_edit"]
    pretty = [
        "Online $C^{-1}$\n(no downdate)",
        "Per-Layer DD\n($\\tau=0.85$)",
        "Coord. DD\n(L6, $\\tau=0.90$)",
        "Coord. DD +\nUnwrite",
        "RLSEdit\n(IJCAI 2026)",
    ]
    mdata = [br_data["methods"][m] for m in methods_order]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), constrained_layout=True)

    # Panel (a): Belief Revision accuracy & background retention
    ax = axes[0]
    x = np.arange(len(methods_order))
    w = 0.2
    ax.bar(x - 1.5 * w, [m["latest_c_acc"] * 100 for m in mdata], w, label="Latest Belief C (%)", color="#1b9e77")
    ax.bar(x - 0.5 * w, [m["latest_beats_stale_logit"] * 100 for m in mdata], w, label="C > max(A, B) Logit (%)", color="#2b8cbe")
    ax.bar(x + 0.5 * w, [m["background_acc"] * 100 for m in mdata], w, label="Background / 500 (%)", color="#7570b3")
    ax.bar(x + 1.5 * w, [m["stale_ab_reversion"] * 100 for m in mdata], w, label="Stale A/B Reversion (%)", color="#d95f02")

    ax.set_xticks(x)
    ax.set_xticklabels(pretty)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 108)
    ax.set_title("(a) Belief Revision (50 $A \\to B \\to C$ Chains + 500 BG)")
    ax.legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.9)

    # Panel (b): Collateral Perplexity & Regressions
    ax = axes[1]
    ppls = [m["wikitext_ppl"] for m in mdata]
    regs = [m["regs"] for m in mdata]
    w2 = 0.35
    b1 = ax.bar(x - w2 / 2, ppls, w2, color="#e6ab02", label="WikiText-2 PPL (lower is better)")
    b2 = ax.bar(x + w2 / 2, regs, w2, color="#d95f02", label="Unrelated Reg / 100 (lower is better)")

    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5)
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{int(h)}", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels(pretty)
    ax.set_ylabel("Perplexity / Regressions")
    ax.set_ylim(0, 74)
    ax.set_title("(b) Collateral Fluency & Regressions (0 Guard Skips)")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True, framealpha=0.9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_fig4_gemma(gemma_ws: dict, out_path: Path) -> None:
    methods = gemma_ws["methods"]
    cfg = gemma_ws["config"]
    ws250 = methods["wake_sleep_250"]
    cum = ws250["cumulative_subspace"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9), constrained_layout=True)

    # (a) Gemma Sawtooth PPL
    ax = axes[0]
    for m, color, ls, marker, label in [
        ("wake_sleep_250", "#1b9e77", "-", "o", "Wake–Sleep (every 250)"),
        ("online_c_inv", "#7570b3", "--", "^", "Online $C^{-1}$-LoRA (no Sleep)"),
    ]:
        ckpts = methods[m]["checkpoints"]
        ax.plot([c["B"] for c in ckpts], [c["wikitext_ppl"] for c in ckpts], color=color, linestyle=ls, marker=marker, markersize=4.5, linewidth=2.0, label=label)
    ax.axhline(cfg["base_wikitext_ppl"], color="black", linestyle=":", linewidth=1.2, alpha=0.7, label=f"Base ({cfg['base_wikitext_ppl']:.2f})")
    ax.set_yscale("log")
    ax.set_title("(a) Gemma-2-2B WikiText-2 PPL (8.28× Lower)")
    ax.set_xlabel("Sequential Edits (B)")
    ax.set_ylabel("Perplexity (log scale)")
    ax.legend(loc="upper left", fontsize=8, frameon=True, framealpha=0.9)

    # (b) Gemma ARC-Easy & Mid50/Old50
    ax = axes[1]
    for m, color, ls, marker, label in [
        ("wake_sleep_250", "#1b9e77", "-", "o", "Wake–Sleep ARC-Easy"),
        ("online_c_inv", "#7570b3", "--", "^", "No-Sleep ARC-Easy"),
    ]:
        ckpts = [c for c in methods[m]["checkpoints"] if c["arc_easy"] is not None and c["phase"] != "pre_sleep"]
        ax.plot([c["B"] for c in ckpts], [c["arc_easy"] * 100.0 for c in ckpts], color=color, linestyle=ls, marker=marker, markersize=5, linewidth=2.0, label=label)
    ax.axhline(cfg["base_arc_easy"] * 100.0, color="black", linestyle=":", linewidth=1.2, alpha=0.7, label=f"Base ({cfg['base_arc_easy']*100:.1f}%)")
    ax.set_title("(b) Gemma-2-2B ARC-Easy (+9.0 pts at B=2,000)")
    ax.set_xlabel("Sequential Edits (B)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(45, 86)
    ax.legend(loc="lower left", fontsize=8, frameon=True, framealpha=0.9)

    # (c) Gemma Subspace Separation
    ax = axes[2]
    wt, wb = cum["wake_top10_energy"] * 100.0, cum["wake_bottom50_energy"] * 100.0
    wm = max(0.0, 100.0 - wt - wb)
    st, sb = cum["sleep_top10_energy"] * 100.0, cum["sleep_bottom50_energy"] * 100.0
    sm = max(0.0, 100.0 - st - sb)
    x = np.arange(2)
    ax.bar(x, [wt, st], 0.5, label="Top-10% of $C$", color="#d95f02")
    ax.bar(x, [wm, sm], 0.5, bottom=[wt, st], label="Mid-40%", color="#a6bddb")
    ax.bar(x, [wb, sb], 0.5, bottom=[wt + wm, st + sm], label="Bottom-50% of $C$", color="#1b9e77")
    ax.text(0, wb / 2 + wt + wm, f"{wb:.1f}%", ha="center", va="center", color="white", fontweight="bold")
    ax.text(1, st / 2, f"{st:.1f}%\n(737×)", ha="center", va="center", color="white", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["Wake\n(2,000 Edits)", "Sleep\n(8 Cycles)"])
    ax.set_ylabel("Frobenius Energy (%)")
    ax.set_ylim(0, 108)
    ax.set_title(f"(c) Subspace Split (2,383× $C$-Ratio, $|\\cos|={cum['abs_cosine_full']:.4f}$)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False, fontsize=8)

    fig.suptitle("Cross-Architecture Replication: Geometric Wake–Sleep on Gemma-2-2B ($d_{\\mathrm{in}}=9{,}216$, $B=2{,}000$)", fontsize=12, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_fig5_causal_and_factorial(causal: dict, fact_data: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), constrained_layout=True)

    # Panel (a): Causal spectral ablation (matched-norm forks from B=1,000 + cross-corpus C4)
    ax = axes[0]
    pre = causal["pre_sleep"]
    forks = causal["forks"]
    labels = ["Pre-Sleep\n(B=1,000)", "Low-Var\n(Bot-25%)", "Unconstr.\n(WT2)", "Random\n(25%)", "High-Var\n(Top-25%)", "Cross-Corpus\n(C4 Sleep)"]
    entries = [
        pre,
        forks["sleep_low_var"]["matched_norm"],
        forks["sleep_unconstrained"]["raw"],
        forks["sleep_random"]["matched_norm"],
        forks["sleep_high_var"]["matched_norm"],
        forks["sleep_cross_corpus_c4"]["raw"],
    ]
    x = np.arange(len(labels))
    w = 0.27
    ax.bar(x - w, [e["wt2_ppl"] for e in entries], w, color="#2b8cbe", label="WikiText-2 PPL")
    ax.bar(x, [e["c4_ppl"] for e in entries], w, color="#1b9e77", label="C4 Web-Text PPL")
    ax.bar(x + w, [e["kl_vs_base"] * 30.0 for e in entries], w, color="#d95f02", label="KL vs. Base (×30)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Perplexity / Scaled KL (lower is better)")
    ax.set_ylim(0, 41)
    ax.set_title("(a) Causal Spectral Ablation (Matched 25% Dim & Norm, B=1,000)")
    ax.legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.9)

    # Panel (b): 5x2 Baseline x Sleep Factorial (Full B=500 retention: No Sleep vs With Sleep)
    ax = axes[1]
    fact = fact_data["factorial"]
    ed_order = ["std_lora", "rls_edit", "beta_05", "vr_whiten_lora", "online_c_inv"]
    ed_labels = ["Std LoRA\n($\\beta=0$)", "RLSEdit\n(IJCAI '26)", "Dense\n($\\beta=0.5$)", "VR-Whiten\nLoRA", "Online $C^{-1}$\n($\\beta=1.0$)"]
    no_s = [fact[e]["no_sleep"]["all_edits_acc"] * 100.0 for e in ed_order]
    wi_s = [fact[e]["with_sleep"]["all_edits_acc"] * 100.0 for e in ed_order]
    x2 = np.arange(len(ed_order))
    w2 = 0.35
    b1 = ax.bar(x2 - w2 / 2, no_s, w2, color="#7570b3", alpha=0.85, label="Without Sleep (All 500)")
    b2 = ax.bar(x2 + w2 / 2, wi_s, w2, color="#1b9e77", label="With Sleep (2 Cycles, +10s)")
    for i, (v0, v1) in enumerate(zip(no_s, wi_s)):
        delta = v1 - v0
        color = "#d95f02" if delta < -1.0 else "#1b9e77"
        ax.text(x2[i] + w2 / 2, v1 + 1.2, f"{delta:+.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=color)
    ax.set_xticks(x2)
    ax.set_xticklabels(ed_labels, fontsize=8.5)
    ax.set_ylabel("Full-Stream Retention on All 500 Edits (%)")
    ax.set_ylim(60, 96)
    ax.set_title("(b) Baseline × Sleep Factorial (B=500): Retention Change")
    ax.legend(loc="lower right", fontsize=8, frameon=True, framealpha=0.9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_fig6_pareto_and_decomp(pareto_data: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.3), constrained_layout=True)

    # Panel (a): Matched-recovery Pareto frontier (WT2 PPL vs All-1,000 Retention)
    ax = axes[0]
    pre = pareto_data["pre_sleep"]
    par = pareto_data["pareto"]

    specs = [
        ("high_var", "#1b9e77", "-", "o", "High-Var (Top-25%, lr=2e-4)"),
        ("random", "#2b8cbe", "--", "s", "Random (25%, lr=2e-4)"),
        ("unconstrained", "#7570b3", "-.", "^", "Unconstrained (lr=2e-4)"),
        ("low_var_lr2e4", "#e6ab02", ":", "D", "Low-Var (Bot-25%, lr=2e-4)"),
        ("low_var_lr6e4", "#d95f02", "-", "v", "Low-Var (Bot-25%, lr=6e-4)"),
    ]
    for key, color, ls, marker, label in specs:
        pts = par[key]
        xs = [pre["wt2_ppl"]] + [p["wt2_ppl"] for p in pts]
        ys = [pre["all_acc"] * 100.0] + [p["all_acc"] * 100.0 for p in pts]
        ax.plot(xs, ys, color=color, linestyle=ls, marker=marker, markersize=5, linewidth=2.0, label=label)

    # Annotate matched-recovery endpoints around WT2 ~ 11.1
    hv_end = par["high_var"][-1]
    lv_end = par["low_var_lr6e4"][-1]
    ax.annotate(
        f"High-Var: {hv_end['all_acc']*100:.1f}%\n($\\|\\Delta W\\|=1.14$)",
        xy=(hv_end["wt2_ppl"], hv_end["all_acc"] * 100.0),
        xytext=(13.0, 86.2),
        arrowprops={"arrowstyle": "->", "color": "#1b9e77", "lw": 1.2},
        fontsize=8,
        color="#1b9e77",
        fontweight="bold",
    )
    ax.annotate(
        f"Low-Var: {lv_end['all_acc']*100:.1f}%\n($\\|\\Delta W\\|=8.65$, 7.6×)",
        xy=(lv_end["wt2_ppl"], lv_end["all_acc"] * 100.0),
        xytext=(13.5, 81.8),
        arrowprops={"arrowstyle": "->", "color": "#d95f02", "lw": 1.2},
        fontsize=8,
        color="#d95f02",
        fontweight="bold",
    )
    ax.invert_xaxis()
    ax.set_xlabel("Achieved WikiText-2 PPL (lower / right = stronger recovery)")
    ax.set_ylabel("Full-Stream Retention on All 1,000 Edits (%)")
    ax.set_ylim(80, 92)
    ax.set_title("(a) Matched-Recovery Pareto Frontier (B = 1,000)")
    ax.legend(loc="lower left", fontsize=7.8, frameon=True, framealpha=0.9)

    # Panel (b): Signed Parallel vs Perpendicular Decomposition
    ax = axes[1]
    dec = pareto_data["signed_decomposition"]
    groups = ["WT2 Sleep\n(Unconstrained)", "C4 Sleep\n(Cross-Corpus)"]
    x = np.arange(2)
    w = 0.2
    pre_vals = [pre["wt2_ppl"], pre["wt2_ppl"]]
    par_vals = [dec["unconstrained"]["parallel_only"]["wt2_ppl"], dec["cross_corpus_c4"]["parallel_only"]["wt2_ppl"]]
    perp_vals = [dec["unconstrained"]["perp_only"]["wt2_ppl"], dec["cross_corpus_c4"]["perp_only"]["wt2_ppl"]]
    full_vals = [dec["unconstrained"]["full"]["wt2_ppl"], dec["cross_corpus_c4"]["full"]["wt2_ppl"]]

    ax.bar(x - 1.5 * w, pre_vals, w, color="#999999", label="Pre-Sleep (24.90)")
    ax.bar(x - 0.5 * w, par_vals, w, color="#d95f02", label="Parallel Only ($\\Delta W_s^\\parallel$, 0% recovery)")
    ax.bar(x + 0.5 * w, perp_vals, w, color="#1b9e77", label="Perp Only ($\\Delta W_s^\\perp$, ~100% recovery)")
    ax.bar(x + 1.5 * w, full_vals, w, color="#2b8cbe", label="Full Sleep ($\\Delta W_s$)")

    for i in range(2):
        ax.text(x[i] - 0.5 * w, par_vals[i] + 0.5, f"{par_vals[i]:.2f}", ha="center", va="bottom", fontsize=8)
        ax.text(x[i] + 0.5 * w, perp_vals[i] + 0.5, f"{perp_vals[i]:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel("WikiText-2 Perplexity (lower is better)")
    ax.set_ylim(0, 30)
    ax.set_title("(b) Parallel Reversal vs. Perpendicular Compensation")
    ax.legend(loc="upper right", fontsize=7.8, frameon=True, framealpha=0.9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    _style()
    ws_path = Path("results/wake_sleep_b2000.json")
    br_path = Path("results/belief_revision.json")
    gemma_ws_path = Path("results/wake_sleep_gemma2b_b2000.json")
    causal_path = Path("results/causal_ablation_b1000.json")
    fact_path = Path("results/factorial_and_unified_b500.json")
    pareto_path = Path("results/pareto_and_decomp_b1000.json")
    fig_dir = Path("figures")

    if ws_path.exists():
        ws_data = json.loads(ws_path.read_text())
        make_fig1_wake_sleep(ws_data, fig_dir / "fig1_wake_sleep_scaling.png")
        make_fig2_subspace(ws_data, fig_dir / "fig2_subspace_separation.png")
        print("Saved fig1_wake_sleep_scaling.png and fig2_subspace_separation.png")

    if br_path.exists():
        br_data = json.loads(br_path.read_text())
        make_fig3_belief_rev(br_data, fig_dir / "fig3_belief_revision.png")
        print("Saved fig3_belief_revision.png")

    if gemma_ws_path.exists():
        gemma_ws = json.loads(gemma_ws_path.read_text())
        make_fig4_gemma(gemma_ws, fig_dir / "fig4_gemma_replication.png")
        print("Saved fig4_gemma_replication.png")

    if causal_path.exists() and fact_path.exists():
        make_fig5_causal_and_factorial(
            json.loads(causal_path.read_text()),
            json.loads(fact_path.read_text()),
            fig_dir / "fig5_causal_and_factorial.png",
        )
        print("Saved fig5_causal_and_factorial.png")

    if pareto_path.exists():
        make_fig6_pareto_and_decomp(
            json.loads(pareto_path.read_text()),
            fig_dir / "fig6_pareto_and_decomp.png",
        )
        print("Saved fig6_pareto_and_decomp.png")


if __name__ == "__main__":
    main()
