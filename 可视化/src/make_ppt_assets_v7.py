"""
Generate v7 AA-Benchmark style color-coded ranked leapfrog bar charts:
  1. p24_aa_leapfrog_21.png      — 2.1 summary (sorted descending, white in-bar scores, blue leapfrog arc)
  2. p31_aa_leapfrog_21_22.png   — 2.1 + 2.2 cumulative ranked leaderboard (color-coded by route, nested leapfrog arcs)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, FancyArrowPatch, Patch

PROJECT_DIR = r"C:\Users\lidi1\Desktop\计算机视觉\大作业\project"
ASSETS_DIR = os.path.join(PROJECT_DIR, "ppt_assets")
os.makedirs(ASSETS_DIR, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_INK = "#14171A"
C_BODY = "#3D444D"
C_MUTED = "#6B7480"

# Distinct AA-inspired route palette (clean, editorial, high-contrast with white in-bar digits)
ROUTE_COLORS = {
    "2.1": {"final": "#1E4E8C", "base": "#86A8CF", "name": "2.1 传统全局 (HOG)"},
    "2.2": {"final": "#D16A47", "base": "#E8AA93", "name": "2.2 深度全局 (ResNet50)"},
    "3.1": {"final": "#2B8A56", "base": "#86C2A0", "name": "3.1 传统局部关键点"},
    "3.2": {"final": "#6B4C9A", "base": "#AE99CC", "name": "3.2 深度学习关键点"},
}


def draw_top_rounded_bar(ax, cx, height, width, color, rx, ry, zorder=3):
    """Draw a vertical bar with flat bottom at y=0 and smooth circular-looking top corners."""
    x0 = cx - width / 2.0
    x1 = cx + width / 2.0
    h = float(height)
    r_x = min(rx, width * 0.35)
    r_y = min(ry, h * 0.35)

    verts = [
        (x0, 0.0),
        (x1, 0.0),
        (x1, h - r_y),
        (x1, h),
        (x1 - r_x, h),
        (x0 + r_x, h),
        (x0, h),
        (x0, h - r_y),
        (x0, 0.0),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.LINETO,
        MplPath.LINETO,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.LINETO,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.CLOSEPOLY,
    ]
    patch = PathPatch(MplPath(verts, codes), facecolor=color, edgecolor="none", zorder=zorder)
    ax.add_patch(patch)


def draw_aa_leapfrog_leaderboard(entries, route_ids, out_name, figsize=(11.5, 4.35)):
    """
    Artificial Analysis style ranked vertical bar chart:
      - Dual panel: Vistel (left) | FIRE (right)
      - All entries sorted strictly DESCENDING left-to-right per dataset
      - Distinct color per route (lighter tint = baseline, saturated = final)
      - Bold white scores centered INSIDE each top-rounded bar
      - Color-matched smooth curved leapfrog arrows arching right -> left from baseline to final!
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, dpi=300, sharey=True)
    fig.patch.set_facecolor("white")

    n = len(entries)
    bw = 0.44 if n == 2 else 0.56
    xlim_pad = 0.78 if n == 2 else 0.62
    x_span = (n - 1) + 2 * xlim_pad
    y_max_lim = 148.0 if n > 2 else 132.0

    # Compute corner radii visually balanced in display space (each panel ~5.2 x 3.4 in)
    rx = 0.065 if n > 2 else 0.055
    ry = rx * (y_max_lim / x_span) * (5.2 / 3.3)

    for ax, ds_title, score_key in [
        (ax1, "Vistel（40 眼）", "score_v"),
        (ax2, "FIRE（41 眼）", "score_f"),
    ]:
        ax.set_facecolor("white")
        ax.set_title(ds_title, fontsize=12.5, fontweight="bold", color=C_INK, pad=10)
        ax.grid(axis="y", ls="--", alpha=0.32, color="#B8C2CE", zorder=0)
        ax.spines["left"].set_color("#DCE2EA")
        ax.spines["bottom"].set_color("#C5CDD8")
        ax.spines["bottom"].set_linewidth(1.1)

        # Sort descending left-to-right (highest score on left, tie-break final before base)
        ordered = sorted(entries, key=lambda e: (-e[score_key], 0 if e["is_final"] else 1))
        xs = np.arange(n, dtype=float)
        heights = [e[score_key] for e in ordered]

        for i, e in enumerate(ordered):
            rc = ROUTE_COLORS[e["route_id"]]
            col = rc["final"] if e["is_final"] else rc["base"]
            h = e[score_key]
            draw_top_rounded_bar(ax, xs[i], h, bw, col, rx=rx, ry=ry, zorder=3)
            # Crisp centered white score inside the bar (exact AA style!)
            ax.text(
                xs[i], h * 0.50, f"{h:.1f}",
                ha="center", va="center", fontsize=11.5 if n > 2 else 12.5,
                fontweight="bold", color="white", zorder=4,
            )

        # Build leapfrog jumps (baseline -> final) sorted by horizontal span ascending (inner below outer!)
        jumps = []
        for rid in route_ids:
            i_base = next((idx for idx, e in enumerate(ordered) if e["route_id"] == rid and not e["is_final"]), None)
            i_fin = next((idx for idx, e in enumerate(ordered) if e["route_id"] == rid and e["is_final"]), None)
            if i_base is not None and i_fin is not None and i_base != i_fin:
                jumps.append((abs(i_base - i_fin), rid, i_base, i_fin))
        jumps.sort(key=lambda t: t[0])

        for tier, (span, rid, i_from, i_to) in enumerate(jumps):
            col = ROUTE_COLORS[rid]["final"]
            x0, x1 = xs[i_from], xs[i_to]
            h0, h1 = heights[i_from], heights[i_to]
            gain = h1 - h0
            lo, hi = min(i_from, i_to), max(i_from, i_to)
            h_between = max(heights[lo : hi + 1])

            y0 = h0 + 2.8
            y1 = h1 + 2.8
            y_peak = h_between + 11.5 + tier * 20.5
            x_mid = 0.5 * (x0 + x1)
            # Quadratic Bezier control point for exact peak height at t=0.5
            y_ctrl = 2.0 * y_peak - 0.5 * (y0 + y1)

            curve_path = MplPath(
                [(x0, y0), (x_mid, y_ctrl), (x1, y1)],
                [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3],
            )
            arrow = FancyArrowPatch(
                path=curve_path,
                arrowstyle="-|>",
                mutation_scale=15,
                lw=2.5,
                color=col,
                zorder=6,
                shrinkA=0,
                shrinkB=0,
            )
            ax.add_patch(arrow)

            # True analytical peak of the asymmetric quadratic Bezier curve so label sits dead-center above peak!
            ts = np.linspace(0.0, 1.0, 200)
            bx = (1.0 - ts) ** 2 * x0 + 2.0 * (1.0 - ts) * ts * x_mid + ts ** 2 * x1
            by = (1.0 - ts) ** 2 * y0 + 2.0 * (1.0 - ts) * ts * y_ctrl + ts ** 2 * y1
            idx_pk = int(np.argmax(by))
            x_pk, y_pk = float(bx[idx_pk]), float(by[idx_pk])

            # Gain label cleanly floating above true highest point of the color-matched arc
            ax.text(
                x_pk, y_pk + 2.6, f"+{gain:.1f}%",
                ha="center", va="bottom", fontsize=10.5,
                fontweight="bold", color=col, zorder=7,
            )

        ax.set_xticks(xs)
        ax.set_xticklabels(
            [e["label"] for e in ordered],
            fontsize=10.2 if n > 2 else 11.2,
            fontweight="bold",
            color=C_INK,
        )
        ax.tick_params(axis="x", length=0, pad=7)
        ax.set_xlim(-xlim_pad, (n - 1) + xlim_pad)
        ax.set_ylim(0, y_max_lim)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.tick_params(axis="y", labelsize=9.8, colors=C_MUTED)

    ax1.set_ylabel("Top-1 准确率 (%)", fontsize=10.8, color=C_BODY)

    # Top centered compact legend showing route colors + light=base / dark=final cue
    legend_handles = [
        Patch(facecolor=ROUTE_COLORS[rid]["final"], edgecolor="none", label=ROUTE_COLORS[rid]["name"])
        for rid in route_ids
    ]
    legend_handles.append(
        Patch(facecolor="#B8C2CE", edgecolor="none", label="浅色为基线 · 深色为最终方案")
    )
    fig.legend(
        handles=legend_handles, frameon=False, loc="upper center",
        bbox_to_anchor=(0.51, 1.02), ncol=len(legend_handles), fontsize=10.0,
        handlelength=1.2, handleheight=0.9, columnspacing=1.8,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.92], w_pad=2.6)
    out_path = os.path.join(ASSETS_DIR, out_name)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET v7]", out_name)


if __name__ == "__main__":
    e_21 = [
        {"route_id": "2.1", "label": "2.1 HOG\n最终", "score_v": 100.0, "score_f": 87.8, "is_final": True},
        {"route_id": "2.1", "label": "2.1 HOG\n基线", "score_v": 77.5, "score_f": 41.5, "is_final": False},
    ]
    e_22 = [
        {"route_id": "2.2", "label": "2.2 ResNet\n最终", "score_v": 95.0, "score_f": 65.9, "is_final": True},
        {"route_id": "2.2", "label": "2.2 ResNet\n基线", "score_v": 80.0, "score_f": 46.3, "is_final": False},
    ]

    draw_aa_leapfrog_leaderboard(e_21, ["2.1"], "p24_aa_leapfrog_21.png")
    draw_aa_leapfrog_leaderboard(e_21 + e_22, ["2.1", "2.2"], "p31_aa_leapfrog_21_22.png")
    print("All v7 AA leapfrog charts generated!")
