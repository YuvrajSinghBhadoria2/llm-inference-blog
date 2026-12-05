#!/usr/bin/env python3
"""Regenerate the Torchless blog figures in one clean editorial system.

Run from the blog post directory:
    python3 generate_figures.py
Outputs (300 dpi, white, Helvetica):
    assets/01_architecture.png
    assets/02_block_formats.png
    assets/03_budget.png
    assets/04_roofline.png
    assets/05_roofline_scatter.png   (new)
    assets/06_threads.png
    assets/07_spec_decode.png
    assets/08_parity.png             (new)

All numbers are the measured values already used in the post; no new claims.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
from matplotlib.ticker import PercentFormatter

OUT = Path("assets")
OUT.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Tokens
# --------------------------------------------------------------------------
INK = "#1A1A1A"
INK2 = "#333333"
MUTED = "#555555"
FAINT = "#777777"
RULE = "#CCCCCC"
GRID = "#EBEBEB"
BORDER = "#DED6CA"
PANEL = "#FAF8F4"
TRACK = "#EFECE6"
AMBER = "#E5A93B"
TERRA = "#C47451"
PLUM = "#9E5B74"
INDIGO = "#5B5091"
STONE = "#D5CBBF"
STONE_D = "#B9B4AB"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
})


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def title_block(fig, title, subtitle, x=0.05, y=0.965):
    fig.text(x, y, title, fontsize=15, fontweight="bold", color=INK, va="top", ha="left")
    fig.text(x, y - 0.048, subtitle, fontsize=9.5, color=FAINT, va="top", ha="left")


def footnote(fig, text, x=0.05, y=0.045):
    fig.text(x, y, text, fontsize=8.3, color=FAINT, va="bottom", ha="left", linespacing=1.5)


def clean_axes(ax, xgrid=False, ygrid=False):
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        if side == "left" and not ygrid:
            continue
        ax.spines[side].set_color(RULE)
        ax.spines[side].set_linewidth(0.8)
        ax.spines[side].set_visible(True)
    if xgrid:
        ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    if ygrid:
        ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=9.5, colors=MUTED)


def box(ax, x, y, w, h, head, sub, accent, fill=PANEL):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.002,rounding_size=0.010",
        linewidth=0.9, edgecolor=BORDER, facecolor=fill, zorder=2,
    ))
    ax.add_patch(Rectangle((x + 0.004, y + 0.009), 0.005, h - 0.018,
                           facecolor=accent, edgecolor="none", zorder=3))
    ax.text(x + w / 2, y + h * 0.66, head, ha="center", va="center",
            fontsize=10.2, fontweight="bold", color=INK, zorder=4)
    ax.text(x + w / 2, y + h * 0.26, sub, ha="center", va="center",
            fontsize=8.0, color="#5B5B5B", zorder=4)


def arrow(ax, x0, y0, x1, y1, color=STONE_D, lw=1.0, ms=9):
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms,
        linewidth=lw, color=color, shrinkA=0, shrinkB=0, zorder=1,
    ))


def report_overlaps(fig, name):
    """Report text-vs-text bounding-box collisions for one figure."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    for t in fig.findobj(match=matplotlib.text.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        try:
            bb = t.get_window_extent(renderer)
        except Exception:
            continue
        boxes.append((t.get_text().replace("\n", " / ")[:46], bb))
    hits = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i][1].overlaps(boxes[j][1]):
                hits.append((boxes[i][0], boxes[j][0]))
    print(f"{name}: ", "no text overlaps" if not hits else f"{len(hits)} overlap(s) -> {hits}")


def save(fig, name):
    report_overlaps(fig, name)
    path = OUT / name
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"  wrote {path} ({path.stat().st_size:,} bytes)")


# --------------------------------------------------------------------------
# 01 — architecture
# --------------------------------------------------------------------------
def fig_architecture():
    fig = plt.figure(figsize=(9.5, 6.0))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    title_block(fig, "One token, end to end",
                "The C decode path, and what happens inside each of the 24 transformer blocks.")
    ax.text(0.05, 0.862, "DECODE PATH", fontsize=8.8, color=FAINT, va="bottom")
    ax.text(0.405, 0.862, "INSIDE ONE TRANSFORMER BLOCK", fontsize=8.8, color=FAINT, va="bottom")

    left = [
        ("Input token", "t", STONE_D),
        ("Embedding row", "Q8_0 / Q4_0 · 49,152 × 2,048", AMBER),
        ("Transformer block × 24", "dim 2,048 · 24 layers", INDIGO),
        ("Final RMSNorm", "F32 · 2,048", STONE_D),
        ("LM head", "Q8_0 / Q4_0 · 2,048 × 49,152", AMBER),
        (r"argmax $\rightarrow$ next token", "t + 1", PLUM),
    ]
    lx, lw = 0.05, 0.245
    top, bh, gap = 0.835, 0.076, 0.037
    step = bh + gap
    for i, (head, sub, accent) in enumerate(left):
        y = top - i * step - bh
        fill = "#F4F1EB" if i in (0, len(left) - 1) else PANEL
        box(ax, lx, y, lw, bh, head, sub, accent, fill=fill)
        if i > 0:
            arrow(ax, lx + lw / 2, top - (i - 1) * step - bh - 0.002,
                  lx + lw / 2, y + bh + 0.002)

    # expand arrow from the block level to the right panel
    block_y = top - 2 * step - bh
    arrow(ax, lx + lw + 0.004, block_y + bh / 2, 0.400, block_y + bh / 2,
          color=STONE_D, lw=1.0, ms=10)
    ax.text((lx + lw + 0.400) / 2, block_y + bh / 2 + 0.014, "expand",
            fontsize=8.3, color=FAINT, ha="center", va="bottom")

    # panel
    px, py, pw, ph = 0.405, 0.145, 0.555, 0.715
    ax.add_patch(FancyBboxPatch(
        (px, py), pw, ph, boxstyle="round,pad=0.004,rounding_size=0.014",
        linewidth=0.9, edgecolor=BORDER, facecolor="none",
        linestyle=(0, (4, 3)), zorder=1,
    ))

    right = [
        ("RMSNorm (attention)", "F32 · attn_norm", STONE_D),
        ("Fused QKV projection", "Q8_0 / Q4_0 · 32 heads · head_dim 64", AMBER),
        ("RoPE + GQA + Wo", "softmax · output projection · residual", PLUM),
        ("RMSNorm (FFN)", "F32 · ffn_norm", STONE_D),
        ("Fused gate/up + SiLU", r"Q8_0 / Q4_0 · 2,048 $\rightarrow$ 8,192", AMBER),
        ("Down + residual", r"8,192 $\rightarrow$ 2,048", AMBER),
    ]
    rx, rw = 0.425, 0.515
    rtop, rbh, rgap = 0.815, 0.073, 0.035
    rstep = rbh + rgap
    for i, (head, sub, accent) in enumerate(right):
        y = rtop - i * rstep - rbh
        box(ax, rx, y, rw, rbh, head, sub, accent)
        if i > 0:
            arrow(ax, rx + rw / 2, rtop - (i - 1) * rstep - rbh - 0.002,
                  rx + rw / 2, y + rbh + 0.002)

    footnote(
        fig,
        "Q8_0 / Q4_0 weights are dequantised on the fly  ·  F32 norms  ·  ~120 dispatches per token\n"
        "Contiguous in-place KV cache; QKV and gate/up share one dispatch. ~1,000 lines of C + AVX2 intrinsics.",
        y=0.030,
    )
    save(fig, "01_architecture.png")


# --------------------------------------------------------------------------
# 02 — block formats
# --------------------------------------------------------------------------
def fig_block_formats():
    fig = plt.figure(figsize=(9.5, 4.89))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    title_block(fig, "Two block formats, one idea",
                "Every 32 consecutive weights carry their own fp16 scale; nothing is dequantised into a copy.")
    ax.plot([0.505, 0.505], [0.13, 0.87], color=GRID, lw=0.9)

    # ---- Q8_0 panel
    ax.text(0.05, 0.835, "Q8_0", fontsize=13, fontweight="bold", color=INK, va="top")
    ax.text(0.05, 0.798, "34 bytes per 32 weights", fontsize=9.3, color=FAINT, va="top")

    y, h = 0.585, 0.100
    ax.add_patch(Rectangle((0.05, y), 0.022, h, facecolor=AMBER, edgecolor="none"))
    cell_w = 0.01135
    for i in range(32):
        ax.add_patch(Rectangle((0.078 + i * cell_w, y), cell_w, h,
                               facecolor=INDIGO, edgecolor="white", linewidth=0.5))
    ax.text(0.061, y + h + 0.020, "fp16\nscale", ha="center", va="bottom",
            fontsize=8.3, color=MUTED, linespacing=1.25)
    ax.text(0.078 + 32 * cell_w / 2, y + h + 0.020, "32 × int8 weights",
            ha="center", va="bottom", fontsize=8.8, color=MUTED)
    ax.plot([0.078, 0.078 + 32 * cell_w], [y - 0.014, y - 0.014], color=STONE_D, lw=0.9)
    ax.plot([0.078, 0.078], [y - 0.014, y - 0.024], color=STONE_D, lw=0.9)
    ax.plot([0.078 + 32 * cell_w, 0.078 + 32 * cell_w], [y - 0.014, y - 0.024],
            color=STONE_D, lw=0.9)
    ax.text(0.078 + 32 * cell_w / 2, y - 0.030, "32 B", ha="center", va="top",
            fontsize=8.5, color=MUTED)

    ax.text(0.05, 0.445, "2 B scale  +  32 B int8  =  34 B", fontsize=10.5, color=INK2)
    ax.text(0.05, 0.345, r"$w_i \;=\; d \cdot q_i$", fontsize=14, color=INK)
    ax.text(0.05, 0.255, "1.0625 bytes / weight    ·    8.5 bits / weight",
            fontsize=9.3, color=MUTED)
    ax.text(0.05, 0.180, "Signed int8 dot; one float multiply per block.",
            fontsize=8.3, color=FAINT)

    # ---- Q4_0 panel
    ax.text(0.545, 0.835, "Q4_0", fontsize=13, fontweight="bold", color=INK, va="top")
    ax.text(0.545, 0.798, "18 bytes per 32 weights", fontsize=9.3, color=FAINT, va="top")

    ax.add_patch(Rectangle((0.545, y), 0.022, h, facecolor=AMBER, edgecolor="none"))
    bytes_w = 0.02355
    for i in range(16):
        x = 0.568 + i * bytes_w
        ax.add_patch(Rectangle((x, y), bytes_w, h, facecolor="#8C82B8",
                               edgecolor="white", linewidth=0.6))
        ax.add_patch(Rectangle((x, y), bytes_w, h / 2, facecolor=INDIGO,
                               edgecolor="white", linewidth=0.6))
    ax.text(0.556, y + h + 0.020, "fp16\nscale", ha="center", va="bottom",
            fontsize=8.3, color=MUTED, linespacing=1.25)
    ax.text(0.568 + 16 * bytes_w / 2, y + h + 0.020,
            "16 packed bytes = 32 × 4-bit weights",
            ha="center", va="bottom", fontsize=8.8, color=MUTED)
    ax.plot([0.568, 0.568 + 16 * bytes_w], [y - 0.014, y - 0.014], color=STONE_D, lw=0.9)
    ax.plot([0.568, 0.568], [y - 0.014, y - 0.024], color=STONE_D, lw=0.9)
    ax.plot([0.568 + 16 * bytes_w, 0.568 + 16 * bytes_w],
            [y - 0.014, y - 0.024], color=STONE_D, lw=0.9)
    ax.text(0.568 + 16 * bytes_w / 2, y - 0.030, "16 B", ha="center", va="top",
            fontsize=8.5, color=MUTED)

    ax.text(0.545, 0.445, "2 B scale  +  16 B nibbles  =  18 B", fontsize=10.5, color=INK2)
    ax.text(0.545, 0.345, r"$w_i \;=\; d \cdot (\mathrm{nibble}_i - 8)$", fontsize=14, color=INK)
    ax.text(0.545, 0.255, "0.5625 bytes / weight    ·    4.5 bits / weight",
            fontsize=9.3, color=MUTED)
    ax.text(0.545, 0.180, "Two signed nibbles per byte; no correction sum.",
            fontsize=8.3, color=FAINT)

    footnote(
        fig,
        "Both paths dequantise on the fly and use a signed int8 dot. Q4_0 expands each byte into two\n"
        r"signed nibbles first with a 128$\rightarrow$256-bit shuffle, so it needs no correction term.",
        y=0.030,
    )
    save(fig, "02_block_formats.png")


# --------------------------------------------------------------------------
# 03 — byte budget
# --------------------------------------------------------------------------
def fig_budget():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.5, 4.75), gridspec_kw={"width_ratios": [1.38, 1]}
    )
    fig.subplots_adjust(left=0.145, right=0.965, top=0.795, bottom=0.195, wspace=0.40)
    title_block(fig, "Where the bytes go",
                "SmolLM2-1.7B, summed from the real GGUF tensor table, per decoded token.",
                x=0.075, y=0.945)

    comps = [
        ("FFN (`gate`, `up`, `down`)", 1.283457024, "70.6%", TERRA),
        ("Attention (`q`, `k`, `v`, `o`)", 0.320864256, "17.6%", AMBER),
        ("Embedding / LM head", 0.213909504, "11.8%", INDIGO),
        ("F32 RMSNorm weights", 0.000401408, "0.02%", STONE_D),
    ]
    labels = ["FFN\ngate · up · down", "Attention\nq · k · v · o",
              "Embedding / LM head", "F32 RMSNorm"]
    ys = [3, 2, 1, 0]
    ax1.barh(ys, [c[1] for c in comps], height=0.55,
             color=[c[3] for c in comps], zorder=2)
    ax1.set_yticks(ys)
    ax1.set_yticklabels(labels, fontsize=9.8, color=INK2)
    ax1.set_xlim(0, 1.62)
    for y, (_, val, share, _) in zip(ys, comps):
        txt = f"{val:.3f} GB  ·  {share}" if val >= 0.01 else "0.4 MB  ·  0.02%"
        ax1.text(val + 0.028, y, txt, va="center", ha="left", fontsize=9.2, color=INK2)
    ax1.set_xlabel("GB read per decoded token", fontsize=9.8, color=MUTED)
    ax1.set_title("(a)  Where the Q8_0 bytes go", loc="left", fontsize=11.5,
                  fontweight="bold", color=INK, pad=12)
    clean_axes(ax1, xgrid=True)

    ax2.bar([0, 1], [1.82, 0.96], width=0.52, color=[INDIGO, TERRA], zorder=2)
    ax2.text(0, 1.45, "1.82 GB", ha="center", va="center", fontsize=10.5,
             fontweight="bold", color="white", zorder=3)
    ax2.text(1, 0.68, "0.96 GB", ha="center", va="center", fontsize=10.5,
             fontweight="bold", color="white", zorder=3)
    ax2.text(0.5, 2.00, "1.89× fewer bytes", ha="center", va="bottom",
             fontsize=11, fontweight="bold", color=TERRA)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Q8_0", "Q4_0"], fontsize=10.2, color=INK2)
    ax2.set_ylim(0, 2.18)
    ax2.set_ylabel("GB per token", fontsize=9.8, color=MUTED)
    ax2.set_title("(b)  Total stream per token", loc="left", fontsize=11.5,
                  fontweight="bold", color=INK, pad=12)
    clean_axes(ax2, ygrid=True)

    footnote(
        fig,
        "Q4_0 halves every component because quantization is uniform; the FFN is 70.6% of the stream either way.\n"
        "F32 norms total 0.4 MB per token and stay F32 in both files.",
        x=0.075, y=0.045,
    )
    save(fig, "03_budget.png")


# --------------------------------------------------------------------------
# 04 — roofline
# --------------------------------------------------------------------------
def fig_roofline():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.61))
    fig.subplots_adjust(left=0.075, right=0.965, top=0.785, bottom=0.205, wspace=0.30)
    title_block(fig, "The memory wall, measured",
                "Batch-one decode streams the whole weight file once per token. Throughput is bandwidth, not FLOPs.",
                x=0.075, y=0.945)

    ax1.axhspan(18, 21, color=TRACK, zorder=0)
    ax1.axhline(18, color=STONE_D, lw=0.8, ls="--", zorder=1)
    ax1.axhline(21, color=STONE_D, lw=0.8, ls="--", zorder=1)
    ax1.text(1.0, 21.5, "measured DRAM read ceiling: 18–21 GB/s",
             ha="center", va="bottom", fontsize=8.6, color=MUTED)
    vals = [18.8, 15.9, 15.2]
    cols = [INDIGO, TERRA, STONE_D]
    ax1.bar([0, 1, 2], vals, width=0.55, color=cols, zorder=2)
    for x, v in zip([0, 1, 2], vals):
        ax1.text(x, v + 0.55, f"{v:.1f}", ha="center", va="bottom",
                 fontsize=10, fontweight="bold", color=INK2)
    ax1.set_xticks([0, 1, 2])
    ax1.set_xticklabels(["torchless\nQ8_0", "torchless\nQ4_0", "llama.cpp\nQ8_0"],
                        fontsize=9.5, color=INK2)
    ax1.set_ylim(0, 24)
    ax1.set_ylabel("effective GB/s", fontsize=9.8, color=MUTED)
    ax1.set_title("(a)  Effective streaming bandwidth", loc="left", fontsize=11.5,
                  fontweight="bold", color=INK, pad=12)
    clean_axes(ax1, ygrid=True)

    ax2.bar([0, 1], [10.31, 16.53], width=0.50, color=[INDIGO, TERRA], zorder=2)
    for x, v in zip([0, 1], [10.31, 16.53]):
        ax2.text(x, v + 0.35, f"{v:.2f}", ha="center", va="bottom",
                 fontsize=10, fontweight="bold", color=INK2)
    ax2.text(0.5, 18.45, "1.60× decode", ha="center", va="bottom",
             fontsize=11, fontweight="bold", color=TERRA)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Q8_0", "Q4_0"], fontsize=10.2, color=INK2)
    ax2.set_ylim(0, 20.5)
    ax2.set_ylabel("tokens / second", fontsize=9.8, color=MUTED)
    ax2.set_title("(b)  Decode throughput, 1.7B", loc="left", fontsize=11.5,
                  fontweight="bold", color=INK, pad=12)
    clean_axes(ax2, ygrid=True)

    footnote(
        fig,
        "Effective GB/s = decode tok/s × GB read per token. The ceiling comes from independent streaming reads on the same laptop.\n"
        "Q4_0 reads 1.89× fewer bytes but reaches a lower effective bandwidth, because nibble unpacking is compute-bound.",
        x=0.075, y=0.045,
    )
    save(fig, "04_roofline.png")


# --------------------------------------------------------------------------
# 05 — roofline scatter (new)
# --------------------------------------------------------------------------
def fig_roofline_scatter():
    fig, ax = plt.subplots(figsize=(9.5, 5.54))
    fig.subplots_adjust(left=0.095, right=0.965, top=0.795, bottom=0.185)
    title_block(fig, "Every engine sits on a bandwidth line",
                "Decode throughput versus bytes read per token; dashed lines are constant effective bandwidth.",
                x=0.095, y=0.945)

    xs = np.linspace(0.42, 2.98, 400)
    for bw, lx, ly in [(20, 1.02, 20.55), (15, 1.36, 15.55), (10, 2.04, 10.55)]:
        ax.plot(xs, bw / xs, color="#E3E3E3", lw=1.0, ls="--", zorder=1)
        ax.text(lx, ly, f"{bw} GB/s", fontsize=8.0, color="#A0A0A0",
                ha="left", va="bottom", zorder=2,
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white",
                          edgecolor="none", alpha=0.85))

    pts = [
        ("Q8_0 · 1.7B", 1.819, 10.31, INDIGO, (10, -16), "left"),
        ("Q4_0 · 1.7B", 0.963, 16.53, TERRA, (10, 4), "left"),
        ("llama.cpp · Q8_0", 1.819, 8.35, STONE_D, (10, -16), "left"),
        ("2B · Q8_0", 2.390, 7.00, PLUM, (10, 3), "left"),
        ("spec · γ = 2", 1.052, 10.98, AMBER, (-10, 8), "right"),
    ]
    for name, x, y, c, off, ha in pts:
        ax.scatter([x], [y], s=72, color=c, edgecolor="white", linewidth=0.9, zorder=3)
        ax.annotate(name, xy=(x, y), xytext=off, textcoords="offset points",
                    ha=ha, va="center", fontsize=9.4, fontweight="bold", color=c,
                    annotation_clip=False)

    ax.set_xlim(0.42, 3.00)
    ax.set_ylim(0, 22)
    ax.set_xlabel("bytes read per decoded token (GB)", fontsize=9.8, color=MUTED)
    ax.set_ylabel("decode throughput (tok/s)", fontsize=9.8, color=MUTED)
    clean_axes(ax, xgrid=True, ygrid=True)

    footnote(
        fig,
        "Iso-bandwidth lines: tok/s = GB/s ÷ bytes per token. Points are measured decode runs on the same laptop.\n"
        "The spec point counts bytes per accepted token (1.819 GB ÷ 1.73 tokens per round); it lands on the same family of lines.",
        x=0.095, y=0.045,
    )
    save(fig, "05_roofline_scatter.png")


# --------------------------------------------------------------------------
# 06 — threads
# --------------------------------------------------------------------------
def fig_threads():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.75))
    fig.subplots_adjust(left=0.075, right=0.965, top=0.785, bottom=0.195, wspace=0.44)
    title_block(fig, "Threads, and where the 1.16× comes from",
                "Decode is bandwidth-bound, so extra cores stop helping once the memory system saturates.",
                x=0.075, y=0.945)

    threads = ["1", "4", "6"]
    ours = [57.6, 120.9, 106.2]
    llama = [57.1, 104.5, 103.6]
    ratios = ["1.01×", "1.16×", "1.03×"]
    x = np.arange(3)
    w = 0.34
    ax1.bar(x - w / 2, ours, width=w, color=INDIGO, zorder=2)
    ax1.bar(x + w / 2, llama, width=w, color=STONE, zorder=2)
    for i in range(3):
        ax1.text(x[i] - w / 2, ours[i] + 2.0, f"{ours[i]:.1f}", ha="center", va="bottom",
                 fontsize=8.8, color=INK2)
        ax1.text(x[i] + w / 2, llama[i] + 2.0, f"{llama[i]:.1f}", ha="center", va="bottom",
                 fontsize=8.8, color=INK2)
        ax1.text(x[i], max(ours[i], llama[i]) + 8.5, ratios[i], ha="center", va="bottom",
                 fontsize=10, fontweight="bold",
                 color=INDIGO if ratios[i] == "1.16×" else MUTED)
    ax1.set_xticks(x)
    ax1.set_xticklabels(threads, fontsize=10.2, color=INK2)
    ax1.set_xlabel("threads", fontsize=9.8, color=MUTED)
    ax1.set_ylabel("tokens / second", fontsize=9.8, color=MUTED)
    ax1.set_ylim(0, 142)
    ax1.set_title("(a)  SmolLM2-135M Q8_0, same file", loc="left", fontsize=11.5,
                  fontweight="bold", color=INK, pad=12)
    ax1.legend(handles=[Patch(color=INDIGO, label="torchless"),
                        Patch(color=STONE, label="llama.cpp")],
               loc="upper left", frameon=False, fontsize=8.5, handlelength=0.9,
               borderaxespad=0.2)
    clean_axes(ax1, ygrid=True)

    shapes = ["cache-resident", "2B attention", "135M LM head", "DRAM stream"]
    vals = [1.25, 1.15, 0.95, 0.91]
    ys = [3, 2, 1, 0]
    cols = [INDIGO, INDIGO, STONE_D, STONE_D]
    ax2.barh(ys, [v - 0.8 for v in vals], left=0.8, height=0.48, color=cols, zorder=2)
    ax2.axvline(1.0, color=FAINT, lw=1.2, ls=":", zorder=3)
    for y, v in zip(ys, vals):
        ax2.text(v + 0.008, y, f"{v:.2f}×", va="center", ha="left",
                 fontsize=9.2, color=INK2)
    ax2.set_yticks(ys)
    ax2.set_yticklabels(shapes, fontsize=9.7, color=INK2)
    ax2.set_xlim(0.8, 1.32)
    ax2.set_xticks([0.8, 0.9, 1.0, 1.1, 1.2, 1.3])
    ax2.set_xlabel("torchless / ggml bandwidth, single thread", fontsize=9.3, color=MUTED)
    ax2.set_title("(b)  Isolated Q8_0 GEMV", loc="left", fontsize=11.5,
                  fontweight="bold", color=INK, pad=12)
    clean_axes(ax2, xgrid=True)

    footnote(
        fig,
        "Same file and prompt for the full-model runs; microbenchmark is one thread, no thread pool, so bars start at 0.8×.\n"
        "The 4-thread win is a systems result: persistent pool, spin-then-block barrier, fused QKV and gate/up dispatches.",
        x=0.075, y=0.045,
    )
    save(fig, "06_threads.png")


# --------------------------------------------------------------------------
# 07 — speculative decoding
# --------------------------------------------------------------------------
def fig_spec_decode():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.75))
    fig.subplots_adjust(left=0.075, right=0.925, top=0.785, bottom=0.195, wspace=0.44)
    title_block(fig, "Speculative decoding: exact, but the regime caps it",
                "A 135M draft proposes; a 1.7B target verifies in one batched weight pass. Greedy output stays token-identical.",
                x=0.075, y=0.945)

    gammas = ["2", "3", "4", "6"]
    tps = [10.98, 10.87, 9.24, 7.98]
    speed = ["1.24×", "1.23×", "1.13×", "0.98×"]
    x = np.arange(4)
    cmap = ["#9E5B74", "#B07A8E", "#C39AA8", "#D5B8C2"]
    ax1.bar(x, tps, width=0.56, color=cmap, zorder=2)
    for i, v in enumerate(tps):
        ax1.text(x[i], v - 0.72, speed[i], ha="center", va="top",
                 fontsize=9.2, fontweight="bold", color="white", zorder=3)
        ax1.text(x[i], v + 0.22, f"{v:.2f}", ha="center", va="bottom",
                 fontsize=9.2, color=INK2)
    ax1.axhline(8.83, color=FAINT, lw=1.0, ls="--", zorder=1)
    ax1.text(3.72, 8.83 + 0.18, "plain greedy 8.83", ha="right", va="bottom",
             fontsize=8.4, color=MUTED)
    ax1.set_xticks(x)
    ax1.set_xticklabels(gammas, fontsize=10.2, color=INK2)
    ax1.set_xlabel("draft length γ", fontsize=9.8, color=MUTED)
    ax1.set_ylabel("tokens / second", fontsize=9.8, color=MUTED)
    ax1.set_ylim(0, 12.9)
    ax1.set_title("(a)  Speculative decode throughput", loc="left", fontsize=11.5,
                  fontweight="bold", color=INK, pad=12)
    clean_axes(ax1, ygrid=True)

    acc = [70.3, 60.3, 46.9, 38.5]
    tok = [1.73, 2.21, 2.37, 2.46]
    ax2.bar(x, acc, width=0.55, color=AMBER, zorder=2)
    for i, v in enumerate(acc):
        ax2.text(x[i], v + 2.0, f"{v:.1f}%", ha="center", va="bottom",
                 fontsize=9.2, color=INK2)
    ax2.set_ylim(0, 80)
    ax2.set_ylabel("acceptance (%)", fontsize=9.8, color=MUTED)
    ax2.set_xticks(x)
    ax2.set_xticklabels(gammas, fontsize=10.2, color=INK2)
    ax2.set_xlabel("draft length γ", fontsize=9.8, color=MUTED)

    ax2b = ax2.twinx()
    ax2b.plot(x, tok, color=TERRA, lw=2.0, marker="o", markersize=4,
              markeredgecolor="white", markeredgewidth=0.8, zorder=4)
    for i, v in enumerate(tok):
        ax2b.annotate(f"{v:.2f}", xy=(x[i], v), xytext=(8, -10),
                      textcoords="offset points", ha="left", va="top",
                      fontsize=8.5, color=TERRA, fontweight="bold")
    ax2b.set_ylim(0, 3.0)
    ax2b.set_yticks([0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ax2b.set_ylabel("tokens / round", fontsize=9.8, color=MUTED)
    ax2b.tick_params(length=0, labelsize=9, colors=MUTED)
    for side in ("top", "left", "bottom"):
        ax2b.spines[side].set_visible(False)
    ax2b.spines["right"].set_color(RULE)
    ax2b.spines["right"].set_linewidth(0.8)

    ax2.set_title("(b)  Acceptance and round length", loc="left", fontsize=11.5,
                  fontweight="bold", color=INK, pad=12)
    clean_axes(ax2, ygrid=True)

    footnote(
        fig,
        "Plain greedy target on the same run is 8.83 tok/s; γ = 2 gives 1.24×. Acceptance decays with γ, and the batched verifier\n"
        "goes compute-bound past B ≈ 4. Run-to-run spread on this shared host is ~1.2–1.4×; parity is exact.",
        x=0.075, y=0.045,
    )
    save(fig, "07_spec_decode.png")


# --------------------------------------------------------------------------
# 08 — parity scorecard (new)
# --------------------------------------------------------------------------
def fig_parity():
    fig, ax = plt.subplots(figsize=(9.5, 5.01))
    fig.subplots_adjust(left=0.275, right=0.965, top=0.785, bottom=0.205)
    title_block(fig, "Greedy parity against libllama, per step",
                "Each reference token is fed back into the engine; the next-token argmax is compared.",
                x=0.05, y=0.945)

    rows = [
        ("SmolLM2-135M", 100.0, "64/64", "one near-tie, margin < 0.01", INDIGO),
        ("MiniCPM5-2B", 96.9, "62/64", "near-ties:\nsteps 17, 19", TERRA),
        ("Q4_0 vs llama.cpp", 100.0, "32/32", "same file, no near-ties", INDIGO),
        ("Speculative decode", 100.0, "64/64", "γ = 2, 3, 4, 6", INDIGO),
    ]
    ys = [3, 2, 1, 0]
    for y, (name, val, count, detail, color) in zip(ys, rows):
        ax.barh(y, val - 90, left=90, height=0.30, color="#ECEAF4", zorder=1)
        ax.scatter([val], [y], s=72, color=color, edgecolor="white",
                   linewidth=0.9, zorder=3)
        ax.text(val + 0.55, y + 0.02, count, ha="left", va="center",
                fontsize=9.6, fontweight="bold", color=color)
        ax.text(val + 0.55, y - 0.26, detail, ha="left", va="center",
                fontsize=8.0, color=FAINT, linespacing=1.2)

    ax.axvline(100, color=FAINT, lw=1.1, ls=":", zorder=2)
    ax.text(100.15, 3.52, "perfect parity", fontsize=8.4, color=MUTED,
            ha="left", va="bottom")
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=10, color=INK2)
    ax.set_xlim(89, 104.8)
    ax.set_ylim(-0.55, 3.65)
    ax.set_xticks([90, 95, 100])
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_xlabel("agreeing next-token argmax (%)", fontsize=9.8, color=MUTED)
    clean_axes(ax, xgrid=True)

    footnote(
        fig,
        "Per-step parity isolates next-token correctness from drift; free-running 64/64 is not claimed. The two 2B divergences are\n"
        "genuine low-margin near-ties (top-2 margins 0.123 and 0.081), not a logic error. Batched verify is bit-exact vs B single forwards.",
        x=0.05, y=0.045,
    )
    save(fig, "08_parity.png")


if __name__ == "__main__":
    fig_architecture()
    fig_block_formats()
    fig_budget()
    fig_roofline()
    fig_roofline_scatter()
    fig_threads()
    fig_spec_decode()
    fig_parity()
