#!/usr/bin/env python3
"""Draws the README figures (architecture diagram and charts) into images/.

    python3 tools/make_readme_figures.py [--preview DIR]

The numbers are the measured results quoted in the README; the headline chart
reads the benchmark result files named in HEADLINE_RESULTS. --preview also
writes PNG copies, for checking the SVGs without a browser.
"""

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "images"

# One look for every figure: a dark card, so it reads on GitHub's light and
# dark themes alike. Colors are the dataviz reference palette's dark-mode
# steps on its dark surface (first three categorical slots).
SURFACE = "#191919"
CARD_EDGE = "#2e2e2e"
PANEL = "#222222"
PANEL_EDGE = "#383838"
TEXT = "#efefef"
TEXT_2 = "#9c9c9c"
GRID = "#2c2c2c"
ARROW = "#6f6f6f"
BLUE = "#338ced"     # adopted / CPU / primary
ORANGE = "#e76624"   # second CPU series
NVIDIA = "#76b900"   # CUDA, everywhere
AQUA = "#00a888"     # shared code
MUTED = "#5a5a5a"    # not adopted

plt.rcParams.update({
    "font.family": "Noto Sans",
    "svg.fonttype": "path",
    "text.color": TEXT,
    "axes.labelcolor": TEXT_2,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT,
    "axes.edgecolor": GRID,
    "font.size": 10.5,
})

HEADLINE_RESULTS = {
    "CPU, 1 thread": "readme-cpu1",
    "CPU, 16 threads": "readme-cpu16",
    "CUDA": "readme-cuda",
}


def card(fig, title, subtitle=None, footer=None, title_y=None):
    """Rounded dark card behind the whole figure, with title and footnote."""
    w, h = fig.get_size_inches()
    fig.patch.set_alpha(0.0)
    fig.add_artist(FancyBboxPatch(
        (0.004, 0.004), 0.992, 0.992, transform=fig.transFigure,
        boxstyle="round,pad=0,rounding_size=0.018", mutation_aspect=w / h,
        facecolor=SURFACE, edgecolor=CARD_EDGE, linewidth=1.2, zorder=-10))
    top = title_y if title_y is not None else 1 - 0.32 / h
    fig.text(0.3 / w, top, title, fontsize=16, fontweight="bold", va="top")
    if subtitle:
        fig.text(0.3 / w, top - 0.36 / h, subtitle, fontsize=10.5, color=TEXT_2, va="top")
    if footer:
        fig.text(0.3 / w, 0.2 / h, footer, fontsize=8.5, color=TEXT_2, va="bottom")


def style_axes(ax):
    ax.set_facecolor("none")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="y", length=0, labelsize=10.5)
    ax.tick_params(axis="x", length=0, labelsize=9.5, colors=TEXT_2)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name, preview):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.svg", transparent=True)
    if preview:
        fig.savefig(Path(preview) / f"{name}.png", dpi=110, transparent=False,
                    facecolor="#ffffff")
    plt.close(fig)


# --------------------------------------------------------------------------
# Architecture diagram
# --------------------------------------------------------------------------

def box(ax, x, y, w, h, title, body, accent):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4",
                                facecolor=PANEL, edgecolor=PANEL_EDGE, linewidth=1.0, zorder=2))
    ax.add_patch(FancyBboxPatch((x + 1.2, y + h - 2.2), 3.2, 0.7,
                                boxstyle="round,pad=0,rounding_size=0.35",
                                facecolor=accent, edgecolor="none", zorder=3))
    ax.text(x + 1.2, y + h - 3.2, title, fontsize=11.5, fontweight="bold", va="top", zorder=3)
    ax.text(x + 1.2, y + h - 6.4, body, fontsize=9.2, color=TEXT_2, va="top",
            linespacing=1.45, zorder=3)


def arrow(ax, points, head=True):
    xs, ys = zip(*points)
    if len(points) > 2:
        ax.plot(xs[:-1], ys[:-1], color=ARROW, linewidth=1.4, solid_capstyle="round",
                solid_joinstyle="round", zorder=1)
    ax.add_patch(FancyArrowPatch(points[-2], points[-1],
                                 arrowstyle="-|>" if head else "-", mutation_scale=11,
                                 color=ARROW, linewidth=1.4, shrinkA=0, shrinkB=0.6, zorder=1))


def architecture(preview):
    fig = plt.figure(figsize=(12, 7.05))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 94)
    ax.axis("off")
    card(fig, "Architecture",
         "Scene preparation runs once on the CPU; the same scene and BVH then feed either backend.")

    ax.text(6, 79.2, "SCENE PREPARATION  ·  CPU, ONCE PER RUN", fontsize=8.8, color=TEXT_2,
            fontweight="bold")
    row1 = [(6, "Scene files", "JSON: camera, materials\nOBJ meshes"),
            (46, "Scene loader", "Boost.JSON, string_view\nOBJ parser, mesh reuse"),
            (86, "Scene", "flat sphere/triangle arrays\nhot/cold split, no virtuals"),
            (126, "BVH builder", "binned SAH, 16 bins\nparallel subtrees")]
    for x, t, b in row1:
        box(ax, x, 62, 28 if x == 126 else 32, 14, t, b, AQUA)
    for x0, x1 in ((38, 46), (78, 86), (118, 126)):
        arrow(ax, [(x0, 69), (x1, 69)])

    # Lanes.
    for x, label, color in ((4, "CPU BACKEND  ·  C++20 THREADS  ·  DOUBLE", BLUE),
                            (82, "CUDA BACKEND  ·  FLOAT  ·  ONE MEGAKERNEL", NVIDIA)):
        ax.add_patch(FancyBboxPatch((x, 34.5), 74, 20.5, boxstyle="round,pad=0,rounding_size=1.8",
                                    facecolor="none", edgecolor=color, linewidth=1.0,
                                    linestyle=(0, (4, 3)), alpha=0.85, zorder=0))
        ax.text(x + 2, 36.2, label, fontsize=8.6, color=TEXT_2, fontweight="bold")
    box(ax, 6, 39.5, 33, 13.5, "Tile queue", "16×16 tiles taken from\none atomic counter", BLUE)
    box(ax, 43, 39.5, 33, 13.5, "Worker threads × N", "path loop per sample\n32-byte BVH nodes", BLUE)
    box(ax, 84, 39.5, 33, 13.5, "Convert & upload", "float4 arrays, 64-byte\ntwo-child BVH nodes", NVIDIA)
    box(ax, 121, 39.5, 33, 13.5, "Megakernel", "1 thread per pixel, iterative\nbounces, batches of samples",
        NVIDIA)
    arrow(ax, [(39, 46.2), (43, 46.2)])
    arrow(ax, [(117, 46.2), (121, 46.2)])
    # BVH -> both lanes.
    arrow(ax, [(140, 62), (140, 58), (22.5, 58), (22.5, 53)])
    arrow(ax, [(100.5, 58), (100.5, 53)])
    ax.plot([140, 100.5], [58, 58], color=ARROW, linewidth=1.4, zorder=1)

    ax.text(6, 30.2, "OUTPUT & MEASUREMENT", fontsize=8.8, color=TEXT_2, fontweight="bold")
    row3 = [(6, "Image", "per-pixel linear RGB sums\nGPU: float4, one download"),
            (46, "Output", "gamma 2 (square root)\n8-bit PPM"),
            (86, "Stats JSON", "load, build, upload, kernel\nand output times, Mrays/s"),
            (126, "./bench", "fixed suite, medians\nreference check")]
    for x, t, b in row3:
        box(ax, x, 14.5, 28 if x == 126 else 32, 13.5, t, b, TEXT_2)
    arrow(ax, [(59.5, 39.5), (59.5, 32.5), (22, 32.5), (22, 28)])
    ax.plot([137.5, 59.5], [32.5, 32.5], color=ARROW, linewidth=1.4, zorder=1)
    ax.plot([137.5, 137.5], [39.5, 32.5], color=ARROW, linewidth=1.4, zorder=1)
    for x0, x1 in ((38, 46), (78, 86), (118, 126)):
        arrow(ax, [(x0, 21.2), (x1, 21.2)])

    # Shared RNG band.
    ax.add_patch(FancyBboxPatch((6, 3.6), 148, 7.6, boxstyle="round,pad=0,rounding_size=1.4",
                                facecolor="#1f2a27", edgecolor=AQUA, linewidth=1.0, zorder=2))
    ax.text(9, 8.9, "Shared by both backends:  PCG32, seeded per camera sample by hash(seed, pixel, sample)",
            fontsize=10.2, fontweight="bold", va="top", zorder=3)
    ax.text(9, 6.0, "One __host__ __device__ header, so the CPU and GPU draw the same numbers and trace the "
            "same paths. The image does not depend on thread count, tile size or batch size.",
            fontsize=9.2, color=TEXT_2, va="top", zorder=3)
    save(fig, "architecture", preview)


def path_loop(preview):
    fig = plt.figure(figsize=(12, 4.3))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 160 * 4.3 / 12)
    ax.axis("off")
    card(fig, "Path tracing loop",
         "Runs once per camera sample, the same way on the CPU and the GPU")
    box(ax, 6, 15, 27, 14, "Camera ray", "jittered in the pixel\nPCG32(seed, pixel, sample)", TEXT_2)
    box(ax, 40, 15, 27, 14, "Closest hit", "BVH traversal\nnearest t and primitive", AQUA)
    box(ax, 74, 15, 33, 14, "Scatter", "Lambertian: cosine-weighted\nmetal: mirror · glass: Fresnel", BLUE)
    box(ax, 114, 15, 40, 14, "Next ray", "throughput × surface color\norigin pushed off the surface",
        BLUE)
    for x0, x1 in ((33, 40), (67, 74), (107, 114)):
        arrow(ax, [(x0, 22), (x1, 22)])
    # Loop back.
    arrow(ax, [(134, 15), (134, 9), (53.5, 9), (53.5, 15)])
    ax.text(93.75, 5.2, "next bounce, up to --max-bounces", fontsize=9.2, color=TEXT_2, ha="center")
    # Path ends.
    ax.add_patch(FancyBboxPatch((40, 35), 67, 8.4, boxstyle="round,pad=0,rounding_size=1.4",
                                facecolor=PANEL, edgecolor=PANEL_EDGE, linewidth=1.0, zorder=2))
    ax.text(42.5, 40.9, "Path ends", fontsize=10.5, fontweight="bold", va="center", zorder=3)
    ax.text(42.5, 37.4, "miss: sky × throughput  ·  emitter: radiance × throughput  ·  limit: 0",
            fontsize=8.9, color=TEXT_2, va="center", zorder=3)
    arrow(ax, [(53.5, 29), (53.5, 35)])
    box(ax, 114, 33, 40, 12, "Pixel", "sum in linear RGB, ÷ samples\ngamma 2, 8-bit PPM", TEXT_2)
    arrow(ax, [(107, 39.2), (114, 39.2)])
    save(fig, "path_loop", preview)


def bytes_bar(ax, x, y, unit, fields, h=6.4):
    """Draws a row of fields, each (width in units of `unit`, label, color)."""
    for width, label, color in fields:
        w = width * unit
        ax.add_patch(FancyBboxPatch((x + 0.25, y), w - 0.5, h, boxstyle="round,pad=0,rounding_size=0.8",
                                    facecolor=color, edgecolor="none", zorder=2))
        ax.text(x + w / 2, y + h / 2, label, fontsize=8.4, ha="center", va="center",
                color="#101010" if color in (BLUE, NVIDIA, AQUA, "#b5e06a") else TEXT, zorder=3)
        x += w
    return x


def bvh_nodes(preview):
    height = 6.3
    fig = plt.figure(figsize=(12, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 160 * height / 12)
    ax.axis("off")
    card(fig, "BVH node layouts",
         "Same tree and same boxes in two memory layouts. One block is one 4-byte word, drawn to scale.")
    u = 9.25  # units per 4-byte word: 16 words span the card
    gray = "#4a4a4a"
    L, R = NVIDIA, "#b5e06a"

    ax.text(6, 66.5, "CPU node · 32 bytes", fontsize=10.5, fontweight="bold")
    ax.text(6, 63.4, "One box per node, so testing a child means loading that child first.",
            fontsize=8.9, color=TEXT_2)
    bytes_bar(ax, 6, 53.5, u, [(1, "min.x", BLUE), (1, "min.y", BLUE), (1, "min.z", BLUE),
                               (1, "left", gray), (1, "max.x", BLUE), (1, "max.y", BLUE),
                               (1, "max.z", BLUE), (1, "count", gray)])
    ax.text(6 + 8 * u + 4, 58.2, "Pop, load the node, load both children, test two boxes:",
            fontsize=8.9, color=TEXT_2, va="center")
    ax.text(6 + 8 * u + 4, 54.9, "two levels of dependent loads per step.", fontsize=8.9,
            color=TEXT, va="center", fontweight="bold")

    ax.text(6, 46.5, "GPU node · 64 bytes", fontsize=10.5, fontweight="bold")
    ax.text(6, 43.4, "Both children's boxes live in the parent: four float4 loads, then both tests run "
            "from registers. One level of dependent loads.", fontsize=8.9, color=TEXT_2)
    for k, (color, name) in enumerate(((L, "left child"), (R, "right child"))):
        x0 = 122 + k * 17
        ax.add_patch(FancyBboxPatch((x0, 45.9), 2.6, 2.6, boxstyle="round,pad=0,rounding_size=0.5",
                                    facecolor=color, edgecolor="none"))
        ax.text(x0 + 3.6, 47.2, name, fontsize=8.9, color=TEXT, va="center")
    bytes_bar(ax, 6, 33.5, u, [
        (1, "min.x", L), (1, "max.x", L), (1, "min.y", L), (1, "max.y", L),
        (1, "min.x", R), (1, "max.x", R), (1, "min.y", R), (1, "max.y", R),
        (1, "min.z", L), (1, "max.z", L), (1, "min.z", R), (1, "max.z", R),
        (1, "left", gray), (1, "right", gray), (1, "", PANEL), (1, "", PANEL)])
    for k, name in enumerate(("float4 left_xy", "float4 right_xy", "float4 z", "uint4 children")):
        x0 = 6 + k * 4 * u
        ax.plot([x0 + 0.8, x0 + 4 * u - 0.8], [31.4, 31.4], color=TEXT_2, linewidth=1.1)
        ax.text(x0 + 2 * u, 28.6, name, fontsize=8.8, color=TEXT_2, ha="center", va="center")

    ax.text(6, 21.0, "Child reference · 32 bits", fontsize=10.5, fontweight="bold")
    ax.text(6, 17.9, "Leaves get no node of their own: the parent's reference says where their "
            "primitives are.", fontsize=8.9, color=TEXT_2)
    bit = 16 * u / 32
    x = 6
    for bits, label, color in ((1, "leaf", NVIDIA), (7, "count", AQUA),
                               (24, "first primitive (leaf)  or  node index (interior)", gray)):
        w = bits * bit
        ax.add_patch(FancyBboxPatch((x + 0.25, 8.0), w - 0.5, 6.4,
                                    boxstyle="round,pad=0,rounding_size=0.8", facecolor=color,
                                    edgecolor="none", zorder=2))
        ax.text(x + w / 2, 11.2, label, fontsize=8.4 if bits > 1 else 7.2, ha="center",
                va="center", color="#101010" if color != gray else TEXT, zorder=3)
        x += w
    for pos, label in ((6 + bit / 2, "31"), (6 + bit * 1.5, "30"), (6 + bit * 7.5, "24"),
                       (6 + bit * 8.5, "23"), (6 + bit * 31.5, "0")):
        ax.text(pos, 5.6, label, fontsize=8, color=TEXT_2, ha="center", va="center")
    save(fig, "bvh_nodes", preview)


# --------------------------------------------------------------------------
# Range ("dumbbell") chart of speedups, shared by the CPU and GPU sections
# --------------------------------------------------------------------------

def speedup_ranges(name, title, subtitle, footer, rows, xlim, ticks, log, preview, accent=BLUE):
    n = len(rows)
    height = 1.55 + 0.42 * n
    fig = plt.figure(figsize=(10, height))
    ax = fig.add_axes([0.30, 0.62 / height, 0.62, 1 - 1.62 / height])
    style_axes(ax)
    card(fig, title, subtitle, footer)
    if log:
        ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{t:g}×" for t in ticks])
    ax.set_ylim(n - 0.4, -0.7)
    ax.axvline(1.0, color=TEXT_2, linewidth=1.2, linestyle=(0, (5, 3.5)), zorder=1)
    ax.text(1.0, -0.62, " 1× = no change", fontsize=8.5, color=TEXT_2, va="center")
    labels = []
    for i, (label, lo, hi, adopted, value) in enumerate(rows):
        color = accent if adopted else MUTED
        labels.append(label)
        if hi is not None and hi != lo:
            ax.plot([lo, hi], [i, i], color=color, linewidth=3.2, solid_capstyle="round", zorder=2)
            ends = [lo, hi]
        else:
            ends = [lo]
            hi = lo
        ax.scatter(ends, [i] * len(ends), s=62, color=color, edgecolors=SURFACE,
                   linewidths=2, zorder=3)
        x_label = max(hi, 1.0)
        ax.text(x_label * (1.12 if log else 1) + (0 if log else 0.012), i, "  " + value,
                fontsize=9.6, color=TEXT, va="center")
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels)
    # Legend.
    w = fig.get_size_inches()[0]
    lx = 1 - 3.4 / w
    ly = 1 - 0.47 / height
    states = [(accent, "adopted")] if all(r[3] for r in rows) else [(accent, "adopted"),
                                                                  (MUTED, "not adopted")]
    lx = 1 - (0.6 + 1.15 * len(states)) / w
    for k, (color, text) in enumerate(states):
        dx = k * 1.15 / w
        fig.add_artist(plt.Line2D([lx + dx], [ly], marker="o", markersize=8, color=color,
                                  markeredgecolor=SURFACE, transform=fig.transFigure))
        fig.text(lx + dx + 0.14 / w, ly, text, fontsize=9.5, color=TEXT, va="center")
    save(fig, name, preview)


def cpu_optimizations(preview):
    footer = ("Render time, median of 5 runs after a warm-up; images bit-identical to the build "
              "before. Apple M1 Pro, AppleClang 17, -O3.")
    big = [
        ("Release build (-O3)", 4.9, 11.4, True, "4.9–11.4×"),
        ("BVH, median split", 1.2, 311, True, "1.2–311×"),
        ("Tile multithreading (10 threads)", 6.29, 8.12, True, "6.3–8.1×"),
        ("Cheaper rays (the five changes below)", 1.35, 2.62, True, "1.35–2.62×"),
        ("Faster scene load + BVH build", 3.04, None, True, "3.0× end to end (bunny)"),
    ]
    speedup_ranges(
        "cpu_big_wins", "CPU: largest speedups",
        "Speedup of each change over the build before it, range across the benchmark scenes",
        footer, big, (0.85, 1400), [1, 2, 5, 10, 30, 100, 300], True, preview)
    small = [
        ("PCG32, seeded per sample", 0.99, 1.04, True, "0.99–1.04×"),
        ("Inline Vec3 / Ray in headers", 1.09, 1.39, True, "1.09–1.39×"),
        ("Flat arrays, no virtual calls", 1.035, 1.079, True, "1.04–1.08×"),
        ("Hit record for the final hit only", 0.975, None, True, "0.975×"),
        ("Baldwin–Weber triangle test", 1.01, 1.07, True, "1.01–1.07×"),
        ("32-byte float BVH nodes", 0.97, 1.02, True, "0.97–1.02×"),
    ]
    speedup_ranges(
        "cpu_per_ray", "CPU: cheaper rays",
        "Single-thread speedup of each change over the build before it, range across scenes",
        footer, small, (0.94, 1.47), [0.95, 1.0, 1.1, 1.2, 1.3, 1.4], False, preview)


def gpu_optimizations(preview):
    rows = [
        ("Block shape 8×16 (was 16×16)", 1.007, 1.032, True, "1.01–1.03×"),
        ("Register cap, 48 per thread", 0.966, 0.99, False, "0.97–0.99×"),
        ("32-byte nodes as 2 × float4", 0.94, 1.19, False, "0.94–1.19×"),
        ("64-byte two-child BVH nodes", 1.22, 1.28, True, "1.22–1.28×"),
        ("Read-only loads (__ldg)", 0.996, 1.005, False, "1.00×"),
        ("Persistent threads", 0.992, 1.029, False, "0.99–1.03×"),
    ]
    speedup_ranges(
        "gpu_optimizations", "Megakernel experiments",
        "Kernel speedup over the build before it, range across the three 1080p scenes",
        "Kernel time from cudaEvents, median of 5 runs after a warm-up, rounds interleaved. "
        "RTX 3070 (sm_86), CUDA 13.5.",
        rows, (0.9, 1.42), [0.9, 1.0, 1.1, 1.2, 1.3, 1.4], False, preview, accent=NVIDIA)


# --------------------------------------------------------------------------
# Single charts
# --------------------------------------------------------------------------

def bvh_scaling(preview):
    data = [("spheres-light", 12, 1.2), ("spheres-small", 24, 1.7), ("spheres-many", 474, 8.4),
            ("mesh-small", 2002, 59), ("mesh-teapot", 15707, 311)]
    fig = plt.figure(figsize=(10, 4.6))
    ax = fig.add_axes([0.09, 0.19, 0.86, 0.58])
    style_axes(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(axis="y", colors=TEXT_2, labelsize=9.5)
    card(fig, "BVH speedup grows with scene size",
         "Render time with brute force ÷ render time with the median-split BVH, one thread",
         "Images identical (sha256) to brute force. The bunny (288k triangles, about 2700×) was measured "
         "at a reduced size. Apple M1 Pro.")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(4, 40000)
    ax.set_ylim(0.7, 900)
    ax.xaxis.set_major_locator(FixedLocator([10, 100, 1000, 10000]))
    ax.set_xticklabels(["10", "100", "1,000", "10,000"])
    ax.yaxis.set_major_locator(FixedLocator([1, 3, 10, 30, 100, 300]))
    ax.set_yticklabels(["1×", "3×", "10×", "30×", "100×", "300×"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("primitives in the scene", fontsize=9.5)
    xs = [d[1] for d in data]
    ys = [d[2] for d in data]
    ax.plot(xs, ys, color=BLUE, linewidth=2, zorder=2)
    ax.scatter(xs, ys, s=70, color=BLUE, edgecolors=SURFACE, linewidths=2, zorder=3)
    for label, x, y in data:
        below = label == "spheres-light"
        ax.annotate(f"{label}  {y:g}×", (x, y), xytext=(10, -15) if below else (-8, 9),
                    textcoords="offset points", fontsize=9.5, ha="left" if below else "right",
                    color=TEXT)
    save(fig, "bvh_scaling", preview)


def thread_scaling(preview):
    threads = [1, 2, 4, 6, 8, 9, 10]
    series = [("mesh-bunny", [1.0, 1.99, 3.93, 5.89, 7.73, 7.98, 8.14], BLUE),
              ("spheres-small", [1.0, 1.95, 3.81, 5.57, 6.96, 7.06, 6.93], ORANGE)]
    fig = plt.figure(figsize=(10, 4.8))
    ax = fig.add_axes([0.08, 0.18, 0.78, 0.60])
    style_axes(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(axis="y", colors=TEXT_2, labelsize=9.5)
    card(fig, "Thread scaling",
         "Render speedup over one thread; 16×16 tiles handed out by an atomic counter",
         "Apple M1 Pro: 8 performance + 2 efficiency cores. Images are bit-identical for every "
         "thread count.")
    ax.set_xlim(0.6, 10.4)
    ax.set_ylim(0, 10.6)
    ax.set_xticks(threads)
    ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.set_yticklabels(["0×", "2×", "4×", "6×", "8×", "10×"])
    ax.set_xlabel("threads", fontsize=9.5)
    ax.plot([1, 10], [1, 10], color=TEXT_2, linewidth=1.2, linestyle=(0, (5, 3.5)))
    ax.text(9.7, 9.95, "ideal", fontsize=9, color=TEXT_2, ha="right", va="bottom")
    ax.axvspan(8.5, 10.4, color="#ffffff", alpha=0.035, linewidth=0)
    ax.text(9.45, 0.4, "efficiency\ncores", fontsize=8.5, color=TEXT_2, ha="center")
    for name, ys, color in series:
        ax.plot(threads, ys, color=color, linewidth=2, zorder=2)
        ax.scatter(threads, ys, s=46, color=color, edgecolors=SURFACE, linewidths=2, zorder=3)
        ax.text(10.55, ys[-1], f"{name}  {ys[-1]:.1f}×", fontsize=9.5, va="center",
                color=TEXT, clip_on=False)
    save(fig, "thread_scaling", preview)


def node_layout(preview):
    rows = [("kernel time", 149.4, 120.9), ("warp instructions", 28.67, 21.50),
            ("global load instructions", 2.50, 0.89), ("L1 sectors read", 6.99, 2.24),
            ("L1 misses to L2", 1.02, 0.96), ("DRAM read", 14.7, 14.2)]
    n = len(rows)
    height = 1.65 + 0.44 * n
    fig = plt.figure(figsize=(10, height))
    ax = fig.add_axes([0.25, 0.62 / height, 0.65, 1 - 1.72 / height])
    style_axes(ax)
    card(fig, "64-byte BVH nodes: Nsight Compute counters",
         "Bunny at 1080p, one 16-sample launch under Nsight Compute; after as a share of before",
         "The old node made the compiler pick an address per box plane: 12 scalar loads per node. "
         "RTX 3070, CUDA 13.5.")
    ax.set_xlim(0, 112)
    ax.set_ylim(n - 0.45, -0.75)
    ax.xaxis.set_major_locator(FixedLocator([0, 25, 50, 75, 100]))
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    # Data-to-display aspect, so bar ends round as circles.
    fig.canvas.draw()
    bbox = ax.get_window_extent()
    aspect = ((n - 0.45 + 0.75) / bbox.height) / (112 / bbox.width)
    bar_h = 0.34
    for i, (label, before, after) in enumerate(rows):
        share = 100 * after / before
        ax.add_patch(FancyBboxPatch((0, i - bar_h / 2), share, bar_h,
                                    boxstyle=f"round,pad=0,rounding_size={bar_h / 2 / aspect:.3f}",
                                    mutation_aspect=aspect, facecolor=NVIDIA, edgecolor="none",
                                    zorder=2))
        x_label = share + 1.2 if share < 90 else 101.2
        ax.text(x_label, i, f"{share - 100:+.0f}%", fontsize=9.8, va="center", color=TEXT)
    ax.axvline(100, color=TEXT_2, linewidth=1.2, linestyle=(0, (5, 3.5)), zorder=3)
    ax.text(98.8, -0.66, "before = 100%", fontsize=8.5, color=TEXT_2, ha="right", va="center")
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows])
    save(fig, "node_layout", preview)


def load_medians(label):
    files = sorted((ROOT / "benchmarks" / "results").glob(f"*_{label}.json"))
    if not files:
        raise SystemExit(f"no result file for label {label!r}")
    data = json.loads(files[-1].read_text())
    out = {}
    for case, result in data["cases"].items():
        runs = result["runs"]
        out[case] = statistics.median(r["render_s"] for r in runs)
    return out


def headline(preview):
    cases = [("spheres-1080p", "Spheres"), ("light-1080p", "Emissive spheres"),
             ("bunny-1080p", "Two bunnies, 288k triangles")]
    medians = {name: load_medians(label) for name, label in HEADLINE_RESULTS.items()}
    colors = {"CPU, 1 thread": MUTED, "CPU, 16 threads": BLUE, "CUDA": NVIDIA}
    fig = plt.figure(figsize=(10, 3.9))
    ax = fig.add_axes([0.24, 0.17, 0.70, 0.54])
    style_axes(ax)
    card(fig, "Render time at 1920×1080",
         "Same scenes and settings on each backend; log scale, lower is faster",
         "Median of 5 runs after a warm-up, render phase only. Ryzen 7 5800X (8 cores, 16 threads), "
         "RTX 3070, g++ 12.4, CUDA 13.5.")
    ax.set_xscale("log")
    ax.set_xlim(0.05, 400)
    ticks = [0.1, 1, 10, 100]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["0.1 s", "1 s", "10 s", "100 s"])
    ax.set_ylim(len(cases) - 0.5, -0.5)
    for i, (case, _) in enumerate(cases):
        values = [medians[b][case] for b in HEADLINE_RESULTS]
        ax.plot([min(values), max(values)], [i, i], color=GRID, linewidth=3, zorder=1,
                solid_capstyle="round")
        for backend, v in zip(HEADLINE_RESULTS, values):
            ax.scatter([v], [i], s=90, color=colors[backend], edgecolors=SURFACE, linewidths=2,
                       zorder=3)
            ax.text(v, i - 0.26, f"{v:.2f} s" if v < 10 else f"{v:.0f} s", fontsize=9.2,
                    ha="center", va="bottom", color=TEXT)
    ax.set_yticks(range(len(cases)))
    ax.set_yticklabels([c[1] for c in cases])
    w = fig.get_size_inches()[0]
    x = 1 - 4.9 / w
    for backend in HEADLINE_RESULTS:
        fig.add_artist(plt.Line2D([x], [1 - 0.47 / 3.9], marker="o", markersize=8,
                                  color=colors[backend], markeredgecolor=SURFACE,
                                  transform=fig.transFigure))
        fig.text(x + 0.14 / w, 1 - 0.47 / 3.9, backend, fontsize=9.5, va="center")
        x += (0.5 + 0.075 * len(backend)) / w
    save(fig, "headline", preview)
    return medians


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preview", help="also write PNG copies to this directory")
    parser.add_argument("--skip-headline", action="store_true")
    args = parser.parse_args()
    architecture(args.preview)
    path_loop(args.preview)
    bvh_nodes(args.preview)
    cpu_optimizations(args.preview)
    gpu_optimizations(args.preview)
    bvh_scaling(args.preview)
    thread_scaling(args.preview)
    node_layout(args.preview)
    if not args.skip_headline:
        for backend, values in headline(args.preview).items():
            print(backend, {k: round(v, 4) for k, v in values.items()})


if __name__ == "__main__":
    main()
