#!/usr/bin/env python3
"""GX heat-flux figures for SLAM, pre-SLAM and the OP precursor on ten-turn flux tubes.

Same figures, style and conventions as plot_gx_heat_flux_scan_best.py of the first
version (folder GVEC_GX_f8 of Zenodo record 10.5281/zenodo.23158823):

- Q_i per run = mean of the last 100 diagnostics; time std of the same samples.
- The alpha panel uses all field lines at a/LT = 3.
- The gradient panel uses the alpha with the largest raw Q_i at each a/LT.
- Plotted quantity is the GX-reported Q_i as is. No <grho> re-normalization.

Differences from Part 1: the outputs are read from gx_runs/<aLT tag>/<case>/<alpha>/,
OP is stored as "OP", and runs not yet finished are left out. A gradient point is drawn
only when all nine field lines of that case are present at that gradient (the maximum
over alpha is unknown otherwise); missing runs are listed on screen.

Usage::

    python plot_gx_heat_flux_scan_npol10.py
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from netCDF4 import Dataset  # noqa: E402

HERE = Path(__file__).resolve().parent
RUN_ROOT = HERE / "gx_runs"
PER_RUN_OUT = HERE / "heat_flux_per_fieldline.csv"
MAX_OUT = HERE / "heat_flux_max_alpha.csv"
FIG_DIR = HERE / "figures"
N_AVERAGE = 100
ALPHA_SCAN_A_OVER_LT = 3.0

# Paper-style formatting, as in the Part 1 script.
FIG_SIZE = (4.0, 3.0)
LABEL_SIZE = 20
TICK_SIZE = 16
LEGEND_SIZE = 14
MARKER_SIZE = 3.2
CAP_SIZE = 2.2
LINE_WIDTH = 1.25
DPI = 600

ALPHAS = {
    "alpha0p00": 0.0,
    "alpha0p125pi": 0.125,
    "alpha0p25pi": 0.25,
    "alpha0p375pi": 0.375,
    "alpha0p50pi": 0.5,
    "alpha0p625pi": 0.625,
    "alpha0p75pi": 0.75,
    "alpha0p875pi": 0.875,
    "alpha1p00pi": 1.0,
}
ALPHA_TICKS = (0.0, 0.25, 0.5, 0.75, 1.0)
ALPHA_TICK_LABELS = ("0", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$")
A_OVER_LT_VALUES = (1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
# User 12-14: at a/LTi = 1 only some lines are computed (the flux there is small); the
# largest-flux point uses the lines listed here instead of all nine.
REDUCED_LINES = {
    1.0: {
        "SLNAM_BEST": ("alpha0p00", "alpha0p375pi", "alpha0p50pi", "alpha1p00pi"),
        "SLAM_BEST": ("alpha0p00", "alpha0p375pi", "alpha0p50pi", "alpha1p00pi"),
        "OP": ("alpha0p00", "alpha0p50pi", "alpha1p00pi"),
    }
}
# (case, plot label, color, marker)
CASES = (
    ("SLNAM_BEST", "pre-SLAM", "#0057B8", "o"),
    ("SLAM_BEST", "SLAM", "#D55E00", "^"),
    ("OP", "DESC OP", "#000000", "s"),
)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    }
)


def tag_of(a_over_lt):
    """Return the folder tag of a gradient, e.g. 2.5 -> aLT2p50."""
    return f"aLT{a_over_lt:.2f}".replace(".", "p")


def t_max_of(gx_in):
    """Return t_max of a GX input; a run whose last time is below it is unfinished."""
    for line in gx_in.read_text().splitlines():
        if line.strip().startswith("t_max"):
            return float(line.split("=")[1])
    raise ValueError(f"no t_max in {gx_in}")


def style_axes(ax, xlabel, ylabel):
    """Apply the paper axis style."""
    ax.set_xlabel(xlabel, fontsize=LABEL_SIZE, labelpad=1)
    ax.set_ylabel(
        ylabel, fontsize=LABEL_SIZE, labelpad=4
    )  # Part 1: -2 (overlaps 1-decimal ticks)
    ax.tick_params(
        which="both",
        direction="in",
        top=True,
        right=True,
        width=0.7,
        labelsize=TICK_SIZE,
    )
    ax.tick_params(which="major", length=4.0)
    ax.tick_params(which="minor", length=2.0)


def save(fig, stem):
    """Write a figure as pdf and png."""
    fig.tight_layout()
    for fmt in ("pdf", "png"):
        path = f"{stem}.{fmt}"
        fig.savefig(path, dpi=DPI if fmt == "png" else None, bbox_inches="tight")
        print(f"wrote {path}")
    plt.close(fig)


rows, missing = [], []
for case, *_ in CASES:
    for alpha in ALPHAS:
        for a_over_lt in A_OVER_LT_VALUES:
            nc_path = RUN_ROOT / tag_of(a_over_lt) / case / alpha / "gx.out.nc"
            if not nc_path.exists():
                missing.append(f"{case} a/LT={a_over_lt:g} {alpha}")
                continue
            with Dataset(nc_path) as nc:
                q = np.asarray(
                    nc.groups["Diagnostics"].variables["HeatFlux_st"][:, 0],
                    dtype=float,
                )[-N_AVERAGE:]
                t_end = float(nc.groups["Grids"].variables["time"][-1])
            if t_end < t_max_of(nc_path.parent / "gx.in"):
                missing.append(f"{case} a/LT={a_over_lt:g} {alpha} (t_end {t_end:.1f})")
                continue
            rows.append(
                {
                    "case": case,
                    "alpha": alpha,
                    "a_over_LT": a_over_lt,
                    "Q_i_mean": float(q.mean()),
                    "Q_i_std_time": float(q.std()),
                    "t_end": t_end,
                    "path": str(nc_path.relative_to(HERE)),
                }
            )

with PER_RUN_OUT.open("w", newline="") as fp:
    writer = csv.DictWriter(fp, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

max_rows = []
for case, *_ in CASES:
    for a_over_lt in A_OVER_LT_VALUES:
        data = [r for r in rows if r["case"] == case and r["a_over_LT"] == a_over_lt]
        bad = [r["alpha"] for r in data if not np.isfinite(r["Q_i_mean"])]
        need = REDUCED_LINES.get(a_over_lt, {}).get(case, tuple(ALPHAS))
        have = {r["alpha"] for r in data}
        if bad or not set(need) <= have:
            print(
                f"{case} a/LT={a_over_lt:g}: {len(have & set(need))} of {len(need)} "
                f"lines, NaN {bad}: point left out"
            )
            continue
        best = dict(max(data, key=lambda r: r["Q_i_mean"]))
        best["n_lines"] = len(data)
        max_rows.append(best)

if max_rows:
    with MAX_OUT.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=max_rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(max_rows)

FIG_DIR.mkdir(parents=True, exist_ok=True)
fig_alpha, ax_alpha = plt.subplots(figsize=FIG_SIZE)
fig_grad, ax_grad = plt.subplots(figsize=FIG_SIZE)

for case, label, color, marker in CASES:
    data = [
        r for r in rows if r["case"] == case and r["a_over_LT"] == ALPHA_SCAN_A_OVER_LT
    ]
    data.sort(key=lambda r: ALPHAS[r["alpha"]])
    ax_alpha.errorbar(
        [ALPHAS[r["alpha"]] for r in data],
        [r["Q_i_mean"] for r in data],
        yerr=[r["Q_i_std_time"] for r in data],
        marker=marker,
        markersize=MARKER_SIZE,
        lw=LINE_WIDTH,
        capsize=CAP_SIZE,
        color=color,
        label=label,
    )
ax_alpha.set_xticks(ALPHA_TICKS, ALPHA_TICK_LABELS)
ax_alpha.set_xlim(-0.05, 1.05)
ax_alpha.set_ylim(bottom=0.0)
style_axes(ax_alpha, r"$\alpha$", r"$Q_i/Q_{\mathrm{GB}}$")
ax_alpha.legend(
    loc="lower left",
    frameon=False,
    fontsize=LEGEND_SIZE,
    handlelength=1.8,
    labelspacing=0.3,
)

for case, label, color, marker in CASES:
    data = sorted(
        [r for r in max_rows if r["case"] == case], key=lambda r: r["a_over_LT"]
    )
    ax_grad.errorbar(
        [r["a_over_LT"] for r in data],
        [r["Q_i_mean"] for r in data],
        yerr=[r["Q_i_std_time"] for r in data],
        marker=marker,
        markersize=MARKER_SIZE,
        lw=LINE_WIDTH,
        capsize=CAP_SIZE,
        color=color,
        label=label,
    )
ax_grad.set_xlim(0.9, 3.1)
ax_grad.set_ylim(bottom=0.0)
style_axes(ax_grad, r"$a/L_{T_i}$", r"$Q_i/Q_{\mathrm{GB}}$")
ax_grad.legend(
    loc="upper left",
    frameon=False,
    fontsize=LEGEND_SIZE,
    handlelength=1.8,
    labelspacing=0.3,
)

save(fig_alpha, FIG_DIR / "gx_Q_vs_alpha_aLT3p0")
save(fig_grad, FIG_DIR / "gx_Q_vs_aLT_max_alpha")

print(f"wrote {PER_RUN_OUT}")
if max_rows:
    print(f"wrote {MAX_OUT}")
for r in max_rows:
    print(
        f"{r['case']:12s} a/LT={r['a_over_LT']:g} {r['alpha']:12s} "
        f"Q={r['Q_i_mean']:8.3f} +/- {r['Q_i_std_time']:6.3f}"
    )
print(f"{len(rows)} runs read, {len(missing)} not present")

fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
for ax, lt in zip(axes.flat, A_OVER_LT_VALUES):
    for case, label, color, marker in CASES:
        sel = sorted(
            [r for r in rows if r["case"] == case and r["a_over_LT"] == lt],
            key=lambda r: ALPHAS[r["alpha"]],
        )
        ax.errorbar(
            [ALPHAS[r["alpha"]] for r in sel],
            [r["Q_i_mean"] for r in sel],
            yerr=[r["Q_i_std_time"] for r in sel],
            color=color,
            marker=marker,
            markersize=3,
            lw=1,
            capsize=2,
            label=label,
        )
    ax.set_title(f"a/LTi = {lt:g}")
    ax.set_xlabel(r"$\alpha/\pi$")
    ax.set_ylabel(r"$Q_i/Q_{GB}$")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.15)
axes.flat[0].legend(frameon=False, fontsize=9)
for ext in ["pdf", "png"]:
    fig.savefig(
        FIG_DIR / f"gx_Q_vs_alpha_all_gradients.{ext}", dpi=200, bbox_inches="tight"
    )
plt.close(fig)
