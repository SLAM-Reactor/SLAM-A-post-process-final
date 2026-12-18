#!/usr/bin/env python3
"""GX Q_i vs a/LT_i on the Part 1 peak field lines, ten-turn flux tubes.

Interim figure while the full alpha scan below a/LT_i = 3 is unfinished. Each case is
drawn on ONE fixed field line at every gradient: the line on which Part 1 found the
largest heat flux (gx_runs/best_gvec_t600_alpha5/heat_flux_max_alpha.csv in folder
GVEC_GX_f8 of Zenodo record 10.5281/zenodo.23158823):

- pre-SLAM (SLNAM_BEST) and SLAM (SLAM_BEST): alpha = 3 pi / 8
- DESC OP: alpha = pi / 2

This is NOT the maximum over alpha (that figure is gx_Q_vs_aLT_max_alpha, made by
plot_gx_heat_flux_scan_npol10.py). Same style and averaging as that script: Q_i = GX
HeatFlux_st (ion) mean of the last 100 diagnostics, error bar = time std of the same
samples, no <grho> re-normalization.

Usage::

    python plot_gx_Q_vs_aLT_part1_peak_lines_npol10.py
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
CSV_OUT = HERE / "heat_flux_part1_peak_lines.csv"
FIG_STEM = HERE / "figures" / "gx_Q_vs_aLT_part1_peak_lines"
N_AVERAGE = 100
A_OVER_LT_VALUES = (1.0, 1.25, 1.5, 2.0, 2.5, 3.0)

FIG_SIZE = (4.0, 3.0)
LABEL_SIZE = 20
TICK_SIZE = 16
LEGEND_SIZE = 14
MARKER_SIZE = 3.2
CAP_SIZE = 2.2
LINE_WIDTH = 1.25
DPI = 600

# (case, plot label, color, marker, Part 1 peak line)
CASES = (
    ("SLNAM_BEST", "pre-SLAM", "#0057B8", "o", "alpha0p375pi"),
    ("SLAM_BEST", "SLAM", "#D55E00", "^", "alpha0p375pi"),
    ("OP", "DESC OP", "#000000", "s", "alpha0p50pi"),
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


rows = []
for case, _, _, _, alpha in CASES:
    for a_over_lt in A_OVER_LT_VALUES:
        nc_path = RUN_ROOT / tag_of(a_over_lt) / case / alpha / "gx.out.nc"
        if not nc_path.exists():
            raise SystemExit(f"missing {nc_path}")
        with Dataset(nc_path) as nc:
            q = np.asarray(
                nc.groups["Diagnostics"].variables["HeatFlux_st"][:, 0], dtype=float
            )[-N_AVERAGE:]
            t_end = float(nc.groups["Grids"].variables["time"][-1])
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

with CSV_OUT.open("w", newline="") as fp:
    writer = csv.DictWriter(fp, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

fig, ax = plt.subplots(figsize=FIG_SIZE)
for case, label, color, marker, _ in CASES:
    data = [r for r in rows if r["case"] == case]
    ax.errorbar(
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
ax.set_xlim(0.9, 3.1)
ax.set_ylim(bottom=0.0)
ax.set_xlabel(r"$a/L_{T_i}$", fontsize=LABEL_SIZE, labelpad=1)
ax.set_ylabel(r"$Q_i/Q_{\mathrm{GB}}$", fontsize=LABEL_SIZE, labelpad=4)
ax.tick_params(
    which="both", direction="in", top=True, right=True, width=0.7, labelsize=TICK_SIZE
)
ax.tick_params(which="major", length=4.0)
ax.tick_params(which="minor", length=2.0)
ax.legend(
    loc="upper left",
    frameon=False,
    fontsize=LEGEND_SIZE,
    handlelength=1.8,
    labelspacing=0.3,
)
fig.tight_layout()
FIG_STEM.parent.mkdir(parents=True, exist_ok=True)
for fmt in ("pdf", "png"):
    path = f"{FIG_STEM}.{fmt}"
    fig.savefig(path, dpi=DPI if fmt == "png" else None, bbox_inches="tight")
    print(f"wrote {path}")
plt.close(fig)

print(f"wrote {CSV_OUT}")
for r in rows:
    print(
        f"{r['case']:12s} {r['alpha']:12s} a/LT={r['a_over_LT']:<5g} "
        f"Q={r['Q_i_mean']:10.4g} +/- {r['Q_i_std_time']:9.3g} t_end={r['t_end']:.0f}"
    )
