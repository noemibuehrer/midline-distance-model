"""Combine observed contralateral involvement (top) with model-predicted
prevalences of contralateral LNL II and III (bottom) in one figure.

Top row:    data prevalence stratified by midline distance
            (as in `involvement_data_contra.py`)
Bottom row: model prediction prevalences for LNL II and III side by side
            (as in `contra_prevalences_II_III_IV.py`)
"""

import re

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lyscripts.compute.utils import from_hdf5_attrs
from lyscripts.configs import DiagnosisConfig, ScenarioConfig
from lyscripts.plots import BetaPosterior, Histogram, draw
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch

import shared as shared
import involvement_data_contra as data_plot
import contra_prevalences_II_III_IV as model_plot

from msp_scripts.config import FIGURES_DIR, PREVALENCES_DIR, PROCESSED_DATA_DIR

WIDTH_CM = 17
TOP_ASPECT = 2.0      # same as involvement_data_contra.py (full width)
BOTTOM_ASPECT = 1.2   # same as contra_prevalences_II_III_IV.py (per panel)

# abstract version: max. 400 x 800 px -> 4 x 8 in at 100 dpi, panels stacked
ABSTRACT_SIZE_IN = (4.0, 8.0)
ABSTRACT_DPI = 100
ABSTRACT_FS = 9          # base font size [pt]; 8 pt = 11 px at 100 dpi
ABSTRACT_LEGEND_FS = 8.5
ABSTRACT_CAPTION_FS = 9
ABSTRACT_CAPTION_FRAC = 0.125  # share of the 800 px height used by the caption

CAPTION = (
    r"$\bf{Figure\ 1.}$ "
    "(a) Prevalence of involvement in contralateral LNLs and proportion of "
    "contralateral node negative patients (N0), stratified by midline distance "
    r"($d_{MSP}$); error bars show 95% credible intervals. "
    "(b, c) Predicted (histograms) and observed (Beta posterior curves) prevalence of "
    "contralateral LNL II (middle) and III (bottom) involvement."
)


def load_scenarios(filename) -> dict[str, ScenarioConfig]:
    """Map dataset names in the HDF5 file to their scenario configs."""
    with h5py.File(filename, "r") as f:
        return {
            name: ScenarioConfig(**from_hdf5_attrs(f[name].attrs))
            for name in f
        }


def plot_data_panel(ax) -> None:
    """Top panel: observed contralateral involvement by midline distance."""
    data_full = pd.read_csv(PROCESSED_DATA_DIR / "dataset.csv", header=[0, 1, 2])
    data = data_full.loc[
        (data_full["patient", "core", "neck_dissection"] == False)
        & (~data_full[shared.COL.dist_to_midline].isna())
        & (data_full["patient", "core", "institution"] == "University Hospital Zurich"),
    ].copy()
    data[shared.COL.dist_to_midline] = data[shared.COL.dist_to_midline].apply(
        data_plot.categorise_distmid
    )

    df = data[[shared.COL.dist_to_midline, *shared.CONTRA_LNLS]].copy()
    df["max_llh", "contra", "N0"] = ~df[[*shared.CONTRA_LNLS]].any(axis=1)
    df.columns = df.columns.droplevel([0, 1])
    lnls = ["N0", "I", "II", "III", "IV", "V", "VII"]
    df = df[["dist_to_midline", *lnls]]

    ax.set_xticks(np.arange(len(lnls)))
    ax.set_xticklabels(lnls, rotation=0)
    ax.set_ylabel("prevalence [%]", fontsize=10)
    data_plot.group_and_plot(
        df,
        "dist_to_midline",
        ax,
        data_plot.colors,
        "Midline distance x [mm]",
        order=data_plot.desired_order,
    )
    ax.set_title("Contralateral involvement", fontweight="bold")


def plot_model_panel(
    ax, lnl, xmax, lookup_contra, lookup_ipsi, compact: bool = False,
) -> None:
    """Bottom panels: model-predicted prevalence for one contralateral LNL."""
    file_contra = PREVALENCES_DIR / "prevalence_contra.hdf5"
    file_ipsi = PREVALENCES_DIR / "prevalence_ipsi.hdf5"
    content = []

    for (key, target), color in zip(
        model_plot.targets[lnl].items(), model_plot.plot_colors[lnl]
    ):
        match = [name for name, scen in lookup_contra.items() if scen == target]
        content.append(Histogram.from_hdf5(
            filename=file_contra, dataname=match[0],
            color=color, label=key, bins=35,
        ))
        content.append(BetaPosterior.from_hdf5(
            filename=file_contra, dataname=match[0], color=color,
        ))

    # ipsilateral reference
    target = ScenarioConfig(
        t_stages=["late"],
        midext=None,
        cohort=None,
        diagnosis=DiagnosisConfig(
            ipsi={"max_llh": {lnl: True}},
            contra={"max_llh": {}},
        ),
    )
    match = [name for name, scen in lookup_ipsi.items() if scen == target]
    content.append(Histogram.from_hdf5(
        filename=file_ipsi, dataname=match[0],
        edgecolor="black", hatch="///", histtype="step", linewidth=1.8,
        label="T3/4 | ipsilateral", bins=35,
    ))
    content.append(BetaPosterior.from_hdf5(
        filename=file_ipsi, dataname=match[0], color="black",
    ))

    draw(ax, contents=content, xlims=(0, xmax))
    # ax.set_title(f"LNL {lnl}", fontweight="bold")
    ax.set_yticks([])
    ax.set_xlabel("prevalence [%]")

    handles, labels = ax.get_legend_handles_labels()
    if compact:
        # merge each histogram with its data curve into one legend entry,
        # e.g. "T1/2 | lateralised (7/117)"
        merged_h, merged_l = [], []
        for h_hist, h_line, l_hist, l_line in zip(
            handles[::2], handles[1::2], labels[::2], labels[1::2]
        ):
            k, n = re.findall(r"\d+", l_line)[:2]
            merged_h.append((h_hist, h_line))
            merged_l.append(f"{l_hist} ({k}/{n})")
        ax.legend(
            merged_h, merged_l,
            handler_map={tuple: HandlerTuple(ndivide=None)},
            fontsize=ABSTRACT_LEGEND_FS, handlelength=2.2,
            labelspacing=0.2, borderpad=0.3, handletextpad=0.4,
        )
        return

    if len(handles) % 2:  # pad so the 2-column legend stays aligned
        handles.append(Patch(color="none"))
        labels.append("")
    ax.legend(handles, labels, ncol=2, fontsize=7,
              labelspacing=0.3, borderpad=0.3, columnspacing=0.5)


def main():
    """Plot the combined figure."""
    plt.rcParams.update(shared.get_fontsizes(base=9))
    plt.rcParams["hatch.linewidth"] = 1.8

    width_in = WIDTH_CM * shared.CM_TO_INCH
    top_h = width_in / TOP_ASPECT
    bottom_h = (width_in / 2) / BOTTOM_ASPECT

    fig = plt.figure(
        figsize=(width_in, top_h + bottom_h),
        layout="constrained",
        dpi=500,
    )
    gs = fig.add_gridspec(2, 2, height_ratios=[top_h, bottom_h])
    ax_top = fig.add_subplot(gs[0, :])
    ax_ii = fig.add_subplot(gs[1, 0])
    ax_iii = fig.add_subplot(gs[1, 1])

    plot_data_panel(ax_top)

    lookup_contra = load_scenarios(PREVALENCES_DIR / "prevalence_contra.hdf5")
    lookup_ipsi = load_scenarios(PREVALENCES_DIR / "prevalence_ipsi.hdf5")
    for ax, lnl, xmax in zip([ax_ii, ax_iii], ["II", "III"], model_plot.xmax):
        plot_model_panel(ax, lnl, xmax, lookup_contra, lookup_ipsi)

    # panel labels
    for ax, letter in zip([ax_top, ax_ii, ax_iii], "abc"):
        ax.text(-0.02, 1.02, f"{letter})", transform=ax.transAxes,
                fontweight="bold", ha="right", va="bottom")

    # figure description below the panels
    fig.text(
        0.0, -0.01, CAPTION,
        transform=fig.transFigure,
        ha="left", va="top",
        fontsize=10,
        wrap=True,
    )

    output_path = FIGURES_DIR / "contra_data_and_prevalences.jpg"
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)

    plot_abstract_version(lookup_contra, lookup_ipsi)


def plot_abstract_version(lookup_contra, lookup_ipsi) -> None:
    """Low-resolution version that fits into 400 x 800 px (abstract upload).

    The three panels are stacked vertically so each one uses the full 400 px
    width; saved without `bbox_inches="tight"` so the pixel size is exact.
    """
    plt.rcParams.update(shared.get_fontsizes(base=ABSTRACT_FS, offset=1))
    plt.rcParams["hatch.linewidth"] = 1.0

    fig = plt.figure(
        figsize=ABSTRACT_SIZE_IN, dpi=ABSTRACT_DPI, layout="constrained",
    )
    fig.get_layout_engine().set(h_pad=0.03, w_pad=0.03, hspace=0.02)
    # top: the three panels; bottom: reserved strip for the caption
    sub_plots, sub_caption = fig.subfigures(
        2, 1, height_ratios=[1 - ABSTRACT_CAPTION_FRAC, ABSTRACT_CAPTION_FRAC],
    )
    ax_top, ax_ii, ax_iii = sub_plots.subplots(3, 1)
    sub_caption.text(
        0.01, 0.98,
        shared.wrap_to_width(fig, CAPTION, ABSTRACT_CAPTION_FS, max_frac=0.97),
        ha="left", va="top",
        fontsize=ABSTRACT_CAPTION_FS,
    )

    plot_data_panel(ax_top)
    ax_top.set_title("Contralateral involvement", fontweight="bold")
    ax_top.legend(
        title="midline distance [mm]",
        title_fontproperties={"weight": "bold", "size": ABSTRACT_LEGEND_FS},
        fontsize=ABSTRACT_LEGEND_FS,
        labelspacing=0.2, borderpad=0.3, handlelength=1.2,
    )

    for ax, lnl, xmax in zip([ax_ii, ax_iii], ["II", "III"], model_plot.xmax):
        plot_model_panel(ax, lnl, xmax, lookup_contra, lookup_ipsi, compact=True)
        ax.set_ylabel(f"Contra LNL {lnl}", fontweight="bold", fontsize=11)

    for ax, letter in zip([ax_top, ax_ii, ax_iii], "abc"):
        ax.set_title(f"{letter})", loc="left", fontweight="bold")

    output_path = FIGURES_DIR / "contra_data_and_prevalences_abstract.png"
    fig.savefig(output_path, dpi=ABSTRACT_DPI)
    plt.close(fig)


if __name__ == "__main__":
    main()
