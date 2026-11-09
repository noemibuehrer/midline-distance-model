from collections import namedtuple
from typing import Any, Literal

import json
import h5py
import ast

from matplotlib.axes import Axes
import numpy as np
import pandas as pd

from lyscripts.configs import ScenarioConfig, DiagnosisConfig, InvolvementConfig

GOLDEN_RATIO = 1.61803398875
CM_TO_INCH = 0.393701

def turn_axis_off(axes):
    """Turn off axis."""
    axes.set_xticks([])
    axes.set_yticks([])

def get_fontsizes(base: int = 8, offset: int = 2) -> dict[str, int]:
    """Get fontsizes that can be used to update the matplotlib rcParams.

    This is essentially taken from the tueplots package v0.0.14.
    """
    return {
        "font.size": base,
        "axes.labelsize": base,
        "legend.fontsize": base - offset,
        "xtick.labelsize": base - offset,
        "ytick.labelsize": base - offset,
        "axes.titlesize": base,
    }


def get_figsizes(
    nrows: int = 1,
    ncols: int = 1,
    aspect_ratio: float = GOLDEN_RATIO,
    width: float = 17.0,
    pad: float = 0.005,
    unit: Literal["cm", "in"] = "cm",
    constrained_layout: bool = True,
    tight_layout: bool = True,
    individual: bool = False,
) -> dict[str, Any]:
    """Get figure sizes that can be used to update the matplotlib rcParams.

    This is heavily inspired by the tueplots package v0.0.14.
    """
    if unit == "cm":
        width *= CM_TO_INCH
        pad *= CM_TO_INCH

    subplot_width = width / ncols
    height = subplot_width / aspect_ratio

    if not individual:
        height *= nrows

    return {
        "figure.figsize": (width, height),
        "figure.constrained_layout.use": constrained_layout,
        "figure.autolayout": tight_layout,
        "savefig.bbox": "tight",
        "savefig.pad_inches": pad,
    }

def wrap_to_width(fig, text: str, fontsize: float, max_frac: float) -> str:
    """Insert line breaks so that each rendered line of `text` (incl. mathtext)
    is at most `max_frac` of the figure width."""
    renderer = fig.canvas.get_renderer()
    max_px = max_frac * fig.bbox.width
    probe = fig.text(0, 0, "", fontsize=fontsize)

    def width(s: str) -> float:
        probe.set_text(s)
        return probe.get_window_extent(renderer).width

    # split on spaces, but keep mathtext ($...$) together as one word
    words = []
    for token in text.split(" "):
        if words and words[-1].count("$") % 2 == 1:
            words[-1] += " " + token
        else:
            words.append(token)

    lines, current = [], ""
    for word in words:
        candidate = f"{current} {word}" if current else word
        if current and width(candidate) > max_px:
            lines.append(current)
            current = word
        else:
            current = candidate
    lines.append(current)
    probe.remove()
    return "\n".join(lines)


Columns = namedtuple(
    "Columns", [
        "inst",
        "age",
        "nd",
        "t_stage",
        "n_stage",
        "midext",
        "midext_ct",
        "midext_clin",
        "ipsi_III",
        "dist_to_midline",
    ])

COL = Columns(
    inst=("patient", "core", "institution"),
    age=("patient", "core", "age"),
    nd=("patient", "core", "neck_dissection"),
    t_stage=("tumor", "core", "t_stage"),
    n_stage=("patient", "core", "n_stage"),
    midext=("tumor", "core", "extension"),
    midext_ct=("tumor", "core", "extension_alg"),
    midext_clin=("tumor", "core", "extension_clin"),
    ipsi_III=("max_llh", "ipsi", "III"),
    dist_to_midline=("tumor", "core", "dist_to_midline"),
)

CONTRA_LNLS = [
    ("max_llh", "contra", "I"),
    ("max_llh", "contra", "II"),
    ("max_llh", "contra", "III"),
    ("max_llh", "contra", "IV"),
    ("max_llh", "contra", "V"),
    ("max_llh", "contra", "VII")
]

IPSI_LNLS = [
    ("max_llh", "ipsi", "I"),
    ("max_llh", "ipsi", "II"),
    ("max_llh", "ipsi", "III"),
    ("max_llh", "ipsi", "IV"),
    ("max_llh", "ipsi", "V"),
]

def get_lnl_cols(
        side: Literal["ipsi", "contra"],
        lnls: list[str] | None = None,
) -> list[tuple[str, str, str]]:
    if lnls is None:
        lnls = ["I", "II", "III", "IV", "V"]
    return [("max_llh", side, lnl) for lnl in lnls]

def group_and_plot(
    df: pd.DataFrame,
    column: str,
    axes: Axes,
    colors: list[str],
) -> None:
    """Group `df` by `column` and plot the result."""
    grouped = df.groupby(by=column)
    counts = grouped.count().T
    aggregated = 100 * grouped.mean().T
    # Create edges with natural margins (0.9 to 0.1 instead of 1.0 to 0.0)
    edges = np.linspace(0.9, 0.1, len(grouped) + 1)
    positions = edges[1:] + ((edges[0] - edges[1]) / 2)

    for i, ((label, series), (_, count)) in enumerate(
        zip(aggregated.items(), counts.items())
    ):
        series.plot(
            ax=axes,
            kind="bar",
            label=f"{label} ({count.iloc[0]})",
            color=colors[i],
            position=positions[i],
            rot=0,
            zorder=2 - i * 0.1,
        )

    axes.legend()
    axes.set_xlim(-0.5, 4.5)
    axes.grid(visible=True, axis="y")

def dict_key(d):
    return json.dumps(d, sort_keys=True)

def get_label(scenario: ScenarioConfig) -> str:
    """Get the label for the scenario."""
    t_stage_map = {"early": "T1/2", "late": "T3/4"}
    midext_map = {False: "lateral", True: "mid-ext"}
    cohort_map = {
        1: r"$0 < d_{MSP} \leq 10$",
        2: r"$10 < d_{MSP} \leq 20$",
        3: r"$d_{MSP} > 20$",
    }

    label = get_diag_label(scenario.diagnosis)
    m = scenario.midext
    t = scenario.t_stages[0]
    coh = scenario.cohort
    if coh == 0:
        coh = "no. ext."
    else:
        coh_label = cohort_map.get(coh)
        coh = f"{coh_label}"
    return f"{t_stage_map[t]} | {coh} | {label}"

def get_diag_label(diagnosis: DiagnosisConfig) -> str:
    """Get the diagnosis label."""
    label = ""

    ipsi_positive = [
        lnl for lnl, status in diagnosis.ipsi.get("CT", {}).items() if status
    ]
    if len(ipsi_positive) > 0:
        label += "ipsi: " + ",".join(ipsi_positive)
    # else:
    #     label += "ipsi: N0"
    if "FNA" in diagnosis.ipsi:
        label += " (FNA+)"
    

    contra_positive = [
        lnl
        for lnl, status in diagnosis.contra.get("CT", {}).items()
        if status
    ]
    if len(contra_positive) > 0:
        label += "; contra: " + ",".join(contra_positive)
    # else:
    #     label += "; contra: N0"
    if "FNA" in diagnosis.contra:
        label += " (FNA+)"

    if len(ipsi_positive) == 0 and len(contra_positive) == 0:
        label += "cN0"

    return label
