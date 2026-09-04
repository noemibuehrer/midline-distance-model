from lyscripts.plots import COLORS
import matplotlib.pyplot as plt
import shared as shared
import numpy as np
import pandas as pd

from msp_scripts.config import FIGURES_DIR, PROCESSED_DATA_DIR

def main():
    """Plot the distribution of midline distances."""
    nrows, ncols = 1, 1

    plt.rcParams.update(shared.get_fontsizes(base = 13))
    plt.rcParams.update(
        shared.get_figsizes(
            nrows=nrows,
            ncols=ncols,
            aspect_ratio=shared.GOLDEN_RATIO,
            width=17,
            constrained_layout=True,
            tight_layout=True,
        )
    )

    data_file = PROCESSED_DATA_DIR / "dataset.csv"
    output_path = FIGURES_DIR / "distribution_midline_distance.pdf"
    data = pd.read_csv(data_file, header=[0, 1, 2])
    data_red = data.loc[
        (~data[shared.COL.dist_to_midline].isna()) &
        (data["patient", "core", "institution"] == "University Hospital Zurich") &
        (~data["patient", "core", "neck_dissection"])
        ].copy()

    early_data = data_red.loc[data_red[shared.COL.t_stage] < 3]
    late_data = data_red.loc[data_red[shared.COL.t_stage] >= 3]

    plt.rcParams.update(shared.get_fontsizes(base = 13))
    plt.rcParams.update(
        shared.get_figsizes(
            nrows=nrows,
            ncols=ncols,
            aspect_ratio=shared.GOLDEN_RATIO,
            width=17,
            constrained_layout=True,
            tight_layout=True,
        )
    )

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols)
    axes.hist(
        early_data[shared.COL.dist_to_midline],
        range=(-20, 30), bins = 15,
        alpha = 0.7, color=COLORS["blue"],
        label = f"early T-cat. ({len(early_data)})"
        )
    axes.hist(
        late_data[shared.COL.dist_to_midline],
        range=(-20, 30), bins = 15,
        alpha = 0.7, color=COLORS["orange"],
        label = f"late T-cat. ({len(late_data)})"
        )
    axes.hist(
            data_red[shared.COL.dist_to_midline],
            range=(-20, 30), bins = 15,
            histtype="step", linewidth=1.5,
            color="black",
            label = f"both ({len(data_red)})"
            )
    axes.legend()
    axes.set_ylabel("Number of patients")
    axes.set_xlabel(r"$d_{MSP}$ [mm]")
    axes.grid(visible=True, axis="y")
    axes.set_title(
        r"Distribution of midline distance $d_{MSP}$ [mm]",
        fontweight="bold")

    plt.savefig(output_path, bbox_inches='tight')


if __name__ == "__main__":
    main()

