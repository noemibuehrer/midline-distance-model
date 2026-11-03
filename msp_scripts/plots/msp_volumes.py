from pathlib import Path

from loguru import logger
from lydata import C
from lydata.accessor import LyDataFrame
import pandas as pd
import matplotlib.pyplot as plt
import shared as shared
import numpy as np

from msp_scripts.config import FIGURES_DIR, RAW_DATA_DIR

def main():
    """Plot the figures for volume ratios assessing MSP detection performance."""

    df_volumes = pd.read_csv(
        RAW_DATA_DIR / "2021-usz-oropharynx-metrics.csv",
        header=[0]
    )

    # calculate volume ratios
    for structure in ["Spinal_Cord", "Mandible"]:
        df_volumes[f"{structure}_ratio"] = (
            df_volumes[[f"{structure}_left_cc", f"{structure}_right_cc"]].min(axis=1) / 
            df_volumes[[f"{structure}_left_cc", f"{structure}_right_cc"]].max(axis=1)
        )

    nrows, ncols = 1, 2
    plt.rcParams.update(shared.get_fontsizes(base = 9))
    plt.rcParams.update(
        shared.get_figsizes(
            nrows=nrows,
            ncols=ncols,
            aspect_ratio=2.5,
            width=17,
            constrained_layout=True,
            tight_layout=True,
        )
    )
    #fig, axes = plt.subplots(1, 2, figsize=(10,3), sharex=True, dpi=400)
    output_path = FIGURES_DIR / "msp_performance_assessment.pdf"
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, sharex='col', figsize=(17*shared.CM_TO_INCH, 17*shared.CM_TO_INCH/2.5*nrows))
    fig.suptitle(f"OPSCC patients (N = {len(df_volumes)})", fontweight='bold', y=0.93)

    ax = axes.flatten()

    for i, structure in enumerate(["Mandible", "Spinal_Cord"]):
        n, bins, patches = ax[i].hist(df_volumes[f"{structure}_ratio"], range=(0,1), bins=20, edgecolor='black')
        median = np.nanmedian(df_volumes[f"{structure}_ratio"])
        ax[i].vlines(
            median, 0, np.max(n) + 1.05, colors='red', linewidth=2,
            linestyles='dashed', label=f'median = {median:.2f}'
        )
        ax[i].set_title(f'{structure.replace("_", " ")}', fontweight='bold')
        ax[i].legend()
        ax[i].set_xlabel('Ratio volumes')
        ax[i].grid()

        ax[0].set_ylabel('Number of patients')

    plt.savefig(output_path, bbox_inches='tight')

if __name__ == "__main__":
    main()
