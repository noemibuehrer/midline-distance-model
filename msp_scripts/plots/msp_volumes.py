from pathlib import Path

from loguru import logger
from lydata import C
from lydata.accessor import LyDataFrame
import pandas as pd
import matplotlib.pyplot as plt
import shared as shared
import numpy as np

from msp_scripts.config import FIGURES_DIR, PROCESSED_DATA_DIR

def main():
    """Plot the figures for volume ratios assessing MSP detection performance."""

    df_volumes = pd.read_csv(
        PROCESSED_DATA_DIR / "volumes_crop_reference=GTVp_crop_margin=0_20260807_151808.csv",
        header=[0, 1]
    )

    # calculate volume ratios
    for structure in ["Spinal Cord", "Mandible"]:
        df_volumes[(structure, 'ratio')] = (
            df_volumes[[(structure, 'left'), (structure, 'right')]].min(axis=1) / 
            df_volumes[[(structure, 'left'), (structure, 'right')]].max(axis=1)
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

    for i, structure in enumerate(["Mandible", "Spinal Cord"]):
        n, bins, patches = ax[i].hist(df_volumes[(structure, 'ratio')], range=(0,1), bins=20, edgecolor='black')
        median = np.nanmedian(df_volumes[(structure, 'ratio')])
        ax[i].vlines(
            median, 0, np.max(n) + 1.05, colors='red', linewidth=2,
            linestyles='dashed', label=f'median = {median:.2f}'
        )
        ax[i].set_title(f'{structure}', fontweight='bold')
        ax[i].legend()
        ax[i].set_xlabel('Ratio volumes')
        ax[i].grid()

        ax[0].set_ylabel('Number of patients')

    plt.savefig(output_path, bbox_inches='tight')

if __name__ == "__main__":
    main()
