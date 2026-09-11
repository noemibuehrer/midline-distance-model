from scipy.stats import beta
from pathlib import Path

from loguru import logger
from lydata import C
from lydata.accessor import LyDataFrame
from lyscripts.plots import COLORS
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import shared as shared
import numpy as np
import json

from msp_scripts.config import FIGURES_DIR, PROCESSED_DATA_DIR, REPORTS_DIR


desired_order = [r"$d_{MSP} \leq 0$", r"$0 < d_{MSP} \leq 10$", r"$10 < d_{MSP} \leq 20$", r"$d_{MSP} > 20$"]
colors = [COLORS["blue"], COLORS["orange"], COLORS["green"], COLORS["red"],]

def categorise_distmid(value):
    if value < 0:
        return r"$d_{MSP} \leq 0$"
    elif value < 10:
        return r"$0 < d_{MSP} \leq 10$"
    elif value < 20:
        return r"$10 < d_{MSP} \leq 20$"
    else:
        return r"$d_{MSP} > 20$"
    
def group_and_plot(
    df: pd.DataFrame,
    column: str,
    axes: Axes,
    colors: list[str],
    legend_title: str,
    order: list = None,
) -> None:
    grouped = df.groupby(by=column)
    counts = grouped.count().T
    aggregated = 100 * grouped.mean().T
    sums = grouped.sum().T

    if order is not None:
        counts = counts[order]
        aggregated = aggregated[order]
        sums = sums[order]

    prev_log = {}

    for i, ((label, series), (_, count), (_, sum)) in enumerate(
        zip(aggregated.items(), counts.items(), sums.items())
    ):
        prev_log[f"{label}"] = {}
        # calculate errors
        errors = []
        for j in range(len(series)):
            k = sum.iloc[j]
            n = count.iloc[0]
            lower = beta.ppf(0.025, k + 1, n - k + 1)*100
            upper = beta.ppf(0.975, k + 1, n - k + 1)*100
            prev_log[f"{label}"].update({
                f"{series.index[j]}": {
                    "prev": series.iloc[j],
                    "lower": lower,
                    "upper": upper,
                }
            })
            errors.append([abs(series.iloc[j] - lower), upper - series.iloc[j]])
        errors = np.array(errors).T

        n_groups = len(series)  # number of LNLs
        n_bars = len(aggregated.nunique())  # number of cohorts
        bar_width = 0.8 / n_bars  # total width divided by number of bars
        x = np.arange(n_groups) + i * bar_width - (n_bars- 1)*bar_width/2

        axes.bar(
            x,
            series.values,
            width=bar_width,
            label=f"{label} ({count.iloc[0]})",
            color=colors[i],
            zorder=2 - i * 0.1,
            yerr=errors,
            capsize=3,
        )

    axes.legend(
        title=legend_title,
        title_fontproperties={"weight": "bold"},
        fontsize=9)
    axes.set_xlim(-0.5, 6.5)
    axes.grid(visible=True, axis="y")

    return prev_log


def main():
    """Plot contralateral nodal involvement stratified by midline distance."""
    nrows, ncols = 1, 1
    plt.rcParams.update(shared.get_fontsizes(base=9))
    plt.rcParams.update(
        shared.get_figsizes(
            nrows=nrows,
            ncols=ncols,
            width=17,
            aspect_ratio=2.0,
        )
    )

    data_full = pd.read_csv(
        PROCESSED_DATA_DIR / "dataset.csv", header=[0, 1, 2]
    )
    # only keep those patients with RT USZ & midline distance information
    data = data_full.loc[
        (data_full["patient", "core", "neck_dissection"] == False) & 
        (~data_full[shared.COL.dist_to_midline].isna()) & 
        (data_full["patient", "core", "institution"] == "University Hospital Zurich"),
    ].copy()

     
    data[shared.COL.dist_to_midline] = data[shared.COL.dist_to_midline].apply(categorise_distmid)

    output_path = FIGURES_DIR / "involvement_data_contra.pdf"

    df_dist_contra = data[[shared.COL.dist_to_midline, *shared.CONTRA_LNLS]].copy()
    df_dist_contra['max_llh', 'contra', 'N0'] = ~df_dist_contra[[*shared.CONTRA_LNLS]].any(axis=1)
    df_dist_contra.columns = df_dist_contra.columns.droplevel([0,1])

    # Force plotting order: N0 first, then I, II, III, IV, V, VII
    df_dist_contra = df_dist_contra[['dist_to_midline', 'N0', 'I', 'II', 'III', 'IV', 'V', 'VII']]

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, sharey=True, )

    axes.set_xticks(np.arange(7))
    axes.set_xticklabels(['N0', 'I', 'II', 'III', 'IV', 'V', 'VII'], rotation=0)
    axes.set_ylabel('Prevalence [%]', fontsize=12)
    axes.tick_params(axis="both", labelsize=11)

    prev_log = group_and_plot(df_dist_contra, 'dist_to_midline', axes, colors, "Midline distance x [mm]", order=desired_order)
    axes.set_title('Contralateral involvement', fontweight = 'bold')
    plt.savefig(output_path, bbox_inches='tight')

    with open(REPORTS_DIR / "prev_dist_contra.json", mode="w", encoding="utf-8") as f_out:
            json.dump(prev_log, f_out, indent=4)
if __name__ == "__main__":
    main()
    