from lyscripts.plots import COLORS
import matplotlib.pyplot as plt
import shared as shared
import numpy as np
import pandas as pd

from msp_scripts.config import FIGURES_DIR, PROCESSED_DATA_DIR

from matplotlib.axes import Axes

def group_and_plot(
    df: pd.DataFrame,
    column: str,
    axes: Axes,
    colors: list[str],
    order: list = None,
) -> None:
    grouped = df.groupby(by=column)
    counts = grouped.count().T
    aggregated = 100 * grouped.mean().T

    if order is not None:
        order = [v for v in order if v in counts.columns]
        counts = counts[order]
        aggregated = aggregated[order]

    # create edges with natural margins
    edges = np.linspace(0.9, 0.1, len(grouped) + 1)
    positions = edges[1:] + ((edges[0] - edges[1]) / 2)

    for i, ((label, series), (_, count),) in enumerate(
        zip(aggregated.items(), counts.items(),)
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
    axes.set_xlim(-0.5, 5.5)
    axes.grid(visible=True, axis="y")

def main():
    """Plot the distribution of midline distances."""
    nrows, ncols = 1, 1

    plt.rcParams.update(shared.get_fontsizes(base = 12))
    plt.rcParams.update(
        shared.get_figsizes(
            nrows=nrows,
            ncols=ncols,
            aspect_ratio=1.8,
            width=17,
            constrained_layout=True,
            tight_layout=True,
        )
    )

    data_file = PROCESSED_DATA_DIR / "dataset.csv"
    output_path_dist = FIGURES_DIR / "lat_discrepancy.pdf"
    output_path_lnl_inv = FIGURES_DIR / "contra_inv_discrepancy.pdf"
    data_full = pd.read_csv(data_file, header=[0, 1, 2])
    data = data_full.loc[
        (~data_full[shared.COL.dist_to_midline].isna()) &
        (data_full["patient", "core", "institution"] == "University Hospital Zurich") &
        (~data_full["patient", "core", "neck_dissection"])
        ].copy()


    bins = [-20, -10, -7.5, -5, -2.5, 0, 2.5, 5, 7.5, 10, 15, 20, 25, 30]
    interval_index = pd.IntervalIndex.from_breaks(bins, closed="right")

    # Setup: keep patient IDs and distances together
    dist_cohorts_detailed = {}
    dist_cohorts = {}

    cohort_defs = {
        'Both: extended': (data[shared.COL.midext_clin] == True) & (data[shared.COL.midext_ct] == True),
        'Both: lateralised': (data[shared.COL.midext_clin] == False) & (data[shared.COL.midext_ct] == False),
        'Alg.: extended / Clin.: lateralised': (data[shared.COL.midext_ct] == True) & (data[shared.COL.midext_clin] == False),
        'Alg.: lateralised / Clin.: extended': (data[shared.COL.midext_ct] == False) & (data[shared.COL.midext_clin] == True),
    }

    for name, mask in cohort_defs.items():
        cohort_data = data.loc[mask, [shared.COL.dist_to_midline]].copy()
        cohort_data['bin'] = pd.cut(cohort_data[shared.COL.dist_to_midline], bins=bins, right=True)
        
        dist_cohorts_detailed[name] = cohort_data  # Keep full data for investigation
        dist_cohorts[name] = cohort_data['bin'].value_counts().sort_index().to_numpy()  # For plotting

    x = np.arange(len(interval_index))
    bottom = np.zeros(len(interval_index))

    colors = [COLORS["blue"], COLORS["green"], COLORS["red"], COLORS["orange"]]

    fig, ax = plt.subplots(nrows=nrows, ncols=ncols)

    for (name, counts), col in zip(dist_cohorts.items(), colors):
        p = ax.bar(x, counts, label= name, bottom=bottom, width=0.9, color=col)
        bottom += counts
        ax.bar_label(p, label_type='center', fmt=lambda x: '' if x == 0 else f'{int(x)}')
    ax.set_ylim(0, 38)

    # Use interval strings as x tick labels
    ax.set_xticks(x)
    ax.set_xticklabels([f"({iv.left:g}, {iv.right:g}]" for iv in interval_index], rotation=45, ha="right")

    ax.set_xlabel("Midline distance [mm]")
    ax.set_ylabel("Number of patients")
    ax.set_title("Distance distribution by extension agreement")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path_dist, bbox_inches='tight')


    # plot lnl involvement within the agreeing and discordant cases
    nrows, ncols = 1, 3
    
    plt.rcParams.update(shared.get_fontsizes(base = 9))
    plt.rcParams.update(
        shared.get_figsizes(
            nrows=nrows,
            ncols=ncols,
            aspect_ratio=1.1,
            width=17,
            constrained_layout=True,
            tight_layout=True,
        )
    )
    suplevels = ['I', 'II', 'III', 'IV', 'V', 'VII']

    desired_order = [r"$d_{MSP} \leq 0$", r"$0 < d_{MSP} \leq 10$", r"$10 < d_{MSP} \leq 20$", r"$d_{MSP} > 20$"]
    colors = [COLORS["blue"], COLORS["orange"], COLORS["green"], COLORS["red"]]
    cohort_data1 = data.loc[(data[shared.COL.midext_ct] != data[shared.COL.midext_clin]), [*shared.CONTRA_LNLS, shared.COL.dist_to_midline]].copy()
    cohort_data2 = data.loc[(data[shared.COL.midext_ct] == data[shared.COL.midext_clin]), [*shared.CONTRA_LNLS, shared.COL.dist_to_midline]].copy()
    cohort_data3 = data[[*shared.CONTRA_LNLS, shared.COL.dist_to_midline]].copy()

    def categorize_distmid(value):
        if value <= 0:
            return r"$d_{MSP} \leq 0$"
        elif value <= 10:
            return r"$0 < d_{MSP} \leq 10$"
        elif value <= 20:
            return r"$10 < d_{MSP} \leq 20$"
        else:
            return r"$d_{MSP} > 20$"

    cohort_data1[shared.COL.dist_to_midline] = cohort_data1[shared.COL.dist_to_midline].apply(categorize_distmid)
    cohort_data2[shared.COL.dist_to_midline] = cohort_data2[shared.COL.dist_to_midline].apply(categorize_distmid)
    cohort_data3[shared.COL.dist_to_midline] = cohort_data3[shared.COL.dist_to_midline].apply(categorize_distmid)


    cohort_data1['max_llh', 'contra', 'N0'] = ~cohort_data1[[*shared.CONTRA_LNLS]].any(axis=1)
    cohort_data1.columns = cohort_data1.columns.droplevel([0,1])
    cohort_data1 = cohort_data1[['dist_to_midline', 'N0', *suplevels]]

    cohort_data2['max_llh', 'contra', 'N0'] = ~cohort_data2[[*shared.CONTRA_LNLS]].any(axis=1)
    cohort_data2.columns = cohort_data2.columns.droplevel([0,1])
    cohort_data2 = cohort_data2[['dist_to_midline', 'N0', *suplevels]]

    cohort_data3['max_llh', 'contra', 'N0'] = ~cohort_data3[[*shared.CONTRA_LNLS]].any(axis=1)
    cohort_data3.columns = cohort_data3.columns.droplevel([0,1])
    cohort_data3 = cohort_data3[['dist_to_midline', 'N0', *suplevels]]

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, sharey=True)

    group_and_plot(cohort_data1, 'dist_to_midline', axes[0], colors, desired_order)
    group_and_plot(cohort_data2, 'dist_to_midline', axes[1], colors, desired_order)
    group_and_plot(cohort_data3, 'dist_to_midline', axes[2], colors, desired_order)

    axes[0].set_ylabel('Contralateral prevalence [%]')
    axes[0].set_title(f'clinical ≠ algorithm ({len(cohort_data1)})')
    axes[1].set_title(f'clinical = algorithm ({len(cohort_data2)})')
    axes[2].set_title(f'all ({len(cohort_data3)})')

    plt.savefig(output_path_lnl_inv, bbox_inches='tight')


if __name__ == "__main__":
    main()
