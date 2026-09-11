"""Compare prevalences in the data with the model predictions."""

from lyscripts.plots import COLORS, BetaPosterior, Histogram, draw
from lyscripts.configs import DiagnosisConfig, ScenarioConfig
from lyscripts.compute.utils import from_hdf5_attrs
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import shared as shared
import h5py

from msp_scripts.config import FIGURES_DIR, PREVALENCES_DIR

plot_colors = [COLORS["blue"], COLORS["orange"], COLORS["green"], COLORS["red"], COLORS["gray"]]
xmax = [90, 45, 16]

label_map = {
    0: r"$d_{MSP} \leq 0$",
    1: r"$0 < d_{MSP} \leq 10$",
    2: r"$10 < d_{MSP} \leq 20$",
    3: r"$d_{MSP} > 20$",
}

def main():
    """Plot the figure"""

    nrows, ncols = 2, 2
    prevalences_file_contra = PREVALENCES_DIR / "prevalence_contra.hdf5"
    prevalences_file_ipsi = PREVALENCES_DIR / "prevalence_ipsi.hdf5"
    plt.rcParams.update(shared.get_fontsizes(base = 10))
    plt.rcParams.update(
        shared.get_figsizes(
            nrows=nrows,
            ncols=ncols,
            aspect_ratio=2.3,
            width=17,
            constrained_layout=True,
            tight_layout=True,
        )
    )
    plt.rcParams['hatch.linewidth'] = 1.8

    # build lookup to quickly get scenarios
    lookup: dict[str, ScenarioConfig] = {}
    with h5py.File(prevalences_file_contra, "r") as f:
        lookup = {
            name: ScenarioConfig(**from_hdf5_attrs(f[name].attrs))
            for name in f.keys()
        }

    lookup_ipsi: dict[str, ScenarioConfig] = {}
    with h5py.File(prevalences_file_ipsi, "r") as f:
        lookup_ipsi = {
            name: ScenarioConfig(**from_hdf5_attrs(f[name].attrs))
            for name in f.keys()
        }

    output_path = FIGURES_DIR / "contra_prevalences_II_III_IV.pdf"
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, sharex='col', figsize=(20*shared.CM_TO_INCH, 20*shared.CM_TO_INCH/4.*nrows))
    fig.suptitle("Contralateral involvement according to midline distance in mm", fontweight='bold', y=0.95)

    for i, t_stage in enumerate(["early", "late"]):
        axes[i, 0].set_ylabel(f"{t_stage} T-cat.", fontweight='bold')
        for j, lnl in enumerate(['II', 'III',]):
            axes[0, j].set_title(f"LNL {lnl}", fontweight='bold')
            content = []
            # contralatera for different cohorts
            for cohort, color in zip(range(4), plot_colors):
                target = ScenarioConfig(
                    t_stages=[t_stage],
                    midext=None,
                    cohort=cohort,
                    diagnosis=DiagnosisConfig(
                        ipsi = {"max_llh": {}},
                        contra = {"max_llh": {lnl: True}}),
                )
                match = [name for name, scen in lookup.items() if scen == target]
                content.append(
                    Histogram.from_hdf5(
                        filename = prevalences_file_contra,
                        dataname = f"{match[0]}",
                        color = color,
                        label = label_map[cohort],
                        bins=35,
                    )
                )
                content.append(
                    BetaPosterior.from_hdf5(
                        filename = prevalences_file_contra,
                        dataname = match[0],
                        color = color,
                    )
                )

            # ipsilateral
            target = ScenarioConfig(
                t_stages=[t_stage],
                midext=None,
                cohort=None,
                diagnosis=DiagnosisConfig(
                    ipsi = {"max_llh": {lnl: True}},
                    contra = {"max_llh": {}}),
            )
            match = [name for name, scen in lookup_ipsi.items() if scen == target]
            content.append(
                Histogram.from_hdf5(
                    filename = prevalences_file_ipsi,
                    dataname = f"{match[0]}",
                    edgecolor = "black",
                    hatch='///',
                    histtype='step',
                    linewidth=1.8,
                    label = "ipsilateral",
                    bins=35,
                )
            )
            content.append(
                BetaPosterior.from_hdf5(
                    filename = prevalences_file_ipsi,
                    dataname = match[0],
                    color = "black",
                )
            )
            draw(axes[i, j], contents=content, xlims = (0, xmax[j]))
            handles, labels = axes[i, j].get_legend_handles_labels()
            blank = Patch(color='none')
            handles = handles + [blank]
            labels = labels + ['']

            axes[i, j].legend(handles, labels, ncol=3, fontsize=7.6, labelspacing=0.3, borderpad=0.3, columnspacing=0.5, loc='upper right')
            axes[i, j].set_yticks([])
            axes[1, j].set_xlabel("prevalence [%]", fontweight="bold")

    fig.subplots_adjust(
        wspace=0.1,   # horizontal space between columns
        hspace=0.4,   # vertical space between rows
        left=0.06, right=0.98, top=0.92, bottom=0.1,
)
    plt.savefig(output_path, bbox_inches="tight")


if __name__ == "__main__":
    main()
        
        