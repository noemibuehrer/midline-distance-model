"""Compare prevalences in the data with the model predictions."""

from lyscripts.plots import COLORS, BetaPosterior, Histogram, draw
from lyscripts.configs import DiagnosisConfig, ScenarioConfig
from lyscripts.compute.utils import from_hdf5_attrs
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import shared as shared
import h5py

from msp_scripts.config import FIGURES_DIR, PREVALENCES_DIR

plot_colors = [COLORS["red"], COLORS["green"], COLORS["blue"], COLORS["orange"], COLORS["gray"]]
xmax = [90, 45, 16]
bins = [60, 30, 30]

def main():
    """Plot the figure"""

    nrows, ncols = 2, 1
    prevalences_file = PREVALENCES_DIR / "prevalence_ipsi.hdf5"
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
    plt.rcParams['hatch.linewidth'] = 1.8

    # build lookup to quickly get scenarios
    lookup: dict[str, ScenarioConfig] = {}
    with h5py.File(prevalences_file, "r") as f:
        lookup = {
            name: ScenarioConfig(**from_hdf5_attrs(f[name].attrs))
            for name in f.keys()
        }

    midext_map = {False: "lateralised", True: "extended"}
    output_path = FIGURES_DIR / "ipsi_prevalences_III.pdf"
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, sharex='col', figsize=(20*shared.CM_TO_INCH, 20*shared.CM_TO_INCH/4.5*nrows))
    fig.suptitle("Observed vs. predicted prevalences related to ipsilateral LNL III", fontweight='bold', y=0.95)

    for i, t_stage in enumerate(["early", "late"]):
        axes[i].set_ylabel(f"{t_stage} T-cat.", fontweight='bold')
        axes[i].set_yticks([])
        content = []
        # contralatera for different cohorts
        for diag, label, color in zip(
            [{'III': True}, {'II': False, 'III': True}, {'III': True, 'IV': True}, {'III': True, 'IV': False}],
            ['III', 'III without II', 'III and IV', 'III without IV'],
            plot_colors,
            ):
            target = ScenarioConfig(
                t_stages=[t_stage],
                midext=None,
                diagnosis=DiagnosisConfig(
                    ipsi = {"max_llh": diag},
                    contra = {"max_llh": {}}),
            )
            match = [name for name, scen in lookup.items() if scen == target]
            content.append(
                Histogram.from_hdf5(
                    filename = prevalences_file,
                    dataname = f"{match[0]}",
                    color = color,
                    label = f"{label}",
                    bins=60
                )
            )
            content.append(
                BetaPosterior.from_hdf5(
                    filename = prevalences_file,
                    dataname = match[0],
                    color = color,
                )
            )

        draw(axes[i], contents=content, xlims = (0, 50))

        axes[i].legend(ncol=4, fontsize=8, labelspacing=0.3, borderpad=0.3, columnspacing=0.5)
    axes[1].set_xlabel("prevalence [%]",)

    fig.subplots_adjust(
        wspace=0.2,   # horizontal space between columns
        hspace=0.4,   # vertical space between rows
        left=0.06, right=0.98, top=0.92, bottom=0.1,
)
    plt.savefig(output_path, bbox_inches="tight")


if __name__ == "__main__":
    main()
        
        