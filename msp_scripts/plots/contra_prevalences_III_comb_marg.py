"""Compare prevalences in the data with the model predictions."""

from lyscripts.plots import COLORS, BetaPosterior, Histogram, draw
from lyscripts.configs import DiagnosisConfig, ScenarioConfig
from lyscripts.compute.utils import from_hdf5_attrs
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import shared as shared
import h5py

from msp_scripts.config import FIGURES_DIR, PREVALENCES_DIR

plot_colors = [COLORS["red"], COLORS["green"],]
xmax = [4.0, 15]

def main():
    """Plot the figure"""

    nrows, ncols = 2, 2
    prevalences_file_contra = PREVALENCES_DIR / "prevalence_contra.hdf5"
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
    with h5py.File(prevalences_file_contra, "r") as f:
        lookup = {
            name: ScenarioConfig(**from_hdf5_attrs(f[name].attrs))
            for name in f.keys()
        }

    midext_map = {False: "lateralised", True: "extended"}
    output_path = FIGURES_DIR / "contra_prevalences_III_comb_marg.pdf"
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, sharex='col', figsize=(20*shared.CM_TO_INCH, 20*shared.CM_TO_INCH/4.*nrows))
    fig.suptitle("Observed vs. predicted involvement in contralateral LNL III", fontweight='bold')

    for i, t_stage in enumerate(["early", "late"]):
        axes[i, 0].set_ylabel(f"{t_stage} T-cat.", fontweight='bold')
        for j, midext in enumerate([False, True]):
            axes[0, j].set_title(f"{midext_map[midext]}", fontweight='bold')
            content = []
            for diag, color, label in zip(
                [{'II': True, 'III': True}, {'II': False, 'III': True}], 
                plot_colors,
                ["LNL II and III", "LNL III without II"]):
                target = ScenarioConfig(
                    t_stages=[t_stage],
                    midext=midext,
                    diagnosis=DiagnosisConfig(
                        ipsi = {"max_llh": {}},
                        contra = {"max_llh": diag}),
                )
                match = [name for name, scen in lookup.items() if scen == target]
                content.append(
                    Histogram.from_hdf5(
                        filename = prevalences_file_contra,
                        dataname = f"{match[0]}",
                        color = color,
                        label = f"{label}"
                    )
                )
                content.append(
                    BetaPosterior.from_hdf5(
                        filename = prevalences_file_contra,
                        dataname = match[0],
                        color = color,
                    )
                )

            draw(axes[i, j], contents=content, xlims = (0, xmax[j]))

            axes[i, j].legend(ncols=2, fontsize=7, labelspacing=0.3, borderpad=0.3, columnspacing=0.5)
            axes[i, j].set_yticks([])
            axes[1, j].set_xlabel("prevalence [%]",)

    fig.subplots_adjust(
        wspace=0.2,   # horizontal space between columns
        hspace=0.4,   # vertical space between rows
        left=0.06, right=0.98, top=0.92, bottom=0.1,
)
    plt.savefig(output_path, bbox_inches="tight")


if __name__ == "__main__":
    main()
        
        