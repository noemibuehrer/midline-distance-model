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
xmax = [35, 60, 8]

label_map = {
    0: r"$d_{MSP} \leq 0$",
    1: r"$0 < d_{MSP} \leq 10$",
    2: r"$10 < d_{MSP} \leq 20$",
    3: r"$d_{MSP} > 20$",
}

def main():
    """Plot the figure"""

    nrows, ncols = 2, 3
    prevalences_file = PREVALENCES_DIR / "prevalence_contra.hdf5"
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
    # build lookup to quickly get scenarios
    lookup: dict[str, ScenarioConfig] = {}
    with h5py.File(prevalences_file, "r") as f:
        lookup = {
            name: ScenarioConfig(**from_hdf5_attrs(f[name].attrs))
            for name in f.keys()
        }

    output_path = FIGURES_DIR / "contra_prevalences_II_III_comb.pdf"
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, sharex='col', figsize=(20*shared.CM_TO_INCH, 20*shared.CM_TO_INCH/4.*nrows))
    fig.suptitle("Contralateral involvement according to midline distance in mm", fontweight='bold')

    title_map = {
        0: 'LNL II and III',
        1: 'LNL II without III',
        2: 'LNL III without II',
    }
    for i, t_stage in enumerate(["early", "late"]):
        axes[i, 0].set_ylabel(f"{t_stage} T-cat.", fontweight='bold')
        for j, diag in enumerate([{'II': True, 'III': True}, {'II': True, 'III': False}, {'II': False, 'III': True}]):
            axes[0, j].set_title(f"{title_map[j]}", fontweight='bold')
            content = []
            # contralatera for different cohorts
            for cohort, color in zip(range(4), plot_colors):
                target = ScenarioConfig(
                    t_stages=[t_stage],
                    midext=None,
                    cohort=cohort,
                    diagnosis=DiagnosisConfig(
                        ipsi = {"max_llh": {}},
                        contra = {"max_llh": diag}),
                )
                match = [name for name, scen in lookup.items() if scen == target]
                content.append(
                    Histogram.from_hdf5(
                        filename = prevalences_file,
                        dataname = f"{match[0]}",
                        color = color,
                        label = label_map[cohort],
                        bins=35,
                    )
                )
                content.append(
                    BetaPosterior.from_hdf5(
                        filename = prevalences_file,
                        dataname = match[0],
                        color = color,
                    )
                )

            draw(axes[i, j], contents=content, xlims = (0, xmax[j]))
            axes[i, j].legend(ncol=2, fontsize=7, labelspacing=0.3, borderpad=0.3, columnspacing=0.5)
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
        
        