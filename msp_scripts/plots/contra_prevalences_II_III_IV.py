"""Compare prevalences in the data with the model predictions."""

from lyscripts.plots import COLORS, BetaPosterior, Histogram, draw
from lyscripts.configs import DiagnosisConfig, ScenarioConfig
from lyscripts.compute.utils import from_hdf5_attrs
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import shared as shared
import h5py

from msp_scripts.config import FIGURES_DIR, PREVALENCES_DIR

plot_colors = {
    "II": [COLORS["blue"], COLORS["orange"], COLORS["gray"], COLORS["green"], COLORS["red"]],
    "III": [COLORS["blue"], COLORS["orange"], COLORS["green"], COLORS["red"]],
}
xmax = [90, 45, 16]

label_map = {
    0: r"$d_{MSP} \leq 0$",
    1: r"$0 < d_{MSP} \leq 10$",
    2: r"$10 < d_{MSP} \leq 20$",
    3: r"$d_{MSP} > 20$",
}

targets = {
    "II": {
        "T1/2 | no ext.": ScenarioConfig(
            t_stages=["early"],
            midext=None,
            cohort=0,
            diagnosis=DiagnosisConfig(
                ipsi = {"max_llh": {}},
                contra = {"max_llh": {"II": True}}),
        ),
        r"T1/2 | $0 < d_{MSP} \leq 10$": ScenarioConfig(
            t_stages=["early"],
            midext=None,
            cohort=1,
            diagnosis=DiagnosisConfig(
            ipsi = {"max_llh": {}},
            contra = {"max_llh": {"II": True}}),
        ),
        r"T3/4 | $0 < d_{MSP} \leq 10$": ScenarioConfig(
            t_stages=["late"],
            midext=None,
            cohort=1,
            diagnosis=DiagnosisConfig(
            ipsi = {"max_llh": {}},
            contra = {"max_llh": {"II": True}}),
        ),
        r"T3/4 | $10 < d_{MSP} \leq 20$": ScenarioConfig(
            t_stages=["late"],
            midext=None,
            cohort=2,
            diagnosis=DiagnosisConfig(
            ipsi = {"max_llh": {}},
            contra = {"max_llh": {"II": True}}),
        ),
        r"T3/4 | $d_{MSP} > 20$": ScenarioConfig(
            t_stages=["late"],
            midext=None,
            cohort=3,
            diagnosis=DiagnosisConfig(
            ipsi = {"max_llh": {}},
            contra = {"max_llh": {"II": True}}),
        ),
    },
    "III": {
        "T1/2 | no ext.": ScenarioConfig(
            t_stages=["early"],
            midext=None,
            cohort=0,
            diagnosis=DiagnosisConfig(
                ipsi = {"max_llh": {}},
                contra = {"max_llh": {"III": True}}),
        ),
        r"T3/4 | $0 < d_{MSP} \leq 10$": ScenarioConfig(
            t_stages=["late"],
            midext=None,
            cohort=1,
            diagnosis=DiagnosisConfig(
            ipsi = {"max_llh": {}},
            contra = {"max_llh": {"III": True}}),
        ),
        r"T3/4 | $10 < d_{MSP} \leq 20$": ScenarioConfig(
            t_stages=["late"],
            midext=None,
            cohort=2,
            diagnosis=DiagnosisConfig(
            ipsi = {"max_llh": {}},
            contra = {"max_llh": {"III": True}}),
        ),
        "T3/4 | $d_{MSP} > 20$": ScenarioConfig(
            t_stages=["late"],
            midext=None,
            cohort=3,
            diagnosis=DiagnosisConfig(
            ipsi = {"max_llh": {}},
            contra = {"max_llh": {"III": True}}),
        ),
    },
}

def main():
    """Plot the figure"""

    nrows, ncols = 1, 2
    prevalences_file_contra = PREVALENCES_DIR / "prevalence_contra.hdf5"
    prevalences_file_ipsi = PREVALENCES_DIR / "prevalence_ipsi.hdf5"
    plt.rcParams.update(shared.get_fontsizes(base = 9))
    plt.rcParams.update(
        shared.get_figsizes(
            nrows=nrows,
            ncols=ncols,
            aspect_ratio=1.2,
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
            for name in f
        }

    lookup_ipsi: dict[str, ScenarioConfig] = {}
    with h5py.File(prevalences_file_ipsi, "r") as f:
        lookup_ipsi = {
            name: ScenarioConfig(**from_hdf5_attrs(f[name].attrs))
            for name in f
        }

    output_path = FIGURES_DIR / "contra_prevalences_II_III_estro.jpg"
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, sharex='col', dpi=500)

    for i, lnl in enumerate(["II", "III"]):
        axes[i].set_title(f"LNL {lnl}", fontweight='bold')
        content = []
        # contralatera for different cohorts
        for (key, target), color in zip(targets[lnl].items(), plot_colors[lnl]):
            match = [name for name, scen in lookup.items() if scen == target]
            content.append(
                Histogram.from_hdf5(
                    filename = prevalences_file_contra,
                    dataname = f"{match[0]}",
                    color = color,
                    label = key,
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
            t_stages=["late"],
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
                label = "T3/4 | ipsilateral",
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
        draw(axes[i], contents=content, xlims = (0, xmax[i]))
        if i == 1:
            handles, labels = axes[i].get_legend_handles_labels()
            blank = Patch(color='none')
            handles = handles + [blank]
            labels = labels + ['']

            axes[i].legend(handles, labels, ncol=2, fontsize=7, labelspacing=0.3, borderpad=0.3, columnspacing=0.5)
        else:
            axes[i].legend(ncol=2, fontsize=7, labelspacing=0.3, borderpad=0.3, columnspacing=0.5)
        axes[i].set_yticks([])
        axes[1].set_xlabel("prevalence [%]",)

    fig.subplots_adjust(
        wspace=0.2,   # horizontal space between columns
        hspace=0.4,   # vertical space between rows
        left=0.06, right=0.98, top=0.92, bottom=0.1,
)
    plt.savefig(output_path, bbox_inches="tight")


if __name__ == "__main__":
    main()
        
        