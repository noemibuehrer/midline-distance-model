import json

import h5py
from lyscripts.plots import COLORS, Histogram, draw
from lyscripts.configs import DiagnosisConfig, ScenarioConfig
from lyscripts.compute.utils import from_hdf5_attrs
import matplotlib.pyplot as plt
import numpy as np
import shared

from msp_scripts.config import FIGURES_DIR, REPORTS_DIR, RISKS_DIR


def main():
    """Plot figure."""
    nrows, ncols = 1, 2
    plt.rcParams.update(shared.get_fontsizes(base=10))
    plt.rcParams.update(
        shared.get_figsizes(
            nrows=nrows,
            ncols=ncols,
            width=17,
            aspect_ratio=1.35,
        )
    )
    risks_file = RISKS_DIR / "risks_contra.hdf5"

    output_path = FIGURES_DIR / "risks_contra.pdf"
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, sharex=True, dpi=300)

    contents = {"II": [], "III": []}
    mean_lists = {"II": [], "III": []}
    mean_risks = {"II": {}, "III": {},}
    counter = {"II": 0, "III": 0,}

    colors = [COLORS["green"], COLORS["blue"], COLORS["orange"], COLORS["red"], "#6821ab", "#898d96"]


    with h5py.File(risks_file, "r") as h5file:
        for dset in h5file.values():
            scenario = ScenarioConfig(**from_hdf5_attrs(dset.attrs))
            label = shared.get_label(scenario)
            for_subplot = list(scenario.involvement.contra.keys()).pop()
            mean_risks[for_subplot].update({label: [dset[:].mean(), dset[:].std()]})
            try:
                mean_lists[for_subplot].append(dset[:].mean())

            except KeyError:
                continue
    
    with open(REPORTS_DIR / "mean_risks_contra.json", mode="w", encoding="utf-8") as f_out:
        json.dump(mean_risks, f_out, indent=4)

    indices = {}
    for lnl, means in mean_lists.items():
        indices[lnl] = np.argsort(np.argsort(means))
    
    with h5py.File(risks_file, "r") as h5file:
        for dset in h5file.values():
            scenario = ScenarioConfig(**from_hdf5_attrs(dset.attrs))
            label = shared.get_label(scenario)
            for_subplot = list(scenario.involvement.contra.keys()).pop()
            try: 
                c = counter[for_subplot]
            except KeyError:
                continue
            counter[for_subplot] += 1
            contents[for_subplot].append(
                Histogram(
                    raw_values=dset[:],
                    kwargs={
                        "label": shared.get_label(scenario),
                        "color": colors[indices[for_subplot][c]],
                    },
                )
            )

    # sort according to increasing mean
    for lnl in contents.keys():
        means_to_plot = [contents[lnl][i].raw_values.mean() for i in range(len(contents[lnl]))]
        index = np.argsort(means_to_plot)
        backup = contents[lnl].copy()
        contents[lnl] = [backup[i] for i in index]

    for ax, (lnl, content) in zip(axes, contents.items()):
        draw(ax, content, xlims=(0,13), hist_kwargs={"bins": 40})
        ax.set_title(f"Contra LNL {lnl}", fontweight = "bold")
        ax.set_yticks([])
        ax.legend()
    axes[0].set_ylim(0, 2.3)
    axes[0].set_xlabel('risk [%]', fontweight="bold")
    axes[1].set_xlabel('risk [%]', fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", pad_inches=0.05)

if __name__ == "__main__":
    main()