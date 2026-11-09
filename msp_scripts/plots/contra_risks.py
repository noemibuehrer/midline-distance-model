import json

import h5py
from lyscripts.plots import COLORS, Histogram, draw
from lyscripts.configs import DiagnosisConfig, ScenarioConfig
from lyscripts.compute.utils import from_hdf5_attrs
import matplotlib.pyplot as plt
import numpy as np
import shared

from msp_scripts.config import FIGURES_DIR, REPORTS_DIR, RISKS_DIR

CAPTION_FS = 9
CAPTION = (
    r"$\bf{Figure\ 2.}$ "
    "Predicted risk of occult disease in contralateral LNL II (top) and "
    "LNL III (bottom) based on clinical diagnosis. "
)


def main():
    """Plot figure."""
    nrows, ncols = 2, 1
    plt.rcParams.update(shared.get_fontsizes(base=10.5))
    # plt.rcParams.update(
    #     shared.get_figsizes(
    #         nrows=nrows,
    #         ncols=ncols,
    #         width=19/2,
    #         unit
    #         aspect_ratio=2.2,
    #     )
    # )
    risks_file = RISKS_DIR / "risks_contra.hdf5"

    output_path = FIGURES_DIR / "risks_contra.png"
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(4, 4), sharex=True, dpi=100, layout="constrained")

    contents = {"II": [], "III": []}
    mean_lists = {"II": [], "III": []}
    mean_risks = {"II": {}, "III": {}}
    counter = {"II": 0, "III": 0}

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
    for lnl in contents:
        means_to_plot = [contents[lnl][i].raw_values.mean() for i in range(len(contents[lnl]))]
        index = np.argsort(means_to_plot)
        backup = contents[lnl].copy()
        contents[lnl] = [backup[i] for i in index]

    for ax, (lnl, content) in zip(axes, contents.items()):
        draw(ax, content, xlims=(0,15), hist_kwargs={"bins": 60})
        ax.set_ylabel(f"Contra LNL {lnl}", fontweight = "bold")
        ax.set_yticks([])
        ax.legend()
    axes[0].set_ylim(0, 2.5)
    axes[1].set_xlabel('risk [%]', fontsize=9)

    # figure description below the panels
    fig.text(
        0.0, -0.01,
        shared.wrap_to_width(fig, CAPTION, CAPTION_FS, max_frac=1.0),
        transform=fig.transFigure,
        ha="left", va="top",
        fontsize=CAPTION_FS,
    )
    plt.savefig(output_path, bbox_inches="tight", pad_inches=0.02)

if __name__ == "__main__":
    main()