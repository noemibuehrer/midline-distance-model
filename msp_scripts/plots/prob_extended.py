
from lyscripts.plots import COLORS, BetaPosterior, Histogram, draw
from lyscripts.configs import DiagnosisConfig, ScenarioConfig
from lyscripts.compute.utils import from_hdf5_attrs
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import shared as shared
import h5py
import numpy as np
import emcee
import scipy as sp
import pandas as pd

from msp_scripts.config import FIGURES_DIR, SAMPLES_DIR, PROCESSED_DATA_DIR

def categorise_distmid(value):
    if value < 0:
        return 0
    elif value < 10:
        return 1
    elif value < 20:
        return 2
    elif value >= 20:
        return 3
    else:
        return None

def evolve(cohort_probs, max_time):
    """Evolve probabilities to grow into next cohort over time."""
    num_coh, num_samples = cohort_probs.shape
    probs = np.zeros(
        (max_time + 1,
         num_coh + 1,
         num_samples,
        )
    )
    probs[0, 0, :] = 1.0
    for i in range(1, max_time + 1):
        # first cohort: can only grow out of it
        probs[i, 0, :] = (1 - cohort_probs[0]) * probs[i - 1, 0, :]

        for j in range(1, num_coh):
            probs[i, j, :] = cohort_probs[j-1] * probs[i - 1, j-1, :] + (1 - cohort_probs[j]) * probs[i - 1, j, :]
        
        # last cohort: cannot grow out of it
        probs[i, num_coh, :] = cohort_probs[num_coh-1] * probs[i - 1, num_coh-1, :] + probs[i - 1, num_coh, :]

    return probs

def main():
    """Plot the probability of having an extended primary tumour."""
    nrows, ncols = 1, 1
    samples_file = SAMPLES_DIR / "midline_distance_sampling.hdf5"
    output_path_ext = FIGURES_DIR / "prob_extended.pdf"
    output_path_coh = FIGURES_DIR / "prob_cohorts.pdf"
    data_file = PROCESSED_DATA_DIR / "dataset.csv"

    plt.rcParams.update(shared.get_fontsizes(base = 13))
    plt.rcParams.update(
        shared.get_figsizes(
            nrows=nrows,
            ncols=ncols,
            aspect_ratio=2.1,
            width=17,
            constrained_layout=True,
            tight_layout=True,
        )
    )

    # read in sampled cohort probabilities
    reader = emcee.backends.HDFBackend(samples_file)
    samples = reader.get_chain(flat=True,)
    cohort_probs = samples[:, -3:].T
    late_p = samples[:, -4]

    # evolve cohort probabilities over time_steps
    max_time = 10
    probs = evolve(cohort_probs, max_time)

    # get time_prior
    time_steps = np.arange(max_time+1)
    early_prior = sp.stats.binom.pmf(time_steps, max_time, p=0.3)
    late_prior = np.zeros((max_time + 1, len(late_p)))
    for i in range(len(late_p)):
        late_prior[:, i] = sp.stats.binom.pmf(time_steps, max_time, p = late_p[i])

    # mutliply cohort probabilites with time priors and sum up to get overall probs
    cohort_probs_early = (probs * early_prior[:, None, None]).sum(axis=0)
    cohort_probs_late = (probs * late_prior[:, None, :]).sum(axis=0)

    # extract the numbers from the data
    x_vals = np.linspace(0, 1, 500)
    dataset = pd.read_csv(data_file, header=[0, 1, 2])
    data_red = dataset.loc[~dataset["tumor", "core", "extension"].isna()].copy()
    data_red[shared.COL.dist_to_midline] = data_red[shared.COL.dist_to_midline].apply(categorise_distmid)
    data_early = data_red.loc[dataset["tumor", "core", "t_stage"] < 3].copy()
    data_late = data_red.loc[dataset["tumor", "core", "t_stage"] >=3].copy()

    early = {
        'tot': len(data_early),
        'ext': len(data_early.loc[data_early["tumor", "core", "extension"]]),
        'ext_tot_coh': len(
            data_early.loc[
                (~data_early[shared.COL.dist_to_midline].isna() & 
                 (data_early[shared.COL.dist_to_midline] > 0)
                 )
            ]
        )
    }

    late = {
        'tot': len(data_late),
        'ext': len(data_late.loc[data_late["tumor", "core", "extension"]]),
        'ext_tot_coh': len(
                    data_late.loc[
                        (~data_late[shared.COL.dist_to_midline].isna() & 
                         (data_late[shared.COL.dist_to_midline] > 0)
                         )
                    ]
                )
    }

    for i in range(1,4):
        early[i] = len(data_early.loc[data_early[shared.COL.dist_to_midline] == i])
        late[i] = len(data_late.loc[data_late[shared.COL.dist_to_midline] == i])

    colors = [COLORS["blue"], COLORS["orange"], COLORS["green"], COLORS["red"], "#FDCA40", "#9A8C98", "#688E26"]

    # plot overall probability distribution of being extended
    fig, axes = plt.subplots(1, 1)
    axes.hist(cohort_probs_early[1:].sum(axis=0)*100, alpha = 0.7, density=True, color=COLORS["blue"], label = f"early T-stage")
    axes.plot(
        x_vals*100,
        sp.stats.beta.pdf(
            x_vals,
            a = early['ext'] + 1,
            b = (early['tot'] - early['ext']) + 1,
        )/100,
        color=COLORS["blue"],
        label = f"data: {early['ext']} / {early['tot']}"
    )
    axes.hist(cohort_probs_late[1:].sum(axis=0)*100, alpha = 0.7, density=True, color=COLORS["orange"], label = f"late T-stage")
    axes.plot(
        x_vals*100,
        sp.stats.beta.pdf(
            x_vals,
            a = late['ext'] + 1,
            b = (late['tot'] - late['ext']) + 1,
        )/100,
        color="#f17900",
        label = f"data: {late['ext']} / {late['tot']}"
    )
    axes.set_yticks([])
    axes.set_ylabel(f"Extended", fontweight="bold",)
    axes.set_xlim((0, 100))
    axes.legend()
    axes.set_xlabel("Probability [%]", fontweight="bold",)
    axes.set_title('Probability of extension', fontweight="bold",)
    plt.savefig(output_path_ext, bbox_inches='tight')

    # plot prob. distribution of cohorts given extension
    xlims = [100, 100, 100, 60,]
    fig, axes = plt.subplots(3, 1, figsize=(6, 8))
    for coh in range(1,4):
        axes[coh-1].hist(
            cohort_probs_early[coh] / (cohort_probs_early[1] + cohort_probs_early[2] + cohort_probs_early[3])*100,
            alpha = 0.7, density=True, color="#005ea8", label = f"early T-stage")
        axes[coh-1].plot(
            x_vals*100,
            sp.stats.beta.pdf(
                x_vals,
                a = early[coh] + 1,
                b = (early['ext_tot_coh'] - early[coh]) + 1,
            )/100,
            color="#005ea8",
            label = f"data: {early[coh]} / {early['ext_tot_coh']}"
        )
        #axes[coh].hist(cohort_probs_late[coh]*100, density=True, ec= COLORS2[coh], hatch='////', fill = False, label = f"late T-stage")
        #axes[coh].hist(cohort_probs_late[coh]*100, alpha = 0.7, density=True, color=COLORS2[coh], label = f"late T-stage")
        axes[coh-1].hist(
            cohort_probs_late[coh] / (cohort_probs_late[1] + cohort_probs_late[2] + cohort_probs_late[3])*100,
            alpha = 0.7, density=True, color="#f17900", label = f"late T-stage")
        axes[coh-1].plot(
            x_vals*100,
            sp.stats.beta.pdf(
                x_vals,
                a = late[coh] + 1,
                b = (late['ext_tot_coh'] - late[coh]) + 1,
            )/100,
            color="#f17900",
            label = f"data: {late[coh]} / {late['ext_tot_coh']}"
        )
        axes[coh-1].set_yticks([])
        axes[coh-1].set_ylabel(f"Cohort {coh}", fontweight="bold",)
        axes[coh-1].set_xlim((0, xlims[coh]))
        axes[coh-1].legend()
    axes[2].set_xlabel("Probability [%]", fontweight="bold",)
    fig.suptitle('Cohort probability given extension', fontweight="bold", y=0.96)
    plt.savefig(output_path_coh, bbox_inches='tight')


if __name__ == "__main__":
    main()
