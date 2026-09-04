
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

from msp_scripts.config import FIGURES_DIR, SAMPLES_DIR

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
    """Plot the evolution of cohort probabilities over time-steps."""
    nrows, ncols = 1, 1
    samples_file = SAMPLES_DIR / "midline_distance_sampling.hdf5"
    output_path = FIGURES_DIR / "cohort_evolvement.pdf"

    plt.rcParams.update(shared.get_fontsizes(base = 13))
    plt.rcParams.update(
        shared.get_figsizes(
            nrows=nrows,
            ncols=ncols,
            aspect_ratio=shared.GOLDEN_RATIO,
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
    probs_mean = probs.mean(axis=-1)

    # get time_prior
    time_steps = np.arange(max_time+1)
    early_prior = sp.stats.binom.pmf(time_steps, max_time, p=0.3)
    late_prior = sp.stats.binom.pmf(time_steps, max_time, p=late_p.mean())

    colors = [COLORS["blue"], COLORS["orange"], COLORS["green"], COLORS["red"], "#FDCA40", "#9A8C98", "#688E26"]

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols)

    axes.plot(time_steps, probs_mean[:, 0] * 100, 'o-', color=colors[0], label=r'coh. 0: $d_{MSP} < 0$')
    axes.plot(time_steps, probs_mean[:, 1] * 100, 'o-', color=colors[1], label=r'coh. 1: $0 \leq d_{MSP} < 10$')
    axes.plot(time_steps, probs_mean[:, 2] * 100, 'o-', color=colors[2], label=r'coh. 2: $10 \leq d_{MSP} < 20$')
    axes.plot(time_steps, probs_mean[:, 3] * 100, 'o-', color=colors[3], label=r'coh. 3: $20 \leq d_{MSP}$')

    width = 0.38
    axes.bar(time_steps - width / 2, early_prior * 100, width=width, alpha=0.5, color = colors[4], label='early prior')
    axes.bar(time_steps + width / 2, late_prior * 100, width=width, alpha=0.5, color = colors[5], label='late prior')

    axes.legend()
    axes.set_xlabel(r'time-step $t$')
    axes.set_ylabel('probability [%]')
    axes.grid(axis='y')
    plt.savefig(output_path, bbox_inches='tight')


if __name__ == "__main__":
    main()
