import numpy as np
import lymph
import scipy as sp

import matplotlib.pyplot as plt

from scipy.stats import beta
from scipy.special import factorial


from multiprocessing import Pool
import emcee

import matplotlib.colorizer as mcolorizer
import matplotlib.colors as mcolors

from msp_scripts.config import FIGURES_DIR, SAMPLES_DIR
import shared as shared

graph_dict = {
    ('tumor', 'T')  : ['II', 'III', 'IV'],
    ('lnl', 'II')   : ['III'],
    ('lnl', 'III')  : ['IV'],
    ('lnl', 'IV')   : [],
}

graph_dict_full = {
    ('tumor', 'T')  : ['I', 'II', 'III', 'IV', 'V', 'VII'],
    ('lnl', 'I')    : ['II'],
    ('lnl', 'II')   : ['III'],
    ('lnl', 'III')  : ['IV'],
    ('lnl', 'IV')   : ['V'],
    ('lnl', 'V')    : [],
    ('lnl', 'VII')  : [],
}

cohorts = {
    0: False,
    1: True,
    2: True,
    3: True,
}
cohort_bins = [-np.inf, 0, 10, 20, np.inf]

def main():
    """Plot the evolution of contralateral states."""
    samples_file = SAMPLES_DIR / 'midline_distance_sampling.hdf5'
    output_path = FIGURES_DIR / 'contra_state_evo.pdf'

    model = lymph.models.Midline(
        graph_dict=graph_dict,
        use_mixing=True,
        cohorts=cohorts,
        use_midext_evo=True,
        marginalise_unknown=True,
    )

    model_full = lymph.models.Midline(
        graph_dict=graph_dict_full,
        use_mixing=True,
        cohorts=cohorts,
        use_midext_evo=True,
        marginalise_unknown=True,
    )

    max_time = model.max_time
    time_steps = np.arange(max_time+1)
    p = 0.3

    early_prior = sp.stats.binom.pmf(time_steps, max_time, p)
    model.set_distribution("early", early_prior)
    model.set_modality("max_llh", spec=1, sens=1)
    model_full.set_distribution("early", early_prior)

    def binom_pmf(k: np.ndarray, n: int, p: float):
        """Binomial PMF"""
        if p > 1.0 or p < 0.0:
            # This value error is important to enable seamless sampling!
            raise ValueError("Binomial prob must be btw. 0 and 1")
        q = 1.0 - p
        binom_coeff = factorial(n) / (factorial(k) * factorial(n - k))
        return binom_coeff * p**k * q ** (n - k)


    def late_binomial(support: np.ndarray, p: float = 0.5) -> np.ndarray:
        """Parametrized binomial distribution."""
        return binom_pmf(k=support, n=support[-1], p=p)

    model.set_distribution("late", late_binomial)
    model_full.set_distribution("late", late_binomial)

    reader = emcee.backends.HDFBackend(samples_file)
    samples = reader.get_chain(flat=True)
    sample_means = samples.mean(axis=0)

    params_dict = {}

    for param_name, param in zip(model_full.get_named_params().keys(), sample_means):
        params_dict[param_name] = param

    model.set_params(**params_dict)
    contra_states = model.contra_state_dist_evo()
    state_labels = model._cohort_models[0].contra.obs_list



    def packed_positions(n_total, n_low=6, low_frac=0.2):
        return list(np.linspace(0, low_frac, n_low)) + \
            list(np.linspace(low_frac, 1.0, n_total - n_low + 1))[1:]

    colors = ["#1a0a3d", "#2d3a8c", "#3a6bd6", "#7fd4c8",
            "#a89aa0", "#c9a0a8", "#e0b8c0", "#f0d8c0", "#f5e6a0", "#f3a852"]
    positions = packed_positions(len(colors))
    my_cmap = mcolors.LinearSegmentedColormap.from_list("reordered", list(zip(positions, colors)), N=256)

    norm = mcolors.Normalize(vmin=0, vmax=100)
    colorizer = mcolorizer.Colorizer(norm=norm, cmap=my_cmap)

    images = []

    fig, axes = plt.subplots(1, 4, figsize=(16, 8), sharey=True, dpi=400)
    for i in range(4):
        images.append(axes[i].imshow(contra_states[i]*100, colorizer=colorizer))
        axes[i].set_title(f'$P(X^c , \kappa = {i} \mid t )$', fontsize=15)
        axes[i].set_xticks(range(len(state_labels)), labels = state_labels, rotation=90, fontsize=13)
    axes[0].tick_params(axis='y', labelsize=13)
    cbar = fig.colorbar(images[0], ax=axes, orientation='horizontal', fraction=0.06, aspect=50)
    cbar.set_label("percentage [%]", size=15)
    cbar.ax.tick_params(labelsize=13)
    axes[0].set_ylabel('time steps $t$', fontsize=15)

    plt.savefig(output_path, bbox_inches='tight')


if __name__ == "__main__":
    main()