import numpy as np
import matplotlib.pyplot as plt
from plot_comparisions.likelihood_surface import compute_likelihood_surface
from data_distribution.gaussian_mle import log_likelihood
from data_distribution.bruteforce_mle import brute_force_mle
from data_distribution.gaussian_mle import log_likelihood

np.random.seed(0)
clean_data = np.random.normal(loc=2.0, scale=1.0, size=50)
outlier_data = np.append(clean_data, 30)

mean_range = np.linspace(0, 4, 100)
sigma_range = np.linspace(0.5, 5, 100)

ll_clean = compute_likelihood_surface(clean_data, mean_range, sigma_range)
ll_outlier = compute_likelihood_surface(outlier_data, mean_range, sigma_range)


MU, SIGMA = np.meshgrid(mean_range, sigma_range)

fig = plt.figure(figsize=(14, 6))

# CLEAN DATA
plt.subplot(1, 2, 1)
plt.contourf(MU, SIGMA, ll_clean.T, levels=50)
plt.colorbar()
plt.title("Log-Likelihood Surface (Clean Data)")
plt.xlabel("Mean (μ)")
plt.ylabel("Standard Deviation (σ)")

# OUTLIER DATA
plt.subplot(1, 2, 2)
plt.contourf(MU, SIGMA, ll_outlier.T, levels=50)
plt.colorbar()
plt.title("Log-Likelihood Surface (With Outlier)")
plt.xlabel("Mean (μ)")
plt.ylabel("Standard Deviation (σ)")

plt.tight_layout()
plt.show()
fig.savefig('likelihood_surface_comparison.png', dpi=200, bbox_inches='tight')
plt.close(fig)