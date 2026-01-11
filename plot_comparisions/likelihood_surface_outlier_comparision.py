import numpy as np
import matplotlib.pyplot as plt
from data_distribution.gaussian_mle import log_likelihood
from data_distribution.bruteforce_mle import brute_force_mle



np.random.seed(0)
clean_data = np.random.normal(2.0, 1.0, size=50)
outlier_data = np.append(clean_data, 30)


mean_range = np.linspace(0, 4, 100)
sigma_range = np.linspace(0.5, 5, 100)

def compute_surface(data):
    surface = np.zeros((len(mean_range), len(sigma_range)))
    for i, mean in enumerate(mean_range):
        for j, sigma in enumerate(sigma_range):
            surface[i, j] = log_likelihood(data, mean, sigma)
    return surface

likelihood_clean = compute_surface(clean_data)
likelihood_outlier = compute_surface(outlier_data)

mean_clean, sigma_clean = brute_force_mle(clean_data,None, None)
mean_outlier, sigma_outlier = brute_force_mle(outlier_data,None, None)

MU, SIGMA = np.meshgrid(mean_range, sigma_range)

fig = plt.figure(figsize=(14,6))

# Clean
plt.subplot(1,2,1)
plt.contourf(MU, SIGMA, likelihood_clean.T, levels=50)
plt.scatter(mean_clean, sigma_clean, color='red', s=70)
plt.title("Clean Data")
plt.xlabel("μ")
plt.ylabel("σ")

# Outlier
plt.subplot(1,2,2)
plt.contourf(MU, SIGMA, likelihood_outlier.T, levels=50)
plt.scatter(mean_outlier, sigma_outlier, color='red', s=70)
plt.title("With Outlier")
plt.xlabel("μ")
plt.ylabel("σ")

plt.tight_layout()
plt.show()
fig.savefig('likelihood_surface_comparison_clean_outlier_data.png', dpi=200, bbox_inches='tight')
plt.close(fig)
