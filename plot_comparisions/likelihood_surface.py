import numpy as np
import matplotlib.pyplot as plt
from data_distribution.gaussian_mle import log_likelihood

np.random.seed(0)
data = np.random.normal(2.0, 1.5, size=100)
mean_range = np.linspace(1,3, 200)
sigma_range = np.linspace(0.8, 2.5, 100)

## computing loglikelihood surface
log_likelihood_surface = np.zeros((len(mean_range), len(sigma_range)))
for i, mean in enumerate(mean_range):
    for j, sigma in enumerate(sigma_range):
        log_likelihood_surface[i, j] = log_likelihood(data, mean, sigma)

mean, sigma = np.meshgrid(mean_range, sigma_range)
fig = plt.figure(figsize=(10, 6))
cp = plt.contourf(mean, sigma, log_likelihood_surface.T, levels=50, cmap='viridis')
plt.colorbar(cp)
plt.title('Log-Likelihood Surface')
plt.xlabel('Mean')
plt.ylabel('Sigma')
plt.title('Log-Likelihood Surface for Gaussian MLE')
plt.show()

## save the counter plot
fig.savefig('likelihood_surface.png', dpi=200, bbox_inches='tight')
plt.close(fig)