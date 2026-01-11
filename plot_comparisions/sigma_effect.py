import numpy as np
import matplotlib.pyplot as plt
from data_distribution.gaussian_mle import log_likelihood 

np.random.seed(0)
data = np.random.normal(2.0, 1.0, size=50)

sigma_values = np.linspace(0.1, 4, 200)
mu_fixed = np.mean(data)

ll_sigma = [log_likelihood(data, mu_fixed, sigma) for sigma in sigma_values]

fig = plt.figure(figsize=(7,5))
plt.plot(sigma_values, ll_sigma)
plt.xlabel("Standard Deviation (σ)")
plt.ylabel("Log-Likelihood")
plt.title("Effect of σ on Log-Likelihood (μ fixed)")
plt.show()

fig.savefig('sigma_effect.png', dpi=200, bbox_inches='tight')
plt.close(fig)