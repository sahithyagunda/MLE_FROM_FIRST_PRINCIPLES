import numpy as np
import matplotlib.pyplot as plt
from data_distribution.gaussian_mle import log_likelihood

np.random.seed(0)
data = np.random.normal(2.0, 1.0, size=50)

mu_values = np.linspace(0, 4, 200)
sigma_fixed = 1.0

ll_mu = [log_likelihood(data, mu, sigma_fixed) for mu in mu_values]

fig = plt.figure(figsize=(7,5))
plt.plot(mu_values, ll_mu)
plt.xlabel("Mean (μ)")
plt.ylabel("Log-Likelihood")
plt.title("Effect of Mean on Log-Likelihood (σ fixed)")
plt.show()

fig.savefig('mu_effect.png', dpi=200, bbox_inches='tight')
plt.close(fig)