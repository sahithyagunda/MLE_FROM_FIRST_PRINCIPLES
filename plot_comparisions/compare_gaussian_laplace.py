from data_distribution.laplace_mle import laplace_mle
from data_distribution.bruteforce_mle import brute_force_mle
import numpy as np


data = np.append(np.random.normal(2,1,50), 30)

gauss_mu, gauss_sigma = brute_force_mle(data, None, None)
lap_mu, lap_b = laplace_mle(data)

print("Gaussian MLE:", gauss_mu, gauss_sigma)
print("Laplace MLE:", lap_mu, lap_b)
