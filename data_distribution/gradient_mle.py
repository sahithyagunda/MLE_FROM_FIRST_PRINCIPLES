from bruteforce_mle import brute_force_mle
def gradient_mle(data,learning_rate=0.01,num_iterations=1000):
    """
    Compute the gradient of the Maximum Likelihood Estimation (MLE) loss
    with respect to the model parameters.

    Args:
        data: The observed data used for MLE.
        model: A probabilistic model that defines the likelihood function.
        params: The parameters of the model for which to compute the gradient.

    Returns:
        A dictionary mapping each parameter to its corresponding gradient.
    """

    mu = 0.0
    sigma = 1.0
    n = len(data)

    for iteration in range(num_iterations):
       # ∂μ/∂ℓ​=σ21​∑(xi​−(μ)
       derivative_mu = sum((x - mu) for x in data)/(sigma**2)

       # ∂σ/∂ℓ​=−σ/n​+1\σ^3​∑(xi​−μ)2
       derivative_sigma = (-n)/(sigma) + sum((x-mu)**2 for x in data)/(sigma**3)

       mu += learning_rate * derivative_mu
       sigma += learning_rate * derivative_sigma

       sigma = max(sigma, 1e-6)
    return mu, sigma

import numpy as np
data = np.array([2.1,19,2.3,1.8,2.0])
print("MLE varaince:",np.var(data))
print("Unbiased variance:", np.var(data, ddof=1))

data_clean = np.random.normal(2, 1, 50)
data_outlier = np.append(data_clean, 30)

print(brute_force_mle(data_clean,2.0,1.0))
print(brute_force_mle(data_outlier,2.0,1.0))