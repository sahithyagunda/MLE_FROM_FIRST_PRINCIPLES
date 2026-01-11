import numpy as np
from data_distribution.gaussian_mle import log_likelihood 
def brute_force_mle(data,mean, sigma):

    means = np.linspace(0,4,400)
    sigmas = np.linspace(0.1,3,300)

    best_log_likelihood = -np.inf
    best_mean = None
    best_sigma = None

    for mean in means:
        for sigma in sigmas:
            n = len(data)
            logg_likelihood = log_likelihood(data,mean,sigma)
            if logg_likelihood > best_log_likelihood:
                best_log_likelihood = logg_likelihood
                best_mean = mean
                best_sigma = sigma
    return best_mean, best_sigma

data = np.array([2.1,19,2.3,1.8,2.0])
mean_estimated, sigma_estimated = brute_force_mle(data,2.0,1.0)
print("Estimated Mean:", mean_estimated)
print("Estimated Sigma:", sigma_estimated)



np.random.seed(0)

true_mean = 2.0
true_sigma = 1.5

data = np.random.normal(true_mean, true_sigma, size=200)
mean_estimated, sigma_estimated = brute_force_mle(data,true_mean,true_sigma)
print("True mean:", true_mean, "Estimated Mean:", mean_estimated)
print("True sigma:", true_sigma, "Estimated Sigma:", sigma_estimated)



"""

-149.16469266602337  -- values can be negative we only compare them -- bigger = better
-193.5646926660234   --- mean = 2.0 performs better than mean = 0.0


Estimated Mean: 4.0      --- “With very little data, parameter estimates can be unstable.”
Estimated Sigma: 3.0


True mean: 2.0 Estimated Mean: 2.1052631578947367        ---- As sample size increased, Estimates moved towards true values, Variability decreased, also verifies consistent property of MLE  MLE n→∞θ
                                                                                                                                                                                            θ^  ------> θ            
True sigma: 1.5 Estimated Sigma: 1.5354515050167226

For small sample sizes, MLE estimates are unstable and sensitive to parameter bounds, 
while for larger samples the estimates converge to the true generating parameters, empirically 
demonstrating the consistency of maximum likelihood estimation.

MLE variance vs Unbiased variance
MLE varaince: 45.99439999999999
Unbiased variance: 57.49299999999999

MLE minimizes negative log-likelihood

It does not minimize bias

𝜎^2    =1/n∑(x−μ)^2  ≠ cd 1/n−1
   𝑀𝐿𝐸

Interpretation:

MLE prioritizes likelihood optimality over unbiased estimation
"""
