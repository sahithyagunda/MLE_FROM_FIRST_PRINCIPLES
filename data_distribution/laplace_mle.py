import numpy as np

def laplace_mle(data):
    mu_hat = np.median(data)
    b_hat = np.mean(np.abs(data - mu_hat))
    return mu_hat, b_hat
