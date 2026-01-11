import numpy as np

def log_likelihood(data,mean,sigma):

    n = len(data)
    return(-n/2 * np.log(2*np.pi) -n * np.log(sigma) - np.sum((data - mean)**2)/(2*sigma**2))

data = np.array([2.1,19,2.3,1.8,2.0]) ## 19 is extereme outlier -- increases variance and mean--which means MLE is not robust to outliers

print(log_likelihood(data,2.0,1.0))     ## 2.0 as higher likelohood than 0.0
print(log_likelihood(data,0.0,1.0))