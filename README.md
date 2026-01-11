### Maximum Likelihood Estimation (MLE) From First Principles– Gaussian and Robust Analysis Overview

This project implements Maximum Likelihood Estimation (MLE) from First Principles without using any machine learning libraries. The main objective is to deeply understand how MLE works mathematically, algorithmically, and visually. Instead of calling built-in functions, all likelihood computations, optimizations, and comparisons are implemented using basic NumPy operations. The project focuses on the Gaussian distribution, which is one of the most important probability distributions in statistics and machine learning.

A major motivation of this project is to study how MLE behaves in the presence of outliers, since real-world data is rarely clean. To address this, the project compares Gaussian MLE, which is sensitive to outliers, with Laplace MLE, which is more robust. Multiple visualization techniques are used to show how likelihood changes with respect to model parameters. These visualizations make the optimization process easy to understand intuitively.

This project demonstrates not only theoretical understanding but also practical implementation skills. It is designed to be suitable for academic evaluation and research-oriented study. The complete workflow includes brute-force optimization, gradient-based optimization, likelihood surface visualization, and robustness analysis.

### Gaussian Log-Likelihood Function

The foundation of this project is the Gaussian log-likelihood function, which measures how well a given mean and standard deviation explain the observed data. Instead of working with likelihood directly, the log-likelihood is used because it simplifies multiplication into summation and improves numerical stability.

The Gaussian log-likelihood depends on three key components: the number of data points, the variance (or standard deviation), and the squared distance between data points and the mean. As the mean moves closer to the center of the data, the log-likelihood increases. Similarly, when the standard deviation appropriately matches the data spread, the likelihood becomes higher.

This project explicitly shows that choosing incorrect parameters leads to a sharp decrease in log-likelihood. When an extreme outlier is introduced, the log-likelihood penalizes small variance heavily. This forces the model to increase the estimated variance to accommodate the outlier. This behavior explains why Gaussian MLE is not robust to outliers.

By computing the log-likelihood manually, this project demonstrates a strong understanding of probability theory and statistical modeling fundamentals.

### Brute-Force MLE Optimization

Brute-force MLE is implemented by searching over a grid of possible mean and standard deviation values. For each pair of parameters, the log-likelihood is computed and compared. The parameters that produce the highest log-likelihood are selected as the MLE estimates.

Although brute-force optimization is computationally expensive, it has a major educational advantage. It guarantees finding the global maximum within the search range and clearly demonstrates how MLE works as an optimization problem. This approach avoids hidden assumptions and black-box behavior.

In clean data scenarios, the brute-force method successfully recovers values close to the true mean and standard deviation used to generate the data. When an extreme outlier is introduced, the estimated mean shifts and the estimated standard deviation increases significantly. This clearly shows how one abnormal data point can dominate Gaussian MLE.

This section proves that MLE is a likelihood maximization problem rather than a simple formula. It also builds intuition for why optimization strategies matter in statistical estimation.

### Gradient-Based MLE Optimization

To complement brute-force optimization, a gradient ascent approach is implemented. Instead of evaluating all parameter combinations, this method updates parameters iteratively using gradients of the log-likelihood.

The gradient with respect to the mean depends on how far data points are from the current estimate. The gradient with respect to the standard deviation depends on both the spread of the data and the number of observations. By following these gradients, the parameters move toward higher likelihood regions.

This implementation highlights the connection between MLE and optimization techniques used in machine learning, such as gradient descent. It also shows why learning rates and numerical stability are important. A small constraint is added to prevent the standard deviation from becoming zero or negative.

While gradient-based methods are faster than brute-force search, they can be sensitive to initialization and step size. This comparison helps explain why visualizing likelihood surfaces is useful before choosing an optimization method.

### Likelihood Surface Visualization

The likelihood surface plots show how the log-likelihood changes across different values of mean and standard deviation. These plots convert abstract equations into an intuitive geometric form.

For clean data, the likelihood surface has a smooth, well-defined peak. This peak represents the optimal parameter values. The contours are symmetric and concentrated, indicating stable estimation.

When an outlier is added, the shape of the likelihood surface changes dramatically. The peak shifts toward a larger mean and much larger standard deviation. The surface becomes flatter in certain directions, indicating increased uncertainty.

These plots clearly demonstrate that outliers distort the likelihood landscape. Instead of relying on numbers alone, the visual evidence strongly supports the conclusion that Gaussian MLE is sensitive to extreme values.

## Effect of Mean on Log-Likelihood (μ Effect)

The μ-effect plot shows how the log-likelihood changes when the mean varies while keeping the standard deviation fixed. The curve has a clear concave shape, with a single maximum.

This maximum corresponds to the optimal mean estimate. When the mean is too small or too large, the squared error term increases, reducing the log-likelihood. This explains why MLE prefers means close to the data center.

The smooth shape of the curve confirms that the likelihood function is well-behaved and differentiable. This justifies the use of gradient-based optimization methods.

This visualization helps understand MLE as a continuous optimization problem rather than a discrete formula.

## Effect of Standard Deviation on Log-Likelihood (σ Effect)

The σ-effect plot shows how log-likelihood changes when the standard deviation varies while keeping the mean fixed. The curve initially rises and then falls, forming a clear maximum.

Very small values of σ result in extremely low likelihood because data points cannot be explained by such a narrow distribution. Very large values of σ also reduce likelihood because the distribution becomes too flat.

The maximum represents the optimal balance between data fit and spread. When an outlier exists, this maximum shifts toward a higher σ value.

This plot explains why Gaussian MLE increases variance in the presence of outliers and provides a strong visual justification for robustness analysis.

## Gaussian vs Laplace MLE (Robustness Analysis)

To address the weakness of Gaussian MLE, Laplace MLE is implemented and compared. Laplace MLE estimates the location parameter using the median instead of the mean. This makes it less sensitive to extreme values.

In the presence of an outlier, Gaussian MLE shifts both mean and variance significantly. Laplace MLE, however, remains close to the central data mass. The scale parameter increases only moderately.

This comparison clearly demonstrates that robustness depends on the assumed distribution. Gaussian models penalize large deviations quadratically, while Laplace models penalize them linearly.

This section highlights an important real-world lesson: model choice matters as much as optimization. Robust statistical methods are essential when working with noisy or imperfect data.