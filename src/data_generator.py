import numpy as np


def generate_linear_data(n_samples=100, w_real=2.5, b_real=1.0, noise_scale=1.0, random_seed=42):
    """
    Generates synthetic data for a simple linear regression model.

    The model is of the form: y = w * x + b + noise

    Args:
        n_samples (int): The number of data points to generate.
        w_real (float): The true weight (slope) of the linear model.
        b_real (float): The true bias (intercept) of the linear model.
        noise_scale (float): The standard deviation of the Gaussian noise.
        random_seed (int): Seed for the random number generator for reproducibility.

    Returns:
        tuple: A tuple containing:
            - np.array: The independent variable (x).
            - np.array: The dependent variable (y).
    """
    np.random.seed(random_seed)
    x = np.random.uniform(0, 10, n_samples)
    noise = np.random.normal(loc=0.0, scale=noise_scale, size=x.shape)
    y = w_real * x + b_real + noise
    return x, y
