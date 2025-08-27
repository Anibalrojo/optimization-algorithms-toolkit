import numpy as np


def calculate_gradient(x, y, w, b):
    """
    Calculates the partial gradients of the MSE cost function with respect to w and b.

    Args:
        x (np.array): Input vector or independent variable.
        y (np.array): Vector of true values or observed outputs.
        w (float): Current slope of the linear model.
        b (float): Current intercept of the linear model.

    Returns:
        tuple: A tuple containing:
            - float: The partial gradient of the cost function with respect to w.
            - float: The partial gradient of the cost function with respect to b.
    """
    n_samples = x.shape[0]
    y_pred = w * x + b
    error = y - y_pred

    grad_w = (-2 / n_samples) * np.sum(x * error)
    grad_b = (-2 / n_samples) * np.sum(error)

    return grad_w, grad_b


def calculate_mse(x, y, w, b):
    """
    Calculates the Mean Squared Error (MSE) between the model's predictions and the true values.

    Args:
        x (np.array): Input vector or independent variable.
        y (np.array): Vector of true values or observed outputs.
        w (float): Current slope of the linear model.
        b (float): Current bias (intercept) of the linear model.

    Returns:
        float: The MSE value.
    """
    n_samples = x.shape[0]
    y_pred = w * x + b
    error = y - y_pred
    mse = (1 / n_samples) * np.sum(error ** 2)
    return mse


def gradient_descent(x, y, w_init=0.0, b_init=0.0, learning_rate=0.01, n_iter=50):
    """
    Implements classic Gradient Descent for linear regression.

    Args:
        x (np.array): Input data.
        y (np.array): Output data.
        w_init (float): Initial value for the slope w.
        b_init (float): Initial value for the bias b.
        learning_rate (float): The learning rate.
        n_iter (int): The number of iterations.

    Returns:
        tuple: A tuple containing the history of w, b, and the cost function.
    """
    w, b = w_init, b_init
    w_hist, b_hist, cost_hist = [], [], []

    for _ in range(n_iter):
        grad_w, grad_b = calculate_gradient(x, y, w, b)
        w -= learning_rate * grad_w
        b -= learning_rate * grad_b
        w_hist.append(w)
        b_hist.append(b)
        cost_hist.append(calculate_mse(x, y, w, b))

    return w_hist, b_hist, cost_hist


def sgd_minibatch(x, y, w_init=0.0, b_init=0.0, learning_rate=0.01, n_epochs=50, batch_size=10):
    """
    Implements Stochastic Gradient Descent (SGD) with mini-batches for linear regression.

    Args:
        x (np.array): Independent variable.
        y (np.array): Dependent variable.
        w_init (float): Initial value for the slope.
        b_init (float): Initial value for the bias.
        learning_rate (float): The learning rate.
        n_epochs (int): The number of epochs.
        batch_size (int): The size of each mini-batch.

    Returns:
        tuple: A tuple containing the history of w, b, and cost per epoch.
    """
    n_samples = x.shape[0]
    w, b = w_init, b_init
    w_hist, b_hist, cost_hist = [], [], []

    for _ in range(n_epochs):
        indices = np.random.permutation(n_samples)
        x_shuffled = x[indices]
        y_shuffled = y[indices]

        for i in range(0, n_samples, batch_size):
            x_batch = x_shuffled[i:i + batch_size]
            y_batch = y_shuffled[i:i + batch_size]

            grad_w, grad_b = calculate_gradient(x_batch, y_batch, w, b)

            w -= learning_rate * grad_w
            b -= learning_rate * grad_b

        w_hist.append(w)
        b_hist.append(b)
        cost_hist.append(calculate_mse(x, y, w, b))

    return w_hist, b_hist, cost_hist


def adam_optimizer(x, y, w_init=0.0, b_init=0.0, learning_rate=0.01,
                   beta1=0.9, beta2=0.999, epsilon=1e-8, n_epochs=100):
    """
    Implements the Adam optimizer for simple linear regression.

    Args:
        x (np.array): Independent variable (inputs).
        y (np.array): Dependent variable (observed outputs).
        w_init (float): Initial value for the slope w.
        b_init (float): Initial value for the bias b.
        learning_rate (float): The learning rate alpha.
        beta1 (float): Decay rate for the first moment (gradient average).
        beta2 (float): Decay rate for the second moment (squared gradient average).
        epsilon (float): Small value to prevent division by zero.
        n_epochs (int): Total number of training epochs.

    Returns:
        tuple: A tuple containing the history of w, b, and cost per epoch.
    """
    w, b = w_init, b_init
    m_w, v_w = 0.0, 0.0
    m_b, v_b = 0.0, 0.0
    w_hist, b_hist, cost_hist = [], [], []

    for t in range(1, n_epochs + 1):
        grad_w, grad_b = calculate_gradient(x, y, w, b)

        m_w = beta1 * m_w + (1 - beta1) * grad_w
        v_w = beta2 * v_w + (1 - beta2) * (grad_w ** 2)
        m_b = beta1 * m_b + (1 - beta1) * grad_b
        v_b = beta2 * v_b + (1 - beta2) * (grad_b ** 2)

        m_w_hat = m_w / (1 - beta1 ** t)
        v_w_hat = v_w / (1 - beta2 ** t)
        m_b_hat = m_b / (1 - beta1 ** t)
        v_b_hat = v_b / (1 - beta2 ** t)

        w -= learning_rate * m_w_hat / (np.sqrt(v_w_hat) + epsilon)
        b -= learning_rate * m_b_hat / (np.sqrt(v_b_hat) + epsilon)

        w_hist.append(w)
        b_hist.append(b)
        cost_hist.append(calculate_mse(x, y, w, b))

    return w_hist, b_hist, cost_hist
