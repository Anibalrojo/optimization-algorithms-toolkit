import matplotlib.pyplot as plt

def plot_data(x, y, w_real=None, b_real=None):
    """
    Plots the generated data points and the true linear model (if provided).

    Args:
        x (np.array): The independent variable.
        y (np.array): The dependent variable.
        w_real (float, optional): The true weight (slope).
        b_real (float, optional): The true bias (intercept).
    """
    plt.figure(figsize=(8, 5))
    plt.scatter(x, y, color='royalblue', alpha=0.7, label='Data with noise')
    if w_real is not None and b_real is not None:
        plt.plot(x, w_real * x + b_real, color='tomato', label='True model (no noise)')
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Linear Regression Data")
    plt.legend()
    plt.grid(True)
    plt.show()

def plot_optimization_history(cost_hist, w_hist, b_hist, title_suffix=""):
    """
    Plots the evolution of the cost and parameters during optimization.

    Args:
        cost_hist (list): History of the cost (MSE) values.
        w_hist (list): History of the weight (w) values.
        b_hist (list): History of the bias (b) values.
        title_suffix (str, optional): A suffix to add to the plot titles (e.g., "(GD)").
    """
    plt.figure(figsize=(12, 5))
    
    num_steps = len(cost_hist)
    step_label = "Epoch" if num_steps <= 100 else "Iteration" # Simple heuristic

    # Plot Cost History
    plt.subplot(1, 2, 1)
    plt.plot(range(num_steps), cost_hist, marker='o', linestyle='-')
    plt.xlabel(step_label)
    plt.ylabel("Cost (MSE)")
    plt.title(f"Cost Evolution {title_suffix}")
    plt.grid(True)

    # Plot Parameter History
    plt.subplot(1, 2, 2)
    plt.plot(range(num_steps), w_hist, label='w (slope)')
    plt.plot(range(num_steps), b_hist, label='b (bias)')
    plt.xlabel(step_label)
    plt.ylabel("Parameter Values")
    plt.title(f"Parameter Trajectory {title_suffix}")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()
