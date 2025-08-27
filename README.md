# Optimization Algorithms Toolkit

This repository provides a hands-on comparison of different gradient-based optimization algorithms for a simple linear regression problem. It serves as a demonstration of software engineering best practices in a data science context, including modular code, clear documentation, and testing.

## Problem Statement

The goal of this project is to explore the convergence behavior of three popular optimization algorithms:

1.  **Gradient Descent (GD)**: The classic, vanilla optimizer.
2.  **Stochastic Gradient Descent (SGD)**: An efficient alternative using mini-batches.
3.  **Adam (Adaptive Moment Estimation)**: A modern, adaptive learning rate method.

By applying these algorithms to a simple, convex optimization problem (linear regression with MSE), we can highlight the scenarios where simpler methods may outperform more complex ones.

## Project Structure

```
optimization-algorithms-toolkit/
├── README.md              # You are here!
├── requirements.txt       # Project dependencies
│
├── notebooks/
│   └── 01_optimizer_comparison.ipynb  # Main experiment notebook
│
├── src/
│   ├── __init__.py
│   ├── data_generator.py    # Generates synthetic data
│   ├── optimizers.py        # GD, SGD, and Adam implementations
│   └── visualization.py     # Plotting functions
│
└── tests/
    └── test_optimizers.py   # Unit tests for the optimizers
```

## Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/<your-username>/optimization-algorithms-toolkit.git
    cd optimization-algorithms-toolkit
    ```

2.  (Optional but recommended) Create and activate a virtual environment:
    ```bash
    python -m venv venv
    # On Windows
    venv\Scripts\activate
    # On macOS/Linux
    source venv/bin/activate
    ```

3.  Install the required dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

All the experiments and visualizations are contained within the main Jupyter Notebook. To run the project, start Jupyter and open the notebook:

```bash
jupyter notebook notebooks/01_optimizer_comparison.ipynb
```

## Key Findings

The primary finding of this experiment is that for a simple, convex optimization problem, the classic **Gradient Descent and SGD algorithms converge significantly faster** than the more complex Adam optimizer.

-   **GD/SGD**: Converged in < 100 iterations.
-   **Adam**: Required ~500 iterations to reach a similar result.

This demonstrates that while adaptive optimizers like Adam are powerful tools for complex problems (e.g., deep learning), they can be outperformed by simpler methods on tasks where the cost landscape is smooth and convex. It highlights the importance of selecting the appropriate tool for the specific problem at hand.

## Future Work

This project can be extended in several ways to further explore optimization and showcase more advanced software engineering skills. Planned improvements include:

-   **Compare on a Non-Convex Problem**: Introduce a problem with local minima to demonstrate the scenarios where adaptive optimizers like Adam excel.
-   **Implement Additional Optimizers**: Add other popular algorithms like RMSprop or Adagrad for a more comprehensive comparison toolkit.
-   **Object-Oriented Refactoring**: Convert the functional code into a more robust, class-based structure (e.g., a `LinearRegression` model class that accepts different `Optimizer` objects).
-   **Implement Learning Rate Scheduling**: Add functionality to decay the learning rate over time, which can improve the stability and performance of SGD.
-   **Enhance Unit Testing**: Expand the test suite in `tests/` to cover all optimizer functions and various edge cases.
