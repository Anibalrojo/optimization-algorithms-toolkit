import numpy as np
import pytest

# Add the project root to the Python path to allow importing from `src`
import sys
import os
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

from src.optimizers import calculate_gradient

def test_calculate_gradient():
    """
    Tests the calculate_gradient function with a simple, known case.
    """
    # --- Setup ---
    # Define a simple dataset where the gradient is easy to calculate by hand.
    x = np.array([1, 2])
    y = np.array([3, 5])  # True line is y = 2x + 1
    
    # Let's test the gradient at w=1, b=1
    w, b = 1, 1
    
    # --- Expected Gradient Calculation (by hand) ---
    # y_pred = w*x + b = [1*1 + 1, 1*2 + 1] = [2, 3]
    # error = y - y_pred = [3-2, 5-3] = [1, 2]
    # grad_w = (-2/N) * sum(x * error) = (-2/2) * (1*1 + 2*2) = -1 * 5 = -5
    # grad_b = (-2/N) * sum(error) = (-2/2) * (1 + 2) = -1 * 3 = -3
    expected_grad_w = -5.0
    expected_grad_b = -3.0
    
    # --- Action ---
    # Calculate the gradient using the function
    grad_w, grad_b = calculate_gradient(x, y, w, b)
    
    # --- Assert ---
    # Check if the calculated gradients are close to the expected values
    assert grad_w == pytest.approx(expected_grad_w)
    assert grad_b == pytest.approx(expected_grad_b)
