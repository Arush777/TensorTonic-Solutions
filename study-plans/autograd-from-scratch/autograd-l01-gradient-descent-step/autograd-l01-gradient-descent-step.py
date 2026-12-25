import numpy as np

def gradient_descent_step(values: list, gradients: list, learning_rate: float) -> tuple[list, float]:
    """
    Returns a fresh list of updated values and the predicted objective change.
    """
    values = np.array(values)
    grad =  np.array(gradients)

    new_values = values - learning_rate*grad
    objective = np.sum(grad*(new_values-values))

    return [new_values,objective]
