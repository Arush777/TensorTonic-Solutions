import numpy as np

def cross_entropy_loss(y_true: list[int], y_pred: list[list[float]]) -> float:
    y = np.array(y_true)
    y_hat = np.array(y_pred)
    probs = y_hat[np.arange(len(y)) , y]
    loss = - np.mean(np.log(probs))
    return loss