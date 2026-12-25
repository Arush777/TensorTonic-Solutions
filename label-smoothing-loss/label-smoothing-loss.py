import math
import numpy as np

def label_smoothing_loss(predictions: list, target: int, epsilon: float) -> float:
    y_hat = np.array(predictions)
    y = (np.arange(len(y_hat)) == target).astype(float)
    y_smooth = (1-epsilon)*y  + epsilon/len(y_hat)
    loss = -np.sum(y_smooth*np.log(y_hat))
    return loss