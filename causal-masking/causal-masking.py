import numpy as np
import torch

def apply_causal_mask(scores: np.ndarray, mask_value: float = -1e9) -> np.ndarray:
    T = scores.shape[-1]
    scores = torch.from_numpy(scores)
    causal_mask = torch.tril(torch.ones(T,T,dtype=torch.bool))
    scores = scores.masked_fill(~causal_mask,mask_value)
    scores = scores.numpy()
    return scores
    