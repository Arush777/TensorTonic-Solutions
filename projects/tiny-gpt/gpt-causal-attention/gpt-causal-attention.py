import math
import torch

import torch.nn.functional as F
import math
def causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple:
    d_k = q.shape[-1]
    T = q.shape[-2]
    scores = q @ k.transpose(-2,-1)
    normalized_scores = scores / math.sqrt(d_k)
    causal_mask = torch.tril(torch.ones(T,T ,dtype = torch.bool))
    normalized_scores = normalized_scores.masked_fill(~causal_mask , -1e9)
    weights = F.softmax(normalized_scores , dim = -1)
    out = weights @ v
    return [out,weights]
    
    
    
