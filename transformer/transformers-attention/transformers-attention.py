import torch
import torch.nn.functional as F
import math

def scaled_dot_product_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    d_k = Q.shape[-1]
    scores = Q@ K.transpose(-2,-1) 
    normalized_scores = scores / math.sqrt(d_k)
    weights = F.softmax(normalized_scores,dim=-1)
    out = weights @ V
   

    return out