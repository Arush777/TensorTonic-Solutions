import numpy as np

def adagrad_step(w: list, g: list, G: list, lr: float = 0.01, eps: float = 1e-8) -> dict:
    grads = np.array(g)
    G = np.array(G)
    w = np.array(w)
    new_G = G + np.square(grads)

    new_w = w - lr*(grads/np.sqrt(new_G+eps))

    return {"new_w": new_w, "new_G": new_G}
                    

   