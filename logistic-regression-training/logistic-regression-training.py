import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    # Write code here
    W = np.zeros(X.shape[1], dtype=np.float64)
    N = len(X)
    b = 0.0

    for _ in range(steps):
    
        z = X@W + b
    
        p = _sigmoid(z)

        error = p - y
    
        dldw = (X.T @ error)/N
        dldb = error.mean()

        W = W - lr*dldw
        b = b - lr*dldb

    return (W, b)