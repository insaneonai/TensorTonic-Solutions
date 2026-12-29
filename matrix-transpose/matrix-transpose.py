import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    # Write code here
    rows = len(A)
    cols = len(A[0])
    transpose = np.empty((cols,rows))

    for row in range(rows):
        transpose[:, row] = A[row]

    return transpose
