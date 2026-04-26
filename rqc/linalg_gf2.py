import numpy as np


def gf2_rank(matrix: np.ndarray) -> int:
    """Return rank over GF(2) using row-reduction on a uint8/bool matrix."""
    if matrix.size == 0:
        return 0

    a = (matrix.astype(np.uint8) & 1).copy()
    rows, cols = a.shape
    rank = 0
    pivot_row = 0

    for col in range(cols):
        if pivot_row >= rows:
            break

        pivot = None
        for r in range(pivot_row, rows):
            if a[r, col]:
                pivot = r
                break

        if pivot is None:
            continue

        if pivot != pivot_row:
            a[[pivot_row, pivot]] = a[[pivot, pivot_row]]

        for r in range(rows):
            if r != pivot_row and a[r, col]:
                a[r, :] ^= a[pivot_row, :]

        rank += 1
        pivot_row += 1

    return rank
