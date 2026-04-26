from __future__ import annotations

import numpy as np

from .linalg_gf2 import gf2_rank
from .stabilizer import StabilizerTableau


def entropy_via_local_stabilizer_dim(state: StabilizerTableau, subsystem: list[int]) -> int:
    """Compute S(A) = |A| - dim(S_A) for a pure stabilizer state."""
    n = state.n
    if not subsystem:
        return 0

    subsystem_set = set(subsystem)
    complement = [q for q in range(n) if q not in subsystem_set]

    s = state.stabilizer_binary_matrix()
    b_cols = complement + [n + q for q in complement]

    if not b_cols:
        dim_s_a = n
    else:
        rank_b = gf2_rank(s[:, b_cols])
        dim_s_a = n - rank_b

    return len(subsystem) - dim_s_a


def mutual_information(state: StabilizerTableau, a: list[int], b: list[int]) -> int:
    """Compute I(A:B) = S(A) + S(B) - S(A union B)."""
    union = sorted(set(a).union(b))
    sa = entropy_via_local_stabilizer_dim(state, a)
    sb = entropy_via_local_stabilizer_dim(state, b)
    sab = entropy_via_local_stabilizer_dim(state, union)
    return sa + sb - sab
