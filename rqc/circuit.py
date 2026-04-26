from __future__ import annotations

import numpy as np

from .stabilizer import StabilizerTableau


def brick_layer_pairs(n_qubits: int, layer: int) -> list[tuple[int, int]]:
    """Nearest-neighbor brick-layer pairs for open boundary conditions."""
    start = layer % 2
    return [(i, i + 1) for i in range(start, n_qubits - 1, 2)]


def apply_unitary_layer(
    state: StabilizerTableau,
    layer: int,
    rng: np.random.Generator,
    clifford_depth: int,
) -> None:
    for i, j in brick_layer_pairs(state.n, layer):
        state.apply_random_two_qubit_clifford(i, j, rng, depth=clifford_depth)


def apply_measurement_layer(
    state: StabilizerTableau,
    p_meas: float,
    rng: np.random.Generator,
) -> None:
    for q in range(state.n):
        if rng.random() < p_meas:
            state.measure_z(q, rng)
