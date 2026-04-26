from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import os
import time
from typing import Iterable

import numpy as np

from .circuit import apply_measurement_layer, apply_unitary_layer
from .observables import entropy_via_local_stabilizer_dim, mutual_information
from .stabilizer import StabilizerTableau


@dataclass
class EntropyDynamicsResult:
    times: np.ndarray
    entropy_mean: np.ndarray
    entropy_std: np.ndarray


@dataclass
class MutualInfoResult:
    p_values: np.ndarray
    mi_mean: np.ndarray
    mi_std: np.ndarray


def _resolve_workers(n_workers: int | None) -> int:
    """Return a valid worker count; 0/None means auto-detect CPU count."""
    if n_workers is None:
        return 1
    if n_workers == 0:
        return max(1, os.cpu_count() or 1)
    return max(1, int(n_workers))


def _prepare_state(n_qubits: int, initial_state: str, rng: np.random.Generator, warmup_steps: int, clifford_depth: int) -> StabilizerTableau:
    state = StabilizerTableau(n_qubits)
    if initial_state == "product":
        return state
    if initial_state == "volume_law":
        for layer in range(warmup_steps):
            apply_unitary_layer(state, layer, rng, clifford_depth)
        return state
    raise ValueError(f"Unknown initial_state: {initial_state}")


def _entropy_trajectory_worker(
    seed: int,
    n_qubits: int,
    n_steps: int,
    p_meas: float,
    initial_state: str,
    warmup_steps: int,
    clifford_depth: int,
) -> np.ndarray:
    """Run one entropy trajectory and return S(A,t) for all times."""
    traj_rng = np.random.default_rng(seed)
    subsystem = list(range(n_qubits // 2))
    state = _prepare_state(n_qubits, initial_state, traj_rng, warmup_steps, clifford_depth)

    values = np.zeros(n_steps + 1, dtype=np.float64)
    values[0] = entropy_via_local_stabilizer_dim(state, subsystem)

    for t in range(1, n_steps + 1):
        apply_unitary_layer(state, t - 1, traj_rng, clifford_depth)
        apply_measurement_layer(state, p_meas, traj_rng)
        values[t] = entropy_via_local_stabilizer_dim(state, subsystem)

    return values


def _mutual_info_trajectory_worker(
    seed: int,
    n_qubits: int,
    n_steps: int,
    p_meas: float,
    clifford_depth: int,
) -> float:
    """Run one trajectory and return long-distance mutual information at final time."""
    traj_rng = np.random.default_rng(seed)
    state = StabilizerTableau(n_qubits)

    block = n_qubits // 8
    a = list(range(0, block))
    b = list(range(n_qubits // 2, n_qubits // 2 + block))

    for t in range(n_steps):
        apply_unitary_layer(state, t, traj_rng, clifford_depth)
        apply_measurement_layer(state, p_meas, traj_rng)

    return float(mutual_information(state, a, b))


def run_entropy_dynamics(
    n_qubits: int,
    n_steps: int,
    p_meas: float,
    n_trajectories: int,
    initial_state: str,
    seed: int,
    clifford_depth: int = 12,
    warmup_steps: int | None = None,
    n_workers: int = 1,
) -> EntropyDynamicsResult:
    rng = np.random.default_rng(seed)
    warmup_steps = warmup_steps if warmup_steps is not None else max(4 * n_qubits, 64)
    workers = _resolve_workers(n_workers)
    seeds = [int(rng.integers(0, 2**63 - 1)) for _ in range(n_trajectories)]

    if workers == 1:
        rows = [
            _entropy_trajectory_worker(
                s,
                n_qubits,
                n_steps,
                p_meas,
                initial_state,
                warmup_steps,
                clifford_depth,
            )
            for s in seeds
        ]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            rows = list(
                ex.map(
                    _entropy_trajectory_worker,
                    seeds,
                    [n_qubits] * n_trajectories,
                    [n_steps] * n_trajectories,
                    [p_meas] * n_trajectories,
                    [initial_state] * n_trajectories,
                    [warmup_steps] * n_trajectories,
                    [clifford_depth] * n_trajectories,
                )
            )

    values = np.vstack(rows)

    return EntropyDynamicsResult(
        times=np.arange(n_steps + 1, dtype=np.int64),
        entropy_mean=values.mean(axis=0),
        entropy_std=values.std(axis=0),
    )


def run_mutual_information_scan(
    n_qubits: int,
    p_values: Iterable[float],
    n_steps: int,
    n_trajectories: int,
    seed: int,
    clifford_depth: int = 12,
    n_workers: int = 1,
) -> MutualInfoResult:
    rng = np.random.default_rng(seed)
    p_values = np.array(list(p_values), dtype=np.float64)
    workers = _resolve_workers(n_workers)

    all_means = np.zeros_like(p_values)
    all_stds = np.zeros_like(p_values)

    for idx, p_meas in enumerate(p_values):
        seeds = [int(rng.integers(0, 2**63 - 1)) for _ in range(n_trajectories)]
        if workers == 1:
            traj_values = np.array(
                [
                    _mutual_info_trajectory_worker(s, n_qubits, n_steps, float(p_meas), clifford_depth)
                    for s in seeds
                ],
                dtype=np.float64,
            )
        else:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                traj_values = np.array(
                    list(
                        ex.map(
                            _mutual_info_trajectory_worker,
                            seeds,
                            [n_qubits] * n_trajectories,
                            [n_steps] * n_trajectories,
                            [float(p_meas)] * n_trajectories,
                            [clifford_depth] * n_trajectories,
                        )
                    ),
                    dtype=np.float64,
                )

        all_means[idx] = traj_values.mean()
        all_stds[idx] = traj_values.std()

    return MutualInfoResult(p_values=p_values, mi_mean=all_means, mi_std=all_stds)


def build_run_metadata(**kwargs) -> dict:
    metadata = dict(kwargs)
    metadata["timestamp_unix"] = time.time()
    metadata["model"] = "1D brick-layer random Clifford + single-site Z measurements"
    metadata["state_type"] = "pure stabilizer trajectory"
    return metadata
