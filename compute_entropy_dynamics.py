from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rqc.data_io import save_npz_with_metadata
from rqc.simulate import build_run_metadata, run_entropy_dynamics


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute entropy dynamics for monitored random Clifford circuits.")
    parser.add_argument("--L", type=int, default=128, help="System size (number of qubits).")
    parser.add_argument("--steps", type=int, default=256, help="Number of circuit time steps.")
    parser.add_argument("--trajectories", type=int, default=64, help="Number of quantum trajectories.")
    parser.add_argument("--seed", type=int, default=1234, help="Random seed.")
    parser.add_argument(
        "--p-list",
        type=float,
        nargs="+",
        default=[0.00, 0.02, 0.05, 0.07, 0.10, 0.15, 0.20, 0.30,0.50],
        help="Measurement probabilities to scan.",
    )
    parser.add_argument(
        "--initial-states",
        type=str,
        nargs="+",
        default=["product", "volume_law"],
        choices=["product", "volume_law"],
        help="Initial pure states to run.",
    )
    parser.add_argument(
        "--clifford-depth",
        type=int,
        default=1,
        help="Deprecated compatibility argument; random 2-qubit Clifford now uses one lookup-table draw per gate.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Number of worker processes for parallel trajectories (0 = all CPU cores).",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/entropy_dynamics.npz"), help="Output NPZ path.")
    args = parser.parse_args()

    p_values = np.array(args.p_list, dtype=np.float64)
    data: dict[str, np.ndarray] = {"p_values": p_values}

    for init in args.initial_states:
        means = np.zeros((len(p_values), args.steps + 1), dtype=np.float64)
        stds = np.zeros((len(p_values), args.steps + 1), dtype=np.float64)
        times = None

        for i, p in enumerate(p_values):
            result = run_entropy_dynamics(
                n_qubits=args.L,
                n_steps=args.steps,
                p_meas=float(p),
                n_trajectories=args.trajectories,
                initial_state=init,
                seed=args.seed + i + (0 if init == "product" else 100_000),
                clifford_depth=args.clifford_depth,
                n_workers=args.workers,
            )
            times = result.times
            means[i, :] = result.entropy_mean
            stds[i, :] = result.entropy_std

        data[f"times_{init}"] = times
        data[f"entropy_mean_{init}"] = means
        data[f"entropy_std_{init}"] = stds

    metadata = build_run_metadata(
        task="entropy_dynamics",
        L=args.L,
        steps=args.steps,
        trajectories=args.trajectories,
        seed=args.seed,
        clifford_depth=args.clifford_depth,
        workers=args.workers,
        p_list=list(map(float, p_values)),
        initial_states=args.initial_states,
        subsystem="A = first L/2 qubits",
    )

    save_npz_with_metadata(args.output, data, metadata)
    print(f"Saved entropy dynamics data to: {args.output}")


if __name__ == "__main__":
    main()
