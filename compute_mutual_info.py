from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rqc.data_io import save_npz_with_metadata
from rqc.simulate import build_run_metadata, run_mutual_information_scan


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute long-distance mutual information for monitored random Clifford circuits.")
    parser.add_argument("--L", type=int, default=128, help="System size (number of qubits).")
    parser.add_argument("--steps", type=int, default=256, help="Number of circuit time steps before measurement.")
    parser.add_argument("--trajectories", type=int, default=128, help="Number of trajectories per p.")
    parser.add_argument("--seed", type=int, default=4321, help="Random seed.")
    parser.add_argument(
        "--p-list",
        type=float,
        nargs="+",
        default=[0.00, 0.05, 0.10, 0.12, 0.14, 0.15, 0.155, 0.159, 0.163, 0.17, 0.19, 0.21, 0.25, 0.3, 0.5],
        help="Measurement probabilities to scan.",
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
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output NPZ path. If omitted, uses outputs/mutual_info_L{L}.npz.",
    )
    args = parser.parse_args()

    output_path = args.output if args.output is not None else Path(f"outputs/mutual_info_L{args.L}.npz")

    result = run_mutual_information_scan(
        n_qubits=args.L,
        p_values=args.p_list,
        n_steps=args.steps,
        n_trajectories=args.trajectories,
        seed=args.seed,
        clifford_depth=args.clifford_depth,
        n_workers=args.workers,
    )

    arrays = {
        "p_values": result.p_values,
        "mi_mean": result.mi_mean,
        "mi_std": result.mi_std,
    }

    metadata = build_run_metadata(
        task="mutual_information_scan",
        L=args.L,
        steps=args.steps,
        trajectories=args.trajectories,
        seed=args.seed,
        clifford_depth=args.clifford_depth,
        workers=args.workers,
        p_list=list(map(float, result.p_values)),
        subsystem_A="[0, L/8)",
        subsystem_B="[L/2, L/2+L/8)",
    )

    save_npz_with_metadata(output_path, arrays, metadata)
    print(f"Saved mutual information data to: {output_path}")


if __name__ == "__main__":
    main()
