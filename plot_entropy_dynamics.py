from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from rqc.data_io import load_npz_with_metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot entropy dynamics from NPZ data.")
    parser.add_argument("--input", type=Path, default=Path("outputs/entropy_dynamics.npz"), help="Input NPZ file.")
    parser.add_argument("--output", type=Path, default=Path("outputs/entropy_dynamics.png"), help="Output figure path.")
    parser.add_argument("--initial-state", type=str, default="product", choices=["product", "volume_law"], help="Which initial-state panel to plot.")
    args = parser.parse_args()

    arrays, metadata = load_npz_with_metadata(args.input)

    p_values = arrays["p_values"]
    times = arrays[f"times_{args.initial_state}"]
    means = arrays[f"entropy_mean_{args.initial_state}"]

    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=140)
    cmap = plt.get_cmap("viridis")

    for i, p in enumerate(p_values):
        color = cmap(i / max(1, len(p_values) - 1))
        ax.plot(times, means[i], color=color, linewidth=1.8, label=f"p={p:.3f}")

    ax.set_xlabel("time step")
    ax.set_ylabel("S(A), A = first L/2 qubits")
    ax.set_title(f"Entropy dynamics ({args.initial_state} initial state), L={metadata['L']}")
    ax.grid(alpha=0.25)
    ax.legend(ncol=3, fontsize=8)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.output)
    print(f"Saved plot to: {args.output}")


if __name__ == "__main__":
    main()
