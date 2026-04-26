from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rqc.data_io import load_npz_with_metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot long-distance mutual information for multiple system sizes.")
    parser.add_argument(
        "--inputs",
        type=Path,
        nargs="+",
        default=[Path("outputs/mutual_info_L32.npz"), Path("outputs/mutual_info_L64.npz"), Path("outputs/mutual_info_L128.npz")],
        help="Input NPZ files. Each file should correspond to one system size L.",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/mutual_info_multiL.png"), help="Output figure path.")
    parser.add_argument("--pc", type=float, default=0.159, help="Critical point used for optional scaled x-axis.")
    parser.add_argument("--nu", type=float, default=1.35, help="Critical exponent used for optional scaled x-axis.")
    parser.add_argument(
        "--x-axis",
        type=str,
        default="p",
        choices=["p", "scaled"],
        help="Use p or (p-pc)L^(1/nu) as x-axis.",
    )
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(7.8, 5.0), dpi=140)
    cmap = plt.get_cmap("tab10")

    for i, input_path in enumerate(args.inputs):
        arrays, metadata = load_npz_with_metadata(input_path)
        p_values = arrays["p_values"]
        mi_mean = arrays["mi_mean"]
        L = int(metadata["L"])

        if args.x_axis == "scaled":
            x_values = (p_values - args.pc) * (L ** (1.0 / args.nu))
            x_label = r"$(p-p_c)L^{1/\nu}$"
            title = f"Long-distance mutual information (scaled), pc={args.pc}, nu={args.nu}"
        else:
            x_values = p_values
            x_label = "measurement probability p"
            title = "Long-distance mutual information"

        color = cmap(i % 10)
        ax.plot(x_values, mi_mean, "o-", linewidth=1.8, markersize=4.5, color=color, label=f"L={L}")

    ax.set_xlabel(x_label)
    ax.set_ylabel("I(A:B)")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.output)
    print(f"Saved plot to: {args.output}")


if __name__ == "__main__":
    main()
