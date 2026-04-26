from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rqc.data_io import load_npz_with_metadata


def model_curve(x: np.ndarray, i_m: float, nu: float) -> np.ndarray:
    return i_m * np.exp(-(np.abs(x) ** nu))


def fit_i_m(x: np.ndarray, y: np.ndarray, nu: float) -> float:
    basis = np.exp(-(np.abs(x) ** nu))
    denom = float(np.dot(basis, basis))
    if denom <= 1e-15:
        return 0.0
    return float(np.dot(y, basis) / denom)


def objective(x: np.ndarray, y: np.ndarray, nu: float) -> tuple[float, float]:
    i_m = fit_i_m(x, y, nu)
    y_hat = model_curve(x, i_m, nu)
    mse = float(np.mean((y - y_hat) ** 2))
    return mse, i_m


def collapse_x(p: np.ndarray, l: int, p_c: float, nu: float) -> np.ndarray:
    return (p - p_c) * (l ** (1.0 / nu))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit p_c and nu for mutual-information data collapse with I = I_m * exp(-|x|^nu)."
    )
    parser.add_argument(
        "--inputs",
        type=Path,
        nargs="+",
        default=[Path("outputs/mutual_info_L32.npz"), Path("outputs/mutual_info_L64.npz"), Path("outputs/mutual_info_L128.npz")],
        help="Input NPZ files for different system sizes.",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/mutual_info_collapse_fit_L32_L64_L128.png"))
    parser.add_argument("--pc", type=float, default=0.159, help="Initial guess for p_c.")
    parser.add_argument("--nu", type=float, default=1.35, help="Initial guess for nu.")
    parser.add_argument("--pc-min", type=float, default=0.10)
    parser.add_argument("--pc-max", type=float, default=0.22)
    parser.add_argument("--nu-min", type=float, default=0.6)
    parser.add_argument("--nu-max", type=float, default=2.4)
    parser.add_argument("--coarse-pc-points", type=int, default=161)
    parser.add_argument("--coarse-nu-points", type=int, default=181)
    parser.add_argument("--refine-rounds", type=int, default=2)
    parser.add_argument("--refine-scale", type=float, default=0.18, help="Fractional window shrink for each refine round.")
    return parser.parse_args()


def load_datasets(paths: list[Path]) -> list[dict]:
    datasets: list[dict] = []
    for path in paths:
        arrays, metadata = load_npz_with_metadata(path)
        datasets.append(
            {
                "path": path,
                "L": int(metadata["L"]),
                "p": np.asarray(arrays["p_values"], dtype=np.float64),
                "mi": np.asarray(arrays["mi_mean"], dtype=np.float64),
            }
        )
    return datasets


def best_fit(datasets: list[dict], pc_min: float, pc_max: float, nu_min: float, nu_max: float, pc_points: int, nu_points: int) -> tuple[float, float, float, float]:
    best_mse = float("inf")
    best_pc = 0.0
    best_nu = 0.0
    best_im = 0.0

    pcs = np.linspace(pc_min, pc_max, pc_points)
    nus = np.linspace(nu_min, nu_max, nu_points)

    for nu in nus:
        all_x = []
        all_y = []
        for pc in pcs:
            all_x.clear()
            all_y.clear()
            for d in datasets:
                all_x.append(collapse_x(d["p"], d["L"], pc, nu))
                all_y.append(d["mi"])
            x = np.concatenate(all_x)
            y = np.concatenate(all_y)
            mse, i_m = objective(x, y, nu)
            if mse < best_mse:
                best_mse = mse
                best_pc = float(pc)
                best_nu = float(nu)
                best_im = float(i_m)

    return best_pc, best_nu, best_im, best_mse


def main() -> None:
    args = parse_args()
    datasets = load_datasets(args.inputs)

    pc_min = args.pc_min
    pc_max = args.pc_max
    nu_min = args.nu_min
    nu_max = args.nu_max

    best_pc, best_nu, best_im, best_mse = best_fit(
        datasets,
        pc_min,
        pc_max,
        nu_min,
        nu_max,
        args.coarse_pc_points,
        args.coarse_nu_points,
    )

    for _ in range(args.refine_rounds):
        pc_half = (pc_max - pc_min) * args.refine_scale * 0.5
        nu_half = (nu_max - nu_min) * args.refine_scale * 0.5
        pc_min = max(args.pc_min, best_pc - pc_half)
        pc_max = min(args.pc_max, best_pc + pc_half)
        nu_min = max(args.nu_min, best_nu - nu_half)
        nu_max = min(args.nu_max, best_nu + nu_half)

        best_pc, best_nu, best_im, best_mse = best_fit(
            datasets,
            pc_min,
            pc_max,
            nu_min,
            nu_max,
            args.coarse_pc_points,
            args.coarse_nu_points,
        )

    fig, ax = plt.subplots(figsize=(8.0, 5.2), dpi=150)
    cmap = plt.get_cmap("tab10")

    all_x = []
    all_y = []
    for i, d in enumerate(datasets):
        x = collapse_x(d["p"], d["L"], best_pc, best_nu)
        y = d["mi"]
        all_x.append(x)
        all_y.append(y)
        ax.scatter(x, y, s=30, color=cmap(i % 10), label=f"L={d['L']}")

    x_all = np.concatenate(all_x)
    y_all = np.concatenate(all_y)
    x_grid = np.linspace(float(np.min(x_all)) * 1.05, float(np.max(x_all)) * 1.05, 400)
    y_fit = model_curve(x_grid, best_im, best_nu)

    ax.plot(x_grid, y_fit, "k--", linewidth=2.0, label=r"$I=I_m e^{-|x|^{\nu}}$")
    ax.set_xlabel(r"$(p-p_c)L^{1/\nu}$")
    ax.set_ylabel("I(A:B)")
    ax.set_title("Mutual-information collapse and best fit")
    ax.grid(alpha=0.25)
    ax.legend()

    text = (
        f"best p_c = {best_pc:.6f}\n"
        f"best nu = {best_nu:.6f}\n"
        f"best I_m = {best_im:.6f}\n"
        f"MSE = {best_mse:.6e}"
    )
    ax.text(0.03, 0.97, text, transform=ax.transAxes, va="top", ha="left", fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "gray"})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.output)

    print(f"Saved plot to: {args.output}")
    print(f"best_pc={best_pc:.8f}")
    print(f"best_nu={best_nu:.8f}")
    print(f"best_I_m={best_im:.8f}")
    print(f"best_mse={best_mse:.12e}")


if __name__ == "__main__":
    main()
