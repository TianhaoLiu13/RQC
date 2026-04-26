# Random Clifford Circuits (Pure-State Stabilizer Simulation)

This code reproduces the pure-state numerical part of monitored random Clifford circuits:

- Entropy dynamics versus time for different measurement rates `p`
- Long-distance mutual information near the measurement-induced transition

## Model

- 1D brick-layer nearest-neighbor random Clifford circuit (PBC)
- After each unitary layer, each qubit is measured in `Z` basis with probability `p`
- Pure-state trajectories are simulated by a stabilizer tableau

## Entanglement Entropy Formula Used

For a pure stabilizer state and subsystem `A`, we use

`S(A) = |A| - dim(S_A)`

where `S_A` is the subgroup of stabilizers fully supported on `A`.
In implementation, this is computed from the GF(2) rank of the stabilizer matrix restricted to complement `B`.

## Files

### Core package (`rqc/`)

- `rqc/__init__.py`: package entry; re-exports `StabilizerTableau`, `run_entropy_dynamics`, `run_mutual_information_scan`
- `rqc/stabilizer.py`: stabilizer tableau and Clifford/measurement updates (uses a precomputed 2-qubit symplectic lookup table)
- `rqc/circuit.py`: brick-layer schedule and per-layer application of unitaries / measurements
- `rqc/linalg_gf2.py`: GF(2) rank routine
- `rqc/observables.py`: entropy and mutual information from the stabilizer state
- `rqc/simulate.py`: per-trajectory worker, multiprocessing pool, results dataclasses, run-metadata helper
- `rqc/data_io.py`: NPZ + JSON metadata save/load utilities

### Compute scripts (CLI entry points)

- `compute_entropy_dynamics.py`: scan `p`, run trajectories for both `product` and `volume_law` initial states, save to `outputs/entropy_dynamics.npz`
- `compute_mutual_info.py`: scan `p`, compute long-distance mutual information `I(A:B)` between blocks of size `L/8`, save to `outputs/mutual_info_L{L}.npz`

### Plot scripts

- `plot_entropy_dynamics.py`: plot entropy dynamics for one initial-state panel
- `plot_mutual_info.py`: plot `I(A:B)` vs `p` for multiple system sizes on one figure; optional rescaled x-axis `(p-pc)L^(1/nu)`
- `plot_mutual_info_collapse_fit.py`: fit `p_c` and `nu` by data collapse using `I = I_m * exp(-|x|^nu)` and plot the collapsed curves

### Reference / demo

- `clifford_0.py`: naive single-file Clifford simulator (hand-written GF(2) ops, no lookup table, no multiprocessing). Used as the simplest reference implementation.
- `demo.ipynb`: short demo notebook. Plots single-trajectory entropy dynamics at `L=128` for `p=0.05` (volume law) and `p=0.20` (area law) using the `clifford_0` style, then runs the same brick-layer circuit with **Haar-random** `U(4)` gates (full statevector, no acceleration) at small `L` to compare wall time.
- `schematic.png`: model schematic figure.
- `Random Clifford Circuits.pptx`: slide deck.

### Outputs

- `outputs/`: NPZ data files and PNG plots produced by the compute / plot scripts above.

## Quick Start

1. Install dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

2. Run entropy dynamics (small test):

   ```bash
   python compute_entropy_dynamics.py --L 32 --steps 40 --trajectories 8 --workers 0
   python plot_entropy_dynamics.py --input outputs/entropy_dynamics.npz --output outputs/entropy_dynamics_product.png     --initial-state product
   python plot_entropy_dynamics.py --input outputs/entropy_dynamics.npz --output outputs/entropy_dynamics_volume_law.png --initial-state volume_law
   ```

3. Run mutual information scan at several system sizes (small test):

   ```bash
   python compute_mutual_info.py --L 32  --steps 40 --trajectories 8 --workers 0
   python compute_mutual_info.py --L 64  --steps 40 --trajectories 8 --workers 0
   python compute_mutual_info.py --L 128 --steps 40 --trajectories 8 --workers 0
   python plot_mutual_info.py             --inputs outputs/mutual_info_L32.npz outputs/mutual_info_L64.npz outputs/mutual_info_L128.npz --output outputs/mutual_info_multiL.png
   python plot_mutual_info_collapse_fit.py --inputs outputs/mutual_info_L32.npz outputs/mutual_info_L64.npz outputs/mutual_info_L128.npz --output outputs/mutual_info_collapse_fit.png
   ```

4. Open the demo notebook:

   ```bash
   jupyter notebook demo.ipynb
   ```

## Notes

- Default parameters are moderate. For publication-grade curves, increase `L`, `steps`, and `trajectories`.
- Use `--workers 0` to use all CPU cores for trajectory-level multiprocessing.
- The random 2-qubit Clifford gate in the `rqc/` package is sampled from a precomputed GF(2) symplectic lookup table (single local map application per gate). The `clifford_0.py` reference implementation samples it directly from commutation relations and is much slower.
