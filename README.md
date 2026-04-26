# Random Clifford Circuits (Pure-State Stabilizer Simulation)

This code reproduces the pure-state numerical part of monitored random Clifford circuits:

- Entropy dynamics versus time for different measurement rates `p`
- Long-distance mutual information near the measurement-induced transition

## Model

- 1D brick-layer nearest-neighbor random Clifford circuit
- After each unitary layer, each qubit is measured in `Z` basis with probability `p`
- Pure-state trajectories are simulated by a stabilizer tableau

## Entanglement Entropy Formula Used

For a pure stabilizer state and subsystem `A`, we use

`S(A) = |A| - dim(S_A)`

where `S_A` is the subgroup of stabilizers fully supported on `A`.
In implementation, this is computed from the GF(2) rank of the stabilizer matrix restricted to complement `B`.

## Files

- `rqc/stabilizer.py`: stabilizer tableau and Clifford/measurement updates
- `rqc/circuit.py`: brick-layer schedule and layer application
- `rqc/observables.py`: entropy and mutual information
- `rqc/linalg_gf2.py`: GF(2) rank routine
- `rqc/simulate.py`: trajectory sampling and experiment functions
- `rqc/data_io.py`: data save/load utilities
- `compute_entropy_dynamics.py`: generate entropy dynamics data
- `compute_mutual_info.py`: generate mutual information scan data
- `plot_entropy_dynamics.py`: plot entropy dynamics
- `plot_mutual_info.py`: plot mutual information and scaling x-axis

## Quick Start

1. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

2. Run entropy dynamics (small test):

```bash
python compute_entropy_dynamics.py --L 32 --steps 40 --trajectories 8 --workers 0
python plot_entropy_dynamics.py --input outputs/entropy_dynamics.npz --output outputs/entropy_dynamics_product.png --initial-state product
python plot_entropy_dynamics.py --input outputs/entropy_dynamics.npz --output outputs/entropy_dynamics_volume_law.png --initial-state volume_law
```

3. Run mutual information scan (small test):

```bash
python compute_mutual_info.py --L 32 --steps 40 --trajectories 8 --workers 0
python plot_mutual_info.py --input outputs/mutual_info_scan.npz --output outputs/mutual_info_scan.png
```

## Notes

- Default parameters are moderate. For publication-grade curves, increase `L`, `steps`, and `trajectories`.
- Use `--workers 0` to use all CPU cores for trajectory-level multiprocessing.
- The random 2-qubit Clifford gate is sampled from a precomputed GF(2) symplectic lookup table (single local map application per gate).
