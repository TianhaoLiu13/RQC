from __future__ import annotations

import numpy as np


class StabilizerTableau:
    """Fast pure-state stabilizer representation using only generator matrix [X|Z]."""

    _two_qubit_tables: np.ndarray | None = None

    @staticmethod
    def _gf2_rank(a: np.ndarray) -> int:
        """Compute rank over GF(2) for small dense matrices."""
        m = (a.astype(np.uint8) & 1).copy()
        rows, cols = m.shape
        rank = 0
        pivot_row = 0
        for col in range(cols):
            if pivot_row >= rows:
                break
            pivot = None
            for r in range(pivot_row, rows):
                if m[r, col]:
                    pivot = r
                    break
            if pivot is None:
                continue
            if pivot != pivot_row:
                m[[pivot_row, pivot]] = m[[pivot, pivot_row]]
            for r in range(rows):
                if r != pivot_row and m[r, col]:
                    m[r, :] ^= m[pivot_row, :]
            rank += 1
            pivot_row += 1
        return rank

    @classmethod
    def _build_two_qubit_lookup_tables(cls) -> np.ndarray:
        """Enumerate all 4x4 symplectic matrices over GF(2) and build local 16-state lookup tables."""
        omega = np.array(
            [
                [0, 0, 1, 0],
                [0, 0, 0, 1],
                [1, 0, 0, 0],
                [0, 1, 0, 0],
            ],
            dtype=np.uint8,
        )

        tables: list[np.ndarray] = []
        for mask in range(1 << 16):
            m = np.array([(mask >> k) & 1 for k in range(16)], dtype=np.uint8).reshape(4, 4)
            if cls._gf2_rank(m) != 4:
                continue
            lhs = (m @ omega @ m.T) & 1
            if not np.array_equal(lhs, omega):
                continue

            local_table = np.zeros((16, 4), dtype=np.uint8)
            for idx in range(16):
                v = np.array([(idx >> b) & 1 for b in range(4)], dtype=np.uint8)
                local_table[idx, :] = (v @ m.T) & 1
            tables.append(local_table)

        return np.stack(tables, axis=0)

    @classmethod
    def _get_two_qubit_tables(cls) -> np.ndarray:
        if cls._two_qubit_tables is None:
            cls._two_qubit_tables = cls._build_two_qubit_lookup_tables()
        return cls._two_qubit_tables

    def __init__(self, n_qubits: int) -> None:
        self.n = n_qubits
        self.generators = np.zeros((n_qubits, 2 * n_qubits), dtype=np.uint8)
        self.generators[:, n_qubits:] = np.eye(n_qubits, dtype=np.uint8)
        self._tables = self._get_two_qubit_tables()

    def measure_z(self, q: int, rng: np.random.Generator) -> int:
        """Projectively measure Z_q using generator-only update; phase is intentionally discarded."""
        anti_rows = np.flatnonzero(self.generators[:, q]).tolist()
        if not anti_rows:
            return 0

        pivot = anti_rows[0]
        for row in anti_rows[1:]:
            self.generators[row, :] ^= self.generators[pivot, :]

        self.generators[pivot, :] = 0
        self.generators[pivot, self.n + q] = 1
        return int(rng.integers(0, 2))

    def apply_random_two_qubit_clifford(
        self,
        a: int,
        b: int,
        rng: np.random.Generator,
        depth: int = 12,
    ) -> None:
        """Apply one random 2-qubit Clifford via precomputed local symplectic lookup."""
        del depth  # Kept for API compatibility with previous version.
        gate_id = int(rng.integers(0, self._tables.shape[0]))
        table = self._tables[gate_id]

        xa = self.generators[:, a]
        xb = self.generators[:, b]
        za = self.generators[:, self.n + a]
        zb = self.generators[:, self.n + b]

        idx = xa + (xb << 1) + (za << 2) + (zb << 3)
        mapped = table[idx]

        self.generators[:, a] = mapped[:, 0]
        self.generators[:, b] = mapped[:, 1]
        self.generators[:, self.n + a] = mapped[:, 2]
        self.generators[:, self.n + b] = mapped[:, 3]

    def stabilizer_binary_matrix(self) -> np.ndarray:
        """Return n x 2n binary matrix [X|Z] for stabilizer generators."""
        return self.generators
