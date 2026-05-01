from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def localize_from_los(node_positions: np.ndarray, directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares intersection of lines p = r_i - rho_i q_i."""
    A = np.zeros((3, 3), dtype=float)
    b = np.zeros(3, dtype=float)
    for r, q in zip(node_positions, directions):
        q = q / np.linalg.norm(q)
        P = np.eye(3) - np.outer(q, q)
        A += P
        b += P @ r
    p = np.linalg.solve(A, b)
    return p, A


@dataclass
class CWNAKalmanFilter:
    dt: float
    qx: float
    qy: float
    qh: float
    r_var: float = 1.0

    def __post_init__(self) -> None:
        self.F = np.block([[np.eye(3), self.dt * np.eye(3)], [np.zeros((3, 3)), np.eye(3)]])
        Qc = np.diag([self.qx, self.qy, self.qh])
        self.Q = np.block([
            [self.dt**3 / 3.0 * Qc, self.dt**2 / 2.0 * Qc],
            [self.dt**2 / 2.0 * Qc, self.dt * Qc],
        ])
        self.H = np.block([np.eye(3), np.zeros((3, 3))])
        self.R = self.r_var * np.eye(3)
        self.x = np.zeros(6, dtype=float)
        self.P = np.eye(6, dtype=float)

    def initialize(self, z0: np.ndarray, z1: np.ndarray | None = None) -> None:
        self.x[:3] = z0
        if z1 is not None:
            self.x[3:] = (z1 - z0) / self.dt
        self.P = np.diag([10.0, 10.0, 10.0, 100.0, 100.0, 100.0])

    def predict(self) -> tuple[np.ndarray, np.ndarray]:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x.copy(), self.P.copy()

    def update(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        innov = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innov
        self.P = (np.eye(6) - K @ self.H) @ self.P
        return self.x.copy(), self.P.copy()
