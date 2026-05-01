from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


def _elevation_from_alpha(alpha: float, h_sat: float, r_e: float) -> float:
    num = (h_sat + r_e) * math.sin(alpha)
    den = (h_sat + r_e) * math.cos(alpha) - r_e
    return math.pi / 2.0 - math.atan2(num, den)


def _alpha_from_elev_deg(elev_deg: float, h_sat: float, r_e: float) -> float:
    target = math.radians(elev_deg)
    if abs(target - math.pi / 2.0) < 1e-12:
        return 0.0
    lo, hi = 0.0, math.pi / 2.0 - 1e-8
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        e = _elevation_from_alpha(mid, h_sat, r_e)
        if e > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@dataclass
class TargetState:
    X0: float
    Y0: float
    H0: float
    VX: float
    VY: float
    VH: float = 0.0
    t_ref: float = 0.0  # reference time at which (X0, Y0, H0) is specified; target position at time t is (X0 + VX*(t-t_ref), Y0 + VY*(t-t_ref), H0 + VH*(t-t_ref))


@dataclass
class SimulationConfig:
    h_sat: float = 550e3
    r_e: float = 6.371e6
    G: float = 6.67430e-11
    m_earth: float = 5.972e24
    fc: float = 30e9
    c: float = 299_792_458.0
    phi_s: float = 0.0
    elev0_deg: float = 90.0
    alpha0: float = 0.0

    K: int = 4
    N_x: int = 30
    N_y: int = 30
    d_x: float | None = None
    d_y: float | None = None
    delta_X: float | None = None
    delta_Y: float | None = None

    M_x: int = 20  # smoothing subarray x
    M_y: int = 20  # smoothing subarray y
    M_z_pix: int = 21
    M_x_pix: int = 21
    delta_x: float = 0.4
    delta_z: float = 0.4
    delta_fwd: float = 0.01  # forward-model pixel pitch for measured FSSRs (deliberately << delta_x to expose discretisation mismatch)
    eval_dx_prime: float | None = None
    eval_dz_prime: float | None = None
    quad_order: int = 8

    H0: float = 500.0
    V_X: float = 40.0
    V_Y: float = 0.0
    V_H: float = 0.0
    t_c: float = 0.0
    d_near: float = 0.0
    xi_th: float = 4.0
    t_start: float = -10.0
    t_end: float = 10.0
    num_times: int = 9
    num_times_zone_b: int = 200
    num_times_zone_a: int = 500
    num_times_plot: int = 9000
    music_grid: int = 41
    music_mu_min: float = -1.0
    music_mu_max: float = 1.0
    music_grid_residual_x: int | None = None
    music_grid_residual_y: int | None = None
    music_two_stage: int = 1
    music_grid_refine_x: int = 41
    music_grid_refine_y: int = 41

    target_width: float = 4.0
    target_height: float = 3.0
    target_shape: str = 'rectangle'  # one of: 'rectangle', 'triangle', 'l_shape'
    k_bistatic: float = 0.1

    dt: float = 0.1
    L_B: int = 200
    q_x: float = 5.0
    q_y: float = 5.0
    q_h: float = 0.1
    tau: float = 10000.0  # TV regularisation weight
    N_prox: int = 10
    soft_cost_patience: int = 5
    gamma: float = 5000.0
    N_P: int = 100
    N_alt: int = 10
    snr_db: float = 20.0
    seed: int = 0
    bypass_zone_b: int = 0

    def __post_init__(self) -> None:
        self.alpha0 = _alpha_from_elev_deg(self.elev0_deg, self.h_sat, self.r_e)
        lam = self.wavelength
        if self.d_x is None:
            self.d_x = lam / 2.0
        if self.d_y is None:
            self.d_y = lam / 2.0
        if self.delta_X is None:
            self.delta_X = float(np.sqrt(lam * self.H0))
        if self.delta_Y is None:
            self.delta_Y = float(np.sqrt(lam * self.H0))
        if self.eval_dx_prime is None:
            self.eval_dx_prime = 0.21 * lam
        if self.eval_dz_prime is None:
            self.eval_dz_prime = 0.21 * lam

        if self.music_grid_residual_x is None:
            self.music_grid_residual_x = self.music_grid
        if self.music_grid_residual_y is None:
            self.music_grid_residual_y = self.music_grid

    @property
    def wavelength(self) -> float:
        return self.c / self.fc

    @property
    def noise_sigma(self) -> float:
        return 10.0 ** (-self.snr_db / 20.0)

    @property
    def rng(self) -> np.random.Generator:
        return np.random.default_rng(self.seed)
