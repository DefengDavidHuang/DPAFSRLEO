from __future__ import annotations

import math
import numpy as np
from .config import SimulationConfig, TargetState


def satellite_period(cfg: SimulationConfig) -> float:
    return 2.0 * math.pi * math.sqrt((cfg.h_sat + cfg.r_e) ** 3 / (cfg.G * cfg.m_earth))


def alpha_angle(t: float, cfg: SimulationConfig) -> float:
    return cfg.alpha0 + 2.0 * math.pi * t / satellite_period(cfg)


def elevation_angle(t: float, cfg: SimulationConfig) -> float:
    a = alpha_angle(t, cfg)
    num = (cfg.h_sat + cfg.r_e) * math.sin(a)
    den = (cfg.h_sat + cfg.r_e) * math.cos(a) - cfg.r_e
    return math.pi / 2.0 - math.atan2(num, den)


def slant_range(t: float, cfg: SimulationConfig) -> float:
    th = elevation_angle(t, cfg)
    return -cfg.r_e * math.sin(th) + math.sqrt((cfg.h_sat + cfg.r_e) ** 2 - (cfg.r_e * math.cos(th)) ** 2)


def satellite_position(t: float, cfg: SimulationConfig) -> np.ndarray:
    th = elevation_angle(t, cfg)
    ys = slant_range(t, cfg)
    return np.array([
        ys * math.cos(th) * math.cos(cfg.phi_s),
        ys * math.cos(th) * math.sin(cfg.phi_s),
        ys * math.sin(th),
    ], dtype=float)


def unit_vectors_from_satellite(t: float, cfg: SimulationConfig) -> tuple[np.ndarray, np.ndarray]:
    r_sat = satellite_position(t, cfg)
    yhat = -r_sat / np.linalg.norm(r_sat)  # satellite -> receiver
    shat = -yhat  # receiver -> satellite
    return yhat, shat


def rotation_matrix(t: float, cfg: SimulationConfig) -> np.ndarray:
    yhat, _ = unit_vectors_from_satellite(t, cfg)
    ez = np.array([0.0, 0.0, 1.0])
    zhat = np.cross(ez, yhat)
    nz = np.linalg.norm(zhat)
    if nz < 1e-12:
        zhat = np.array([0.0, 1.0, 0.0])
    else:
        zhat /= nz
    xhat = np.cross(zhat, yhat)
    xhat /= np.linalg.norm(xhat)
    return np.vstack([xhat, yhat, zhat])


def receiver_node_centers(cfg: SimulationConfig) -> np.ndarray:
    vals = []
    offs = np.arange(cfg.K) - (cfg.K - 1) / 2.0
    xs = offs * cfg.delta_X
    ys = offs * cfg.delta_Y
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            vals.append([x, y, 0.0, i, j])
    return np.array(vals, dtype=float)


def target_position(t: float, state: TargetState) -> np.ndarray:
    dt = t - float(state.t_ref)
    return np.array([state.X0 + state.VX * dt, state.Y0 + state.VY * dt, state.H0 + state.VH * dt], dtype=float)


def crossing_initial_state(cfg: SimulationConfig, exact: bool = True) -> TargetState:
    _, shat = unit_vectors_from_satellite(cfg.t_c, cfg)
    rho_c = cfg.H0 / shat[2]
    r_cross = rho_c * shat
    offset = np.zeros(3)
    if not exact and cfg.d_near > 0:
        # pick a horizontal direction perpendicular to shat projection
        v = np.array([-shat[1], shat[0], 0.0])
        nv = np.linalg.norm(v)
        if nv < 1e-12:
            v = np.array([1.0, 0.0, 0.0])
            nv = 1.0
        v /= nv
        offset = cfg.d_near * v
    init = r_cross + offset - np.array([cfg.V_X, cfg.V_Y, cfg.V_H]) * cfg.t_c
    return TargetState(X0=float(init[0]), Y0=float(init[1]), H0=float(init[2]), VX=cfg.V_X, VY=cfg.V_Y, VH=cfg.V_H)
