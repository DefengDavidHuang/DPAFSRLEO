from __future__ import annotations

import numpy as np
from .config import SimulationConfig


def shadow_area_rectangle(width: float, height: float) -> float:
    return float(width * height)


def bistatic_rcs(area_shadow: float, wavelength: float, k_bistatic: float) -> float:
    return float(k_bistatic * 4.0 * np.pi * (area_shadow ** 2) / (wavelength ** 2))


def bistatic_gain(area_shadow: float, target_receiver_range: float, cfg: SimulationConfig) -> float:
    sigma_b = bistatic_rcs(area_shadow, cfg.wavelength, cfg.k_bistatic)
    return float(np.sqrt(sigma_b / (4.0 * np.pi)) / target_receiver_range)
