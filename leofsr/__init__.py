"""LEOFSR simulation package."""

from .config import SimulationConfig, TargetState
from .geometry import (
    satellite_period,
    alpha_angle,
    elevation_angle,
    slant_range,
    satellite_position,
    unit_vectors_from_satellite,
    rotation_matrix,
    receiver_node_centers,
    target_position,
    crossing_initial_state,
)
from .scattering import shadow_area_rectangle, bistatic_rcs, bistatic_gain
from .zone_b import simulate_zone_b_snapshot
from .zone_a import (
    simulate_zone_a_fssr,
    target_shadow_pixels,
    target_shadow_pixels_fine,
    target_shadow_area,
    rectangle_profile,
    triangle_profile,
    lshape_profile,
    airplane_profile,
)
from .tracking import localize_from_los, CWNAKalmanFilter

__all__ = [
    "SimulationConfig",
    "TargetState",
    "satellite_period",
    "alpha_angle",
    "elevation_angle",
    "slant_range",
    "satellite_position",
    "unit_vectors_from_satellite",
    "rotation_matrix",
    "receiver_node_centers",
    "target_position",
    "crossing_initial_state",
    "shadow_area_rectangle",
    "bistatic_rcs",
    "bistatic_gain",
    "simulate_zone_b_snapshot",
    "simulate_zone_a_fssr",
    "target_shadow_pixels",
    "target_shadow_pixels_fine",
    "target_shadow_area",
    "rectangle_profile",
    "triangle_profile",
    "lshape_profile",
    "airplane_profile",
    "localize_from_los",
    "CWNAKalmanFilter",
]
