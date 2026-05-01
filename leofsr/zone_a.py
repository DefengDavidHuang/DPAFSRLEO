from __future__ import annotations

import dataclasses
import numpy as np
from scipy.special import fresnel
from .config import SimulationConfig, TargetState
from .geometry import rotation_matrix, receiver_node_centers, target_position


def _pixel_grid(cfg: SimulationConfig) -> tuple[np.ndarray, np.ndarray]:
    xs = (np.arange(cfg.M_x_pix) - (cfg.M_x_pix - 1) / 2.0) * cfg.delta_x
    zs = (np.arange(cfg.M_z_pix) - (cfg.M_z_pix - 1) / 2.0) * cfg.delta_z
    return xs, zs


def rectangle_profile(cfg: SimulationConfig, width: float, height: float, x0: float = 0.0, z0: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, zs = _pixel_grid(cfg)
    X, Z = np.meshgrid(xs, zs)
    P = ((np.abs(X - x0) <= width / 2.0) & (np.abs(Z - z0) <= height / 2.0)).astype(float)
    return xs, zs, P


def triangle_profile(cfg: SimulationConfig, width: float, height: float, x0: float = 0.0, z0: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Right-pointing isosceles triangle inscribed in the bounding box [x0-w/2, x0+w/2] x [z0-h/2, z0+h/2].

    The base runs vertically along x' = x0 - w/2 and the apex is at (x0 + w/2, z0). For each z' the triangle
    extends from x0 - w/2 to a linearly shrinking right boundary, producing a solid shape at pixel resolution.
    """
    xs, zs = _pixel_grid(cfg)
    X, Z = np.meshgrid(xs, zs)
    if height <= 0.0 or width <= 0.0:
        return xs, zs, np.zeros_like(X, dtype=float)
    in_box = (np.abs(Z - z0) <= height / 2.0) & ((X - x0) >= -width / 2.0)
    # Right boundary shrinks linearly from x0 + w/2 at z' = z0 to x0 - w/2 at z' = z0 +- h/2.
    right_boundary = x0 + width / 2.0 - width * (np.abs(Z - z0) / (height / 2.0))
    P = (in_box & ((X - x0) <= right_boundary - x0)).astype(float)
    return xs, zs, P


def lshape_profile(cfg: SimulationConfig, width: float, height: float, x0: float = 0.0, z0: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """L-shape formed by removing the top-right quadrant of a rectangle.

    The outer bounding box is width x height centred on (x0, z0). The cut-out quadrant has half-width w/2
    and half-height h/2 and is located at x' >= x0 and z' >= z0. The result is a rectilinear, non-convex
    shape that is a standard test case for shadow-profile retrieval beyond simple convex targets.
    """
    xs, zs = _pixel_grid(cfg)
    X, Z = np.meshgrid(xs, zs)
    outer = (np.abs(X - x0) <= width / 2.0) & (np.abs(Z - z0) <= height / 2.0)
    cutout = (X - x0 >= 0.0) & (Z - z0 >= 0.0)
    P = (outer & ~cutout).astype(float)
    return xs, zs, P


def airplane_profile(cfg: SimulationConfig, width: float, height: float, x0: float = 0.0, z0: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Top-down silhouette of a light single-engine propeller aircraft.

    Convention: the target-centred frame is oriented so that the nose lies along the +x' travel
    direction and the wingspan extends along ±z'. The bounding box is width (fuselage length)
    along x' by height (wingspan) along z'.

    The silhouette is assembled from four geometric primitives designed to match the reference
    image as closely as the pixel grid allows:
      1) fuselage: a tapered body from nose to tail along x';
      2) main wings: rectangular block with mild leading-edge sweep, centred on the fuselage,
         spanning the full wingspan;
      3) horizontal stabiliser: a smaller tail-wing block near the aft end;
      4) vertical tail + propeller: a small triangular flare at the tail and a thin propeller
         line just ahead of the nose.
    """
    xs, zs = _pixel_grid(cfg)
    X, Z = np.meshgrid(xs, zs)
    if width <= 0.0 or height <= 0.0:
        return xs, zs, np.zeros_like(X, dtype=float)
    # Work in centred, normalised coordinates u = (x - x0) / w in [-0.5, 0.5], v = (z - z0) / h in [-0.5, 0.5].
    u = (X - x0) / width
    v = (Z - z0) / height
    # The silhouette is built from primitives that all stay strictly inside the bounding box,
    # leaving a small clearance MARGIN to every side so that the four borders of the (x', z')
    # bounding box are guaranteed to read zero. Without this clearance the propeller, the wings,
    # and the stabiliser would touch the bounding-box edges, producing nonzero pixels along all
    # four borders of the rendered scene.
    MARGIN = 0.02  # normalised clearance from every edge (2% of bounding-box dimension)
    u_lo, u_hi = -0.5 + MARGIN, 0.5 - MARGIN
    v_lo, v_hi = -0.5 + MARGIN, 0.5 - MARGIN
    inside = (u >= u_lo) & (u <= u_hi) & (v >= v_lo) & (v <= v_hi)
    # Component 1 -- fuselage: a slender body from u_lo (tail) to u_hi (nose), with a gentle bulge
    # at the midbody/wing-root and a rounded nose.
    fus_half = 0.14 * np.sqrt(np.maximum(0.0, 1.0 - (u / 0.55) ** 2))
    fuselage = (np.abs(v) <= fus_half)
    # Component 2 -- main wings: near-rectangular chord with mild forward-sweep of the leading
    # edge. Leading edge runs from u = +0.18 at the root to u = +0.10 at the tip; trailing edge
    # is straight at u = -0.18. Wings span the full lateral extent up to v_hi.
    wing_le = 0.18 - 0.08 * np.abs(v) / v_hi
    wing_te = -0.18
    wings = (u <= wing_le) & (u >= wing_te) & (np.abs(v) <= v_hi)
    # Component 3 -- horizontal stabiliser (tail wing): a long, thin block attached to the fuselage
    # at the tail end. Spans u in [u_lo, -0.02], with half-height 0.22.
    stab_le = -0.02
    stab_te = u_lo
    stabiliser = (u <= stab_le) & (u >= stab_te) & (np.abs(v) <= 0.22)
    # Component 4 -- vertical-tail shadow: the vertical fin viewed from above projects onto the
    # fuselage axis as a small ellipse between the main wings and the stabiliser.
    tail_flare = ((u + 0.30) ** 2 / 0.05 ** 2 + v ** 2 / 0.08 ** 2) <= 1.0
    # Component 5 -- propeller disc: a thin wide line attached to the nose at u = u_hi, with
    # half-height 0.28 (capped at v_hi).
    prop = (u >= 0.34) & (u <= u_hi) & (np.abs(v) <= 0.28)
    P = ((fuselage | wings | stabiliser | tail_flare | prop) & inside).astype(float)
    return xs, zs, P


def target_shadow_pixels(cfg: SimulationConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the pixelised shadow profile for the target shape selected in the configuration.

    Supported values for cfg.target_shape:
      'rectangle' : solid rectangle of width x height (default)
      'triangle'  : right-pointing isosceles triangle inscribed in the bounding box
      'l_shape'   : L-shape obtained by removing the top-right quadrant of the bounding box
      'airplane'  : top-down silhouette of a single-engine prop aircraft with the nose along +x'
    """
    shape = str(getattr(cfg, 'target_shape', 'rectangle')).lower()
    if shape == 'rectangle':
        return rectangle_profile(cfg, cfg.target_width, cfg.target_height)
    if shape == 'triangle':
        return triangle_profile(cfg, cfg.target_width, cfg.target_height)
    if shape in ('l_shape', 'l-shape', 'l'):
        return lshape_profile(cfg, cfg.target_width, cfg.target_height)
    if shape in ('airplane', 'plane', 'aircraft'):
        return airplane_profile(cfg, cfg.target_width, cfg.target_height)
    raise ValueError(f"Unknown target_shape '{cfg.target_shape}'. Expected one of: rectangle, triangle, l_shape, airplane.")


def rectangle_shadow_pixels(cfg: SimulationConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Backward-compatible alias that dispatches to the configured target shape."""
    return target_shadow_pixels(cfg)


def target_shadow_area(cfg: SimulationConfig) -> float:
    """Actual shadow area of the configured target shape, computed from the pixelised profile."""
    _, _, P = target_shadow_pixels(cfg)
    return float(np.sum(P)) * cfg.delta_x * cfg.delta_z


def _fine_forward_cfg(cfg: SimulationConfig) -> SimulationConfig:
    """Return a clone of cfg whose pixel grid is rebuilt at the forward-model pitch ``delta_fwd``.

    The fine grid keeps the same physical bounding box as the coarse retrieval grid (so the same
    target shape is rendered) but uses pitch delta_fwd in both x' and z'. This produces a
    much finer pixelisation of the original shape, which is what the simulator integrates over
    when generating the measured FSSRs. The retrieval grid (cfg.delta_x, cfg.delta_z) is left
    untouched so a deliberate forward-vs-inverse discretisation mismatch persists.
    """
    delta_fwd = float(cfg.delta_fwd) if cfg.delta_fwd is not None else float(cfg.delta_x) / 4.0
    if delta_fwd <= 0:
        raise ValueError("delta_fwd must be positive")
    extent_x = cfg.M_x_pix * cfg.delta_x
    extent_z = cfg.M_z_pix * cfg.delta_z
    M_x_fwd = max(int(round(extent_x / delta_fwd)), 1)
    M_z_fwd = max(int(round(extent_z / delta_fwd)), 1)
    return dataclasses.replace(cfg,
                               delta_x=delta_fwd,
                               delta_z=delta_fwd,
                               M_x_pix=M_x_fwd,
                               M_z_pix=M_z_fwd,
                               delta_fwd=delta_fwd)


def target_shadow_pixels_fine(cfg: SimulationConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render the target shape on the fine forward-model grid (pitch delta_fwd)."""
    return target_shadow_pixels(_fine_forward_cfg(cfg))


def _separable_coefficients_fwd(t: float, node_index: tuple[int, int], state: TargetState, cfg: SimulationConfig):
    """Forward-model separable coefficients on the fine grid (pitch delta_fwd).

    Identical to ``separable_coefficients`` but uses the fine pixelisation of the target shape
    so that the measured FSSR is computed from a numerically more faithful approximation of
    the continuous shape than the retrieval grid. This is the key ingredient that introduces
    a deliberate forward-vs-inverse discretisation mismatch.
    """
    cfg_fwd = _fine_forward_cfg(cfg)
    dx, dy, dz = node_relative_geometry(t, node_index, state, cfg_fwd)
    xs, zs, P = target_shadow_pixels(cfg_fwd)
    if dy <= 0:
        raise ValueError("Zone-A geometry produced non-positive propagation distance")
    lam_dy = cfg.wavelength * dy
    C = 1j / lam_dy * np.exp(1j * np.pi / lam_dy * (dx * dx + dz * dz))
    F = _erfi_cell_integral(xs, cfg_fwd.delta_x, dx, lam_dy)
    G = _erfi_cell_integral(zs, cfg_fwd.delta_z, dz, lam_dy)
    return C, F, G, P, (dx, dy, dz)


def node_relative_geometry(t: float, node_index: tuple[int, int], state: TargetState, cfg: SimulationConfig) -> tuple[float, float, float]:
    nodes = receiver_node_centers(cfg)
    node = next(row for row in nodes if int(row[3]) == node_index[0] and int(row[4]) == node_index[1])
    r_node = np.array(node[:3], dtype=float)
    r_t = target_position(t, state)
    Q = rotation_matrix(t, cfg)
    rt_rot = Q @ r_t
    rn_rot = Q @ r_node
    dx = rt_rot[0] - rn_rot[0]
    dy = rn_rot[1] - rt_rot[1]
    dz = rt_rot[2] - rn_rot[2]
    return float(dx), float(dy), float(dz)


def zone_parameter_xi(t: float, node_index: tuple[int, int], state: TargetState, cfg: SimulationConfig) -> float:
    dx, dy, dz = node_relative_geometry(t, node_index, state, cfg)
    return np.sqrt(dx * dx + dz * dz) / max(np.sqrt(cfg.wavelength * max(dy, 1e-9)), 1e-9)


def _erfi_cell_integral(centers: np.ndarray, delta: float, shift: float, lam_dy: float) -> np.ndarray:
    # Evaluate the exact Fq/Gp cell integrals via Fresnel C and S functions.
    # This is numerically equivalent to the erfi closed form but bounded for all real arguments.
    a = centers - delta / 2.0
    b = centers + delta / 2.0
    scale = np.sqrt(2.0 / lam_dy)
    u_a = scale * (a + shift)
    u_b = scale * (b + shift)
    S_a, C_a = fresnel(u_a)
    S_b, C_b = fresnel(u_b)
    delta_fresnel = (C_b - C_a) + 1j * (S_b - S_a)
    pref = np.sqrt(lam_dy / 2.0) * np.exp(-1j * np.pi * shift * shift / lam_dy)
    return pref * delta_fresnel


def separable_coefficients(t: float, node_index: tuple[int, int], state: TargetState, cfg: SimulationConfig):
    dx, dy, dz = node_relative_geometry(t, node_index, state, cfg)
    xs, zs, P = rectangle_shadow_pixels(cfg)
    if dy <= 0:
        raise ValueError("Zone-A geometry produced non-positive propagation distance")
    lam_dy = cfg.wavelength * dy
    C = 1j / lam_dy * np.exp(1j * np.pi / lam_dy * (dx * dx + dz * dz))
    F = _erfi_cell_integral(xs, cfg.delta_x, dx, lam_dy)
    G = _erfi_cell_integral(zs, cfg.delta_z, dz, lam_dy)
    return C, F, G, P, (dx, dy, dz)


def simulate_zone_a_fssr(t: float, node_index: tuple[int, int], state: TargetState, cfg: SimulationConfig,
                         rng: np.random.Generator | None = None, add_noise: bool = True) -> float:
    """Generate a measured FSSR sample using the FINE forward grid (pitch ``delta_fwd``).

    This is the simulator's measurement model. By design it integrates the original target
    shape on a finer pixel lattice than the retrieval grid (cfg.delta_x, cfg.delta_z), so the
    measurements carry a more faithful approximation of the continuous shape than the inverse
    problem can represent. The retrieval functions deliberately stay on the coarse grid.
    """
    if rng is None:
        rng = np.random.default_rng(cfg.seed)
    C, F, G, P, _ = _separable_coefficients_fwd(t, node_index, state, cfg)
    # Use einsum instead of chained @ to avoid a spurious 'divide by zero in matmul' warning
    # emitted by some BLAS backends on dense complex128 matmul; the result is identical.
    s_fwd = np.einsum('p,pq,q->', G, P, F, optimize=True)
    gamma = 1.0 + C * s_fwd
    noise = 0.0 + 0.0j
    if add_noise:
        noise = cfg.noise_sigma / np.sqrt(2.0 * cfg.N_x * cfg.N_y) * (rng.standard_normal() + 1j * rng.standard_normal())
    return float(np.abs(gamma + noise) ** 2)


def zone_a_field_and_gradient(P: np.ndarray, t: float, node_index: tuple[int, int], state: TargetState, cfg: SimulationConfig,
                              measurement: float) -> tuple[complex, float, np.ndarray]:
    try:
        C, F, G, _, _ = separable_coefficients(t, node_index, state, cfg)
    except ValueError:
        return 0.0 + 0.0j, 1e6, np.zeros_like(P)
    gamma = 1.0 + C * (G @ P @ F)
    eps = float(np.abs(gamma) ** 2)
    grad = np.zeros_like(P)
    resid = eps - measurement
    for p in range(P.shape[0]):
        for q in range(P.shape[1]):
            grad[p, q] = 4.0 * resid * np.real(np.conj(gamma) * C * G[p] * F[q])
    return gamma, eps, grad


def discrete_gradient(U: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gx = np.zeros_like(U)
    gy = np.zeros_like(U)
    gx[:-1, :] = U[1:, :] - U[:-1, :]
    gy[:, :-1] = U[:, 1:] - U[:, :-1]
    return gx, gy


def discrete_divergence(px: np.ndarray, py: np.ndarray) -> np.ndarray:
    div = np.zeros_like(px)
    if px.shape[0] > 1:
        div[0, :] += px[0, :]
        div[1:-1, :] += px[1:-1, :] - px[:-2, :]
        div[-1, :] += -px[-2, :]
    if py.shape[1] > 1:
        div[:, 0] += py[:, 0]
        div[:, 1:-1] += py[:, 1:-1] - py[:, :-2]
        div[:, -1] += -py[:, -2]
    return div


def dual_ball_projection(px: np.ndarray, py: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    norm = np.maximum(1.0, np.sqrt(px * px + py * py))
    return px / norm, py / norm


def tv_shrink(P: np.ndarray, weight: float, prox_iterations: int = 2) -> np.ndarray:
    if weight <= 0.0:
        return np.clip(P, 0.0, 1.0)
    px = np.zeros_like(P)
    py = np.zeros_like(P)
    tau_dual = 0.249
    lam = max(float(weight), 1e-12)
    for _ in range(max(int(prox_iterations), 1)):
        div_p = discrete_divergence(px, py)
        gx, gy = discrete_gradient(div_p - P / lam)
        px, py = dual_ball_projection(px + tau_dual * gx, py + tau_dual * gy)
    out = P - lam * discrete_divergence(px, py)
    return np.clip(out, 0.0, 1.0)


def objective(measurements: list[tuple[float, tuple[int, int], float]], P: np.ndarray, state: TargetState, cfg: SimulationConfig) -> float:
    val = 0.0
    for t, node_index, meas in measurements:
        try:
            C, F, G, _, _ = separable_coefficients(t, node_index, state, cfg)
            eps = float(np.abs(1.0 + C * (G @ P @ F)) ** 2)
            val += (meas - eps) ** 2
        except ValueError:
            val += 1e6
    return float(val)


def retrieve_shadow_profile_rectangular(measurements: list[tuple[float, tuple[int, int], float]], state: TargetState,
                                        cfg: SimulationConfig, return_history: bool = False):
    best_cost = np.inf
    best_P = None
    history: list[float] = []
    best_dims = (cfg.target_width, cfg.target_height)

    def search(width_grid: np.ndarray, height_grid: np.ndarray) -> None:
        nonlocal best_cost, best_P, best_dims, history
        for w in width_grid:
            for h in height_grid:
                _, _, P = rectangle_profile(cfg, float(w), float(h))
                cost = objective(measurements, P, state, cfg)
                if cost < best_cost:
                    best_cost = cost
                    best_P = P
                    best_dims = (float(w), float(h))
                history.append(best_cost)

    coarse_w = np.linspace(max(cfg.delta_x, 0.8 * cfg.target_width), 1.2 * cfg.target_width, 11)
    coarse_h = np.linspace(max(cfg.delta_z, 0.8 * cfg.target_height), 1.2 * cfg.target_height, 11)
    search(coarse_w, coarse_h)

    dw = max(cfg.delta_x, 0.4)
    dh = max(cfg.delta_z, 0.4)
    fine_w = np.linspace(max(cfg.delta_x, best_dims[0] - dw), best_dims[0] + dw, 11)
    fine_h = np.linspace(max(cfg.delta_z, best_dims[1] - dh), best_dims[1] + dh, 11)
    search(fine_w, fine_h)

    if best_P is None:
        _, _, best_P = rectangle_shadow_pixels(cfg)
    return (best_P, history, best_dims) if return_history else best_P


def initial_profile_guess(measurements: list[tuple[float, tuple[int, int], float]], state: TargetState, cfg: SimulationConfig) -> np.ndarray:
    xs, zs, P0 = rectangle_shadow_pixels(cfg)
    score = np.zeros_like(P0, dtype=float)
    for t, node_index, meas in measurements:
        try:
            C, F, G, _, _ = separable_coefficients(t, node_index, state, cfg)
        except ValueError:
            continue
        atom = np.real(C * np.outer(G, F))
        score += (meas - 1.0) * atom
    score -= score.min()
    if score.max() > 0:
        score /= score.max()
    return score


def _smooth_data_cost(measurements, P, state, cfg) -> float:
    val = 0.0
    for t, node_index, meas in measurements:
        try:
            C, F, G, _, _ = separable_coefficients(t, node_index, state, cfg)
            eps = float(np.abs(1.0 + C * (G @ P @ F)) ** 2)
            val += (meas - eps) ** 2
        except ValueError:
            val += 1e6
    return float(val)


def _smooth_data_gradient(measurements, P, state, cfg) -> tuple[float, np.ndarray]:
    grad = np.zeros_like(P)
    val = 0.0
    for t, node_index, meas in measurements:
        _, eps, g = zone_a_field_and_gradient(P, t, node_index, state, cfg, meas)
        val += (meas - eps) ** 2
        grad += g
    return float(val), grad / max(len(measurements), 1)


def retrieve_shadow_profile(measurements: list[tuple[float, tuple[int, int], float]], state: TargetState, cfg: SimulationConfig,
                            iterations: int | None = None, return_history: bool = False,
                            log_prefix: str | None = None, initial_P: np.ndarray | None = None,
                            initial_gamma: float | None = None):
    """Monotone FISTA with Beck-Teboulle backtracking and adaptive restart for the Zone-A profile retrieval.

    The returned profile is the final iterate; no best-iterate tracker is used so that Algorithm 3 receives
    the true endpoint of Algorithm 2 as its warm start.
    """
    if initial_P is None:
        P = initial_profile_guess(measurements, state, cfg)
    else:
        P = np.clip(np.array(initial_P, dtype=float, copy=True), 0.0, 1.0)
    Y = P.copy()
    history: list[float] = []
    iters = cfg.N_P if iterations is None else iterations
    t_prev = 1.0
    L = 1.0 / max(cfg.gamma if initial_gamma is None else float(initial_gamma), 1e-12)
    L_max = 1e18
    eta_inc = 2.0
    eta_dec = 0.5
    F_prev = _smooth_data_cost(measurements, P, state, cfg)
    F_ref = max(abs(F_prev), 1.0)
    for k in range(iters):
        f_Y, grad_Y = _smooth_data_gradient(measurements, Y, state, cfg)
        # Beck-Teboulle backtracking to ensure descent of the smooth part.
        for _ in range(40):
            step = 1.0 / max(L, 1e-18)
            tv_weight = step * cfg.tau
            Z = Y - step * grad_Y
            P_next = tv_shrink(Z, tv_weight, prox_iterations=cfg.N_prox)
            diff = P_next - Y
            lhs = _smooth_data_cost(measurements, P_next, state, cfg)
            rhs = f_Y + float(np.sum(grad_Y * diff)) + 0.5 * L * float(np.sum(diff * diff))
            if lhs <= rhs + 1e-12:
                break
            L *= eta_inc
        # Adaptive restart on objective increase (O'Donoghue-Candes rule).
        F_next = lhs
        tol_F = 1e-10 * F_ref
        if F_next > F_prev + tol_F:
            t_prev = 1.0
            Y = P.copy()
            L *= eta_inc
            if log_prefix is not None:
                print(f"{log_prefix} iteration {k + 1}/{iters}: restart (F increased), step = {1.0 / L}, cost = {F_prev}")
            history.append(F_prev)
            if L > L_max or (1.0 / L) < 1e-10 * F_ref:
                if log_prefix is not None:
                    print(f"{log_prefix} iteration {k + 1}/{iters}: step below tolerance, terminating")
                break
            continue
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_prev * t_prev))
        Y_next = P_next + ((t_prev - 1.0) / t_new) * (P_next - P)
        # Shrink the Lipschitz estimate for the next iteration (standard BT).
        L = max(L * eta_dec, 1e-6)
        P = P_next
        Y = Y_next
        t_prev = t_new
        F_prev = F_next
        history.append(F_next)
        if log_prefix is not None:
            print(f"{log_prefix} iteration {k + 1}/{iters}: step = {1.0 / L}, cost = {F_next}")
        # Early termination when the algorithm has effectively converged.
        if L > L_max or (1.0 / L) < 1e-10 * F_ref:
            if log_prefix is not None:
                print(f"{log_prefix} iteration {k + 1}/{iters}: step below tolerance, terminating")
            break

    # Binarise the final iterate by selecting the threshold that minimises the Zone-A objective.
    best_bin_cost = np.inf
    P_hat = (P >= 0.5).astype(float)
    for thr in np.linspace(0.3, 0.7, 9):
        cand = (P >= thr).astype(float)
        cand_cost = objective(measurements, cand, state, cfg)
        if cand_cost < best_bin_cost:
            best_bin_cost = cand_cost
            P_hat = cand
    if log_prefix is not None:
        print(f"{log_prefix} final soft cost = {F_prev}, binarised cost = {best_bin_cost}")
    history.append(best_bin_cost)
    return (P_hat, history) if return_history else P_hat


def _residuals_motion(measurements, P, state, cfg) -> np.ndarray:
    out = np.zeros(len(measurements), dtype=float)
    for i, (t, node_index, meas) in enumerate(measurements):
        try:
            C, F, G, _, _ = separable_coefficients(t, node_index, state, cfg)
            eps = float(np.abs(1.0 + C * (G @ P @ F)) ** 2)
        except ValueError:
            eps = meas
        out[i] = meas - eps
    return out


def _jacobian_motion_position(measurements, P, state, cfg, h_x: float = 0.05, h_y: float = 0.05, h_z: float = 0.05):
    r0 = _residuals_motion(measurements, P, state, cfg)
    J = np.zeros((len(measurements), 3), dtype=float)
    for j, (attr, h) in enumerate((('X0', h_x), ('Y0', h_y), ('H0', h_z))):
        probe = TargetState(**state.__dict__)
        setattr(probe, attr, getattr(state, attr) + h)
        r_plus = _residuals_motion(measurements, P, probe, cfg)
        J[:, j] = (r_plus - r0) / h
    return J, r0


def _velocity_numerical_gradient(measurements, P, state, cfg, h_vx: float = 1e-3, h_vy: float = 1e-3, h_vh: float = 1e-3) -> np.ndarray:
    grad = np.zeros(3, dtype=float)
    base = objective(measurements, P, state, cfg)
    for j, (attr, h) in enumerate((('VX', h_vx), ('VY', h_vy), ('VH', h_vh))):
        plus = TargetState(**state.__dict__)
        minus = TargetState(**state.__dict__)
        setattr(plus, attr, getattr(state, attr) + h)
        setattr(minus, attr, getattr(state, attr) - h)
        jp = objective(measurements, P, plus, cfg)
        jm = objective(measurements, P, minus, cfg)
        grad[j] = (jp - jm) / (2.0 * h)
    return grad, base


def _motion_update_reduce_cost(measurements, P_current, state, cfg, log_prefix, n, steps):
    """Reduce the Zone-A objective J(theta) as much as practical for a fixed profile P_current.

    The update runs three standard steps in sequence, each accepted only if it does not increase the cost:
      (i)  multiresolution coarse grid search over (X0, H0),
      (ii) Levenberg-Marquardt Gauss-Newton on (X0, Y0, H0),
      (iii) Armijo-backtracking gradient descent on (V_X, V_Y, V_H) using a numerical gradient.
    """
    base = objective(measurements, P_current, state, cfg)
    # (i) Multiresolution coarse grid search over target translations in the rotational (x', z') plane.
    #
    # The target-centred shadow profile is defined on the rotational frame at t_ref, so the natural
    # degrees of freedom for a coarse grid search are translations (d_xprime, d_zprime) in that frame,
    # not direct (X0, H0) offsets in the ground-fixed frame (which would mix axes because the two frames
    # are related by a non-trivial rotation Q(t_ref)). For each (d_xprime, d_zprime) probe we lift the
    # rotational-frame shift into the ground-fixed frame via [dX0, dY0, dH0] = Q(t_ref)^T [d_xprime, 0,
    # d_zprime] and evaluate the Zone-A cost at the shifted state. The shift does not touch the velocity.
    Q_ref = rotation_matrix(float(state.t_ref), cfg)

    def _probe_rot_grid(half_pts: int, step_xp: float, step_zp: float, around: TargetState) -> tuple:
        best = around
        best_c = objective(measurements, P_current, around, cfg)
        for dqx in range(-half_pts, half_pts + 1):
            for dpz in range(-half_pts, half_pts + 1):
                if dqx == 0 and dpz == 0:
                    continue
                shift_rot = np.array([dqx * step_xp, 0.0, dpz * step_zp], dtype=float)
                shift_gfix = Q_ref.T @ shift_rot
                probe = TargetState(**around.__dict__)
                probe.X0 = float(around.X0 + shift_gfix[0])
                probe.Y0 = float(around.Y0 + shift_gfix[1])
                probe.H0 = float(around.H0 + shift_gfix[2])
                probe_c = objective(measurements, P_current, probe, cfg)
                if np.isfinite(probe_c) and probe_c < best_c:
                    best_c = probe_c
                    best = probe
        return best, best_c

    shrink = 1.0 / np.sqrt(n + 1.0)
    coarse_step_xp = max(2.0 * cfg.delta_x, 2.0 * shrink)
    coarse_step_zp = max(2.0 * cfg.delta_z, 2.0 * shrink)
    coarse_state, coarse_cost = _probe_rot_grid(5, coarse_step_xp, coarse_step_zp, state)
    fine_state, fine_cost = _probe_rot_grid(3, cfg.delta_x, cfg.delta_z, coarse_state)
    if np.isfinite(fine_cost) and fine_cost < base:
        dX = fine_state.X0 - state.X0
        dY = fine_state.Y0 - state.Y0
        dH = fine_state.H0 - state.H0
        state = fine_state
        base = fine_cost
        if log_prefix is not None:
            print(f"{log_prefix} coarse position search {n + 1}/{steps}: dX0 = {dX}, dY0 = {dY}, dH0 = {dH}, cost = {base}")
    # (ii) Levenberg-Marquardt Gauss-Newton on (X0, Y0, H0).
    try:
        J, r0 = _jacobian_motion_position(measurements, P_current, state, cfg)
    except Exception:
        J, r0 = None, None
    if J is not None and np.isfinite(J).all() and np.isfinite(r0).all():
        JTJ = J.T @ J
        lam = max(1e-6, 1e-3 * float(np.trace(JTJ)) / max(JTJ.shape[0], 1))
        rhs = J.T @ r0
        try:
            delta = np.linalg.solve(JTJ + lam * np.eye(3), rhs)
            trial = TargetState(**state.__dict__)
            trial.X0 = float(state.X0 + delta[0])
            trial.Y0 = float(state.Y0 + delta[1])
            trial.H0 = float(state.H0 + delta[2])
            trial_cost = objective(measurements, P_current, trial, cfg)
            if np.isfinite(trial_cost) and trial_cost <= base:
                state = trial
                base = trial_cost
                if log_prefix is not None:
                    print(f"{log_prefix} Gauss-Newton position step {n + 1}/{steps}: dX0 = {delta[0]}, dY0 = {delta[1]}, dH0 = {delta[2]}, cost = {trial_cost}")
        except np.linalg.LinAlgError:
            pass
    # (iii) Armijo-backtracking gradient descent on (V_X, V_Y, V_H).
    try:
        grad_v, base_v = _velocity_numerical_gradient(measurements, P_current, state, cfg)
    except Exception:
        grad_v, base_v = None, base
    if grad_v is not None and np.isfinite(grad_v).all():
        grad_norm = float(np.linalg.norm(grad_v))
        if grad_norm > 0:
            step_v = 1.0 / (grad_norm + 1e-12)
            for _ in range(20):
                trial = TargetState(**state.__dict__)
                trial.VX = float(state.VX - step_v * grad_v[0])
                trial.VY = float(state.VY - step_v * grad_v[1])
                trial.VH = float(state.VH - step_v * grad_v[2])
                trial_cost = objective(measurements, P_current, trial, cfg)
                if np.isfinite(trial_cost) and trial_cost <= base_v - 1e-4 * step_v * grad_norm * grad_norm:
                    state = trial
                    base = trial_cost
                    if log_prefix is not None:
                        print(f"{log_prefix} gradient velocity step {n + 1}/{steps}: step = {step_v}, dVX = {-step_v * grad_v[0]}, dVY = {-step_v * grad_v[1]}, dVH = {-step_v * grad_v[2]}, cost = {trial_cost}")
                    break
                step_v *= 0.5
    return state, base


def _centroid_shift_to_origin(P, state, cfg, xs_grid, zs_grid, log_prefix, n, steps):
    """Shift P so its centroid lands at the grid origin, and absorb the same physical shift into (X0, Y0, H0).

    The integer-pixel shift keeps P binary-valued and within its grid support. The ground-fixed compensation is
    the lift of the rotational-frame shift via Q(t_ref)^T so the target + state configuration is self-consistent.
    """
    mass = float(P.sum())
    if mass <= 1e-12:
        return P, state
    cx = float(np.sum(P * xs_grid[None, :]) / mass)
    cz = float(np.sum(P * zs_grid[:, None]) / mass)
    dq = int(round(cx / cfg.delta_x))
    dp = int(round(cz / cfg.delta_z))
    if dq == 0 and dp == 0:
        return P, state
    shifted = np.zeros_like(P)
    src_rows_lo = max(dp, 0)
    src_rows_hi = P.shape[0] + min(dp, 0)
    src_cols_lo = max(dq, 0)
    src_cols_hi = P.shape[1] + min(dq, 0)
    dst_rows_lo = max(-dp, 0)
    dst_rows_hi = shifted.shape[0] + min(-dp, 0)
    dst_cols_lo = max(-dq, 0)
    dst_cols_hi = shifted.shape[1] + min(-dq, 0)
    if src_rows_hi > src_rows_lo and src_cols_hi > src_cols_lo:
        shifted[dst_rows_lo:dst_rows_hi, dst_cols_lo:dst_cols_hi] = \
            P[src_rows_lo:src_rows_hi, src_cols_lo:src_cols_hi]
    shift_rot = np.array([dq * cfg.delta_x, 0.0, dp * cfg.delta_z], dtype=float)
    Q_ref = rotation_matrix(float(state.t_ref), cfg)
    shift_gfix = Q_ref.T @ shift_rot
    new_state = TargetState(**state.__dict__)
    new_state.X0 = float(state.X0 + shift_gfix[0])
    new_state.Y0 = float(state.Y0 + shift_gfix[1])
    new_state.H0 = float(state.H0 + shift_gfix[2])
    if log_prefix is not None:
        print(f"{log_prefix} centroid correction {n + 1}/{steps}: dq = {dq}, dp = {dp}, dX0 = {shift_gfix[0]}, dY0 = {shift_gfix[1]}, dH0 = {shift_gfix[2]}")
    return shifted, new_state


def refine_motion_parameters(measurements: list[tuple[float, tuple[int, int], float]], init_state: TargetState, cfg: SimulationConfig,
                             steps: int = 3, step_scale: float = 1e-5, return_history: bool = False,
                             log_prefix: str | None = None, initial_P: np.ndarray | None = None,
                             return_profile: bool = False, return_profiles_by_iteration: bool = False,
                             on_iteration=None):
    """Algorithm 3: centroid-first alternating refinement.

    Each outer iteration performs, in order:

      1. Algorithm 2: retrieve a profile P_out from (P_in, theta). P_in has zero centroid by construction; the
         output P_out may have a non-zero centroid.
      2. Motion update: update theta to reduce the Zone-A least-squares cost J(theta) as much as practical for
         the fixed P_out (coarse (X0, H0) grid search -> Gauss-Newton on positions -> Armijo-backtracking
         gradient descent on velocities).
      3. Centroid correction: translate P_out by the integer-pixel shift that sends its centroid to the origin,
         and absorb the same physical shift into (X0, Y0, H0) via Q(t_ref)^T so the target-plus-state
         configuration is self-consistent. The resulting profile P_in for the next outer iteration therefore
         has zero centroid by construction.

    The initial profile P_in^{(0)} passed to the first Algorithm-2 call is the all-zero shadow profile, which
    is trivially centred at the origin and makes no prior assumption about the target shape. Any caller-
    supplied initial_P is ignored for this first call.
    """
    state = TargetState(**init_state.__dict__)
    history: list[float] = []
    profile_history: list[float] = []
    profiles_by_iteration: list[np.ndarray] = []
    xs_grid, zs_grid, _ = rectangle_shadow_pixels(cfg)
    # Per the Algorithm-3 convention, the very first input to Algorithm 2 is the all-zero shadow
    # profile. This is trivially centred at the origin and makes no prior assumption about the
    # target shape; Algorithm 2 builds the first non-trivial profile from the measurements alone.
    # Any caller-supplied initial_P is ignored for this first call.
    P_in = np.zeros((cfg.M_z_pix, cfg.M_x_pix), dtype=float)
    for n in range(steps):
        gamma_outer = cfg.gamma / np.sqrt(n + 1.0)
        inner_prefix = None if log_prefix is None else f"{log_prefix} profile step {n + 1}/{steps}"
        # Step 1: Algorithm 2. P_in has zero centroid by construction; P_out may not.
        P_out, inner_hist = retrieve_shadow_profile(
            measurements,
            state,
            cfg,
            iterations=cfg.N_P,
            return_history=True,
            log_prefix=inner_prefix,
            initial_P=P_in,
            initial_gamma=gamma_outer,
        )
        profile_history.extend(inner_hist)
        base_after_alg2 = objective(measurements, P_out, state, cfg)
        if log_prefix is not None:
            print(f"{log_prefix} motion step {n + 1}/{steps}: initial_step = {gamma_outer}, cost_after_Alg2 = {base_after_alg2}")
        # Step 2: update motion parameters to reduce J(theta) as much as practical for fixed P_out.
        state, base_after_motion = _motion_update_reduce_cost(
            measurements, P_out, state, cfg, log_prefix, n, steps)
        # Step 3: centroid-shift P_out to the origin and absorb the lifted shift into (X0, Y0, H0).
        P_in, state = _centroid_shift_to_origin(P_out, state, cfg, xs_grid, zs_grid, log_prefix, n, steps)
        base = objective(measurements, P_in, state, cfg)
        history.append(base)
        # Record the centroid-at-origin profile that will be fed to the next Algorithm-2 call. This is the
        # profile whose centroid is guaranteed to be at the target-centred-frame origin, matching the
        # primary objective of Algorithm 3.
        profiles_by_iteration.append(P_in.copy())
        if on_iteration is not None:
            try:
                on_iteration(n + 1, state, P_in, base)
            except Exception:
                pass
    P_current = P_in
    if return_history and return_profile and return_profiles_by_iteration:
        return state, history, P_current, profile_history, profiles_by_iteration
    if return_history and return_profile:
        return state, history, P_current, profile_history
    if return_profile:
        return state, P_current
    return (state, history) if return_history else state


def pixel_difference(P_true: np.ndarray, P_hat: np.ndarray) -> int:
    return int(np.sum(np.abs(P_true.astype(int) - P_hat.astype(int))))
