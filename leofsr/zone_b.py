from __future__ import annotations

import itertools
import numpy as np
from .config import SimulationConfig, TargetState
from .geometry import target_position, receiver_node_centers, unit_vectors_from_satellite, slant_range
from .scattering import shadow_area_rectangle, bistatic_gain
from .zone_a import target_shadow_area


def steering_vector(mu_x: float, mu_y: float, cfg: SimulationConfig, n_x: int | None = None, n_y: int | None = None) -> np.ndarray:
    n_x = cfg.N_x if n_x is None else n_x
    n_y = cfg.N_y if n_y is None else n_y
    u = np.arange(n_x) - (n_x - 1) / 2.0
    v = np.arange(n_y) - (n_y - 1) / 2.0
    ax = np.exp(-1j * 2.0 * np.pi / cfg.wavelength * u * cfg.d_x * mu_x)
    ay = np.exp(-1j * 2.0 * np.pi / cfg.wavelength * v * cfg.d_y * mu_y)
    return np.kron(ax, ay)


def direct_path_coefficient(t: float, cfg: SimulationConfig, phase: float = 0.0) -> complex:
    # Time-varying direct-path amplitude tied to the satellite slant range.
    amp = 1.0 / max(slant_range(t, cfg), 1.0)
    amp0 = 1.0 / max(slant_range(0.0, cfg), 1.0)
    return (amp / amp0) * np.exp(1j * phase)


def simulate_zone_b_snapshot(t: float, node_index: tuple[int, int], state: TargetState, cfg: SimulationConfig,
                             alpha_d: complex | None = None, common_range: bool = True,
                             rng: np.random.Generator | None = None) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng(cfg.seed)
    if alpha_d is None:
        alpha_d = direct_path_coefficient(t, cfg)
    nodes = receiver_node_centers(cfg)
    node = next(row for row in nodes if int(row[3]) == node_index[0] and int(row[4]) == node_index[1])
    r_node = np.array(node[:3], dtype=float)
    r_t = target_position(t, state)
    yhat, _ = unit_vectors_from_satellite(t, cfg)
    qhat = (r_node - r_t)
    qhat = qhat / np.linalg.norm(qhat)
    area = target_shadow_area(cfg)
    rtr = np.linalg.norm(r_t) if common_range else np.linalg.norm(r_node - r_t)
    gt = bistatic_gain(area, rtr, cfg)
    a_dir = steering_vector(float(yhat[0]), float(yhat[1]), cfg)
    a_scat = steering_vector(float(qhat[0]), float(qhat[1]), cfg)
    noise = cfg.noise_sigma / np.sqrt(2.0) * (rng.standard_normal(a_dir.shape) + 1j * rng.standard_normal(a_dir.shape))
    return alpha_d * a_dir + (gt * alpha_d) * a_scat + noise


def zone_b_normalized_response(t: float, node_index: tuple[int, int], state: TargetState, cfg: SimulationConfig,
                               common_range: bool = True) -> float:
    nodes = receiver_node_centers(cfg)
    node = next(row for row in nodes if int(row[3]) == node_index[0] and int(row[4]) == node_index[1])
    r_node = np.array(node[:3], dtype=float)
    r_t = target_position(t, state)
    yhat, _ = unit_vectors_from_satellite(t, cfg)
    qhat = (r_node - r_t)
    qhat = qhat / np.linalg.norm(qhat)
    area = target_shadow_area(cfg)
    rtr = np.linalg.norm(r_t) if common_range else np.linalg.norm(r_node - r_t)
    gt = bistatic_gain(area, rtr, cfg)
    a_dir = steering_vector(float(yhat[0]), float(yhat[1]), cfg)
    a_scat = steering_vector(float(qhat[0]), float(qhat[1]), cfg)
    x = a_dir + gt * a_scat
    return float(np.real(np.vdot(x, x)) / np.real(np.vdot(a_dir, a_dir)))


def simulate_zone_b_snapshots(t0: float, node_index: tuple[int, int], state: TargetState, cfg: SimulationConfig,
                              L: int | None = None, rng: np.random.Generator | None = None) -> np.ndarray:
    if L is None:
        L = cfg.L_B
    if rng is None:
        rng = np.random.default_rng(cfg.seed)
    snaps = []
    for ell in range(L):
        t = t0 + ell * cfg.dt / max(L, 1)
        # vary the direct/scattered phase while keeping the direct-path amplitude time-varying via slant range
        alpha_d = direct_path_coefficient(t, cfg, phase=0.1 * ell)
        snaps.append(simulate_zone_b_snapshot(t, node_index, state, cfg, alpha_d=alpha_d, rng=rng))
    return np.asarray(snaps)


def sample_covariance(snapshots: np.ndarray) -> np.ndarray:
    X = np.asarray(snapshots, dtype=np.complex128)
    return np.einsum('li,lj->ij', X.conj(), X, optimize=True) / X.shape[0]


def _subarray_indices(n_x: int, n_y: int, m_x: int, m_y: int) -> list[np.ndarray]:
    idx = []
    for ix in range(n_x - m_x + 1):
        for iy in range(n_y - m_y + 1):
            ids = []
            for ux in range(m_x):
                for vy in range(m_y):
                    ids.append((ix + ux) * n_y + (iy + vy))
            idx.append(np.array(ids, dtype=int))
    return idx


def spatially_smoothed_covariance(snapshots: np.ndarray, cfg: SimulationConfig,
                                  m_x: int | None = None, m_y: int | None = None) -> np.ndarray:
    m_x = cfg.M_x if m_x is None else m_x
    m_y = cfg.M_y if m_y is None else m_y
    idxs = _subarray_indices(cfg.N_x, cfg.N_y, m_x, m_y)
    Rs = []
    J = np.fliplr(np.eye(m_x * m_y))
    for idx in idxs:
        Xs = snapshots[:, idx]
        Rs_i = sample_covariance(Xs)
        Rs_fb = 0.5 * (Rs_i + np.einsum('ab,bc,cd->ad', J, Rs_i.conj(), J, optimize=True))
        Rs.append(Rs_fb)
    return sum(Rs) / len(Rs)


def music_spectrum_2d(R: np.ndarray, cfg: SimulationConfig, mu_x_grid: np.ndarray, mu_y_grid: np.ndarray,
                      num_sources: int = 2, n_x: int | None = None, n_y: int | None = None) -> np.ndarray:
    n_x = cfg.M_x if n_x is None else n_x
    n_y = cfg.M_y if n_y is None else n_y
    eigvals, eigvecs = np.linalg.eigh(R)
    order = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, order]
    En = eigvecs[:, num_sources:]
    spec = np.zeros((len(mu_x_grid), len(mu_y_grid)), dtype=float)
    for i, mx in enumerate(mu_x_grid):
        for j, my in enumerate(mu_y_grid):
            a = steering_vector(float(mx), float(my), cfg, n_x=n_x, n_y=n_y)
            with np.errstate(all='ignore'):
                projv = En.conj().T @ a
            projv = np.nan_to_num(projv, nan=0.0, posinf=0.0, neginf=0.0)
            denom = float(np.real(np.vdot(projv, projv)))
            spec[i, j] = 1.0 / max(float(denom), 1e-12)
    return spec


def estimate_two_sources_music_2d(snapshots: np.ndarray, cfg: SimulationConfig, direct_mu: tuple[float, float],
                                  mu_x_grid: np.ndarray | None = None, mu_y_grid: np.ndarray | None = None) -> dict:
    if mu_x_grid is None:
        mu_x_grid = np.linspace(-1.0, 1.0, 81)
    if mu_y_grid is None:
        mu_y_grid = np.linspace(-1.0, 1.0, 81)
    Rfb = spatially_smoothed_covariance(snapshots, cfg)
    spec = music_spectrum_2d(Rfb, cfg, mu_x_grid, mu_y_grid, num_sources=2, n_x=cfg.M_x, n_y=cfg.M_y)
    flat = np.argsort(spec.ravel())[::-1]
    peaks = []
    for idx in flat:
        i, j = np.unravel_index(idx, spec.shape)
        cand = (float(mu_x_grid[i]), float(mu_y_grid[j]), float(spec[i, j]))
        if all((cand[0]-p[0])**2 + (cand[1]-p[1])**2 > 0.02**2 for p in peaks):
            peaks.append(cand)
        if len(peaks) >= 6:
            break
    direct = min(peaks, key=lambda p: (p[0]-direct_mu[0])**2 + (p[1]-direct_mu[1])**2)
    remaining = [p for p in peaks if p != direct]
    scattered = max(remaining, key=lambda p: p[2]) if remaining else direct
    return {"Rfb": Rfb, "spectrum": spec, "peaks": peaks, "direct": direct[:2], "scattered": scattered[:2]}


def cancel_direct_path(snapshots: np.ndarray, cfg: SimulationConfig, direct_mu: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    a_dir = steering_vector(float(direct_mu[0]), float(direct_mu[1]), cfg)
    denom = np.vdot(a_dir, a_dir)
    X = np.asarray(snapshots, dtype=np.complex128)
    coeffs = np.einsum('i,li->l', a_dir.conj(), X, optimize=True) / denom
    residual = X - coeffs[:, None] * a_dir[None, :]
    return residual, coeffs


def _residual_marginal_covariances(residual: np.ndarray, n_x: int, n_y: int) -> tuple[np.ndarray, np.ndarray]:
    """Return Rx (n_x x n_x) and Ry (n_y x n_y) obtained by y- and x-marginalising the residual covariance.

    For a Kronecker-separable URA steering vector $\\mathbf a(\\mu_x,\\mu_y)=\\mathbf a_x(\\mu_x)\\otimes\\mathbf a_y(\\mu_y)$
    the full residual covariance $R_r$ inherits a Kronecker structure $\\Sigma_x\\otimes\\Sigma_y + \\sigma^2 I$.
    Marginalising over the orthogonal axis recovers the 1D per-axis covariance up to a positive scale, which
    is all that MUSIC needs since the peak location is scale-invariant.

    Rx is computed as Rx[u1, u2] = E[x[u1, v] x[u2, v]^*], matching the convention used when extracting the
    principal eigenvector as an estimate of the steering vector a_x(mu_x); this is the standard Hermitian-form
    sample covariance and distinguishes +mu from -mu correctly.
    """
    X = np.asarray(residual, dtype=np.complex128).reshape(residual.shape[0], n_x, n_y)
    # Rx[u1, u2] = (1/(L n_y)) sum_l sum_v x[l, u1, v] x[l, u2, v]^*
    Rx = np.einsum('luv,lwv->uw', X, X.conj(), optimize=True) / (X.shape[0] * n_y)
    # Ry[v1, v2] = (1/(L n_x)) sum_l sum_u x[l, u, v1] x[l, u, v2]^*
    Ry = np.einsum('luv,luw->vw', X, X.conj(), optimize=True) / (X.shape[0] * n_x)
    return Rx, Ry


def _music_spectrum_axis(R_axis: np.ndarray, cfg: SimulationConfig, grid: np.ndarray, axis: str,
                         n_x: int, n_y: int) -> np.ndarray:
    eigvals, eigvecs = np.linalg.eigh(R_axis)
    order = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, order]
    En = eigvecs[:, 1:]
    out = np.zeros(len(grid), dtype=float)
    for i, mu in enumerate(grid):
        if axis == 'x':
            a = steering_vector(float(mu), 0.0, cfg, n_x=n_x, n_y=1)
        else:
            a = steering_vector(0.0, float(mu), cfg, n_x=1, n_y=n_y)
        proj = En.conj().T @ a
        with np.errstate(all='ignore'):
            proj = np.nan_to_num(proj, nan=0.0, posinf=0.0, neginf=0.0)
        denom = float(np.real(np.vdot(proj, proj)))
        out[i] = 1.0 / max(denom, 1e-12)
    return out


def estimate_scattered_direction_residual(snapshots: np.ndarray, cfg: SimulationConfig, direct_mu: tuple[float, float],
                                          mu_x_grid: np.ndarray | None = None, mu_y_grid: np.ndarray | None = None) -> dict:
    """Residual-subspace scattered-direction estimate via separable 1D MUSIC.

    After direct-path cancellation the residual array is dominated by a single scattered mode whose array
    response is Kronecker-separable across the two URA axes. Marginalising the residual covariance to obtain
    $R_x\\in\\mathbb C^{N_X\\times N_X}$ and $R_y\\in\\mathbb C^{N_Y\\times N_Y}$ reduces the 2D MUSIC peak search
    to two independent 1D peak searches, which is both faster and more numerically robust for rank-one data.
    """
    if mu_x_grid is None:
        mu_x_grid = np.linspace(-1.0, 1.0, 81)
    if mu_y_grid is None:
        mu_y_grid = np.linspace(-1.0, 1.0, 81)
    residual, coeffs = cancel_direct_path(snapshots, cfg, direct_mu)
    Rx, Ry = _residual_marginal_covariances(residual, cfg.N_x, cfg.N_y)

    spec_x_coarse = _music_spectrum_axis(Rx, cfg, mu_x_grid, 'x', cfg.N_x, cfg.N_y)
    spec_y_coarse = _music_spectrum_axis(Ry, cfg, mu_y_grid, 'y', cfg.N_x, cfg.N_y)
    mu_x = float(mu_x_grid[int(np.argmax(spec_x_coarse))])
    mu_y = float(mu_y_grid[int(np.argmax(spec_y_coarse))])

    spec_x = spec_x_coarse
    spec_y = spec_y_coarse
    mu_x_refine = None
    mu_y_refine = None
    if cfg.music_two_stage and len(mu_x_grid) > 1 and len(mu_y_grid) > 1:
        dmu_x = float(abs(mu_x_grid[1] - mu_x_grid[0]))
        dmu_y = float(abs(mu_y_grid[1] - mu_y_grid[0]))
        x_lo = max(float(mu_x_grid[0]), mu_x - dmu_x)
        x_hi = min(float(mu_x_grid[-1]), mu_x + dmu_x)
        y_lo = max(float(mu_y_grid[0]), mu_y - dmu_y)
        y_hi = min(float(mu_y_grid[-1]), mu_y + dmu_y)
        if x_hi > x_lo:
            mu_x_refine = np.linspace(x_lo, x_hi, max(int(cfg.music_grid_refine_x), 2))
            spec_x = _music_spectrum_axis(Rx, cfg, mu_x_refine, 'x', cfg.N_x, cfg.N_y)
            mu_x = float(mu_x_refine[int(np.argmax(spec_x))])
        if y_hi > y_lo:
            mu_y_refine = np.linspace(y_lo, y_hi, max(int(cfg.music_grid_refine_y), 2))
            spec_y = _music_spectrum_axis(Ry, cfg, mu_y_refine, 'y', cfg.N_x, cfg.N_y)
            mu_y = float(mu_y_refine[int(np.argmax(spec_y))])

    return {
        "residual": residual,
        "coeffs": coeffs,
        "Rx": Rx,
        "Ry": Ry,
        "spectrum_x": spec_x,
        "spectrum_y": spec_y,
        "spectrum_x_coarse": spec_x_coarse,
        "spectrum_y_coarse": spec_y_coarse,
        "mu_x_grid_coarse": mu_x_grid,
        "mu_y_grid_coarse": mu_y_grid,
        "mu_x_grid_refine": mu_x_refine,
        "mu_y_grid_refine": mu_y_refine,
        "scattered": (mu_x, mu_y),
    }


def marginal_covariances(Rfb: np.ndarray, cfg: SimulationConfig) -> tuple[np.ndarray, np.ndarray]:
    Rx = np.zeros((cfg.M_x, cfg.M_x), dtype=complex)
    Ry = np.zeros((cfg.M_y, cfg.M_y), dtype=complex)
    for u1 in range(cfg.M_x):
        for u2 in range(cfg.M_x):
            vals = []
            for v in range(cfg.M_y):
                vals.append(Rfb[u1 * cfg.M_y + v, u2 * cfg.M_y + v])
            Rx[u1, u2] = np.mean(vals)
    for v1 in range(cfg.M_y):
        for v2 in range(cfg.M_y):
            vals = []
            for u in range(cfg.M_x):
                vals.append(Rfb[u * cfg.M_y + v1, u * cfg.M_y + v2])
            Ry[v1, v2] = np.mean(vals)
    return Rx, Ry


def music_spectrum_1d(R: np.ndarray, grid: np.ndarray, cfg: SimulationConfig, axis: str, num_sources: int = 2) -> np.ndarray:
    eigvals, eigvecs = np.linalg.eigh(R)
    order = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, order]
    En = eigvecs[:, num_sources:]
    out = np.zeros(len(grid), dtype=float)
    for i, mu in enumerate(grid):
        if axis == 'x':
            a = steering_vector(float(mu), 0.0, cfg, n_x=cfg.M_x, n_y=1)
        else:
            a = steering_vector(0.0, float(mu), cfg, n_x=1, n_y=cfg.M_y)
        with np.errstate(all='ignore'):
            projv = En.conj().T @ a
        projv = np.nan_to_num(projv, nan=0.0, posinf=0.0, neginf=0.0)
        denom = float(np.real(np.vdot(projv, projv)))
        out[i] = 1.0 / max(float(denom), 1e-12)
    return out


def estimate_two_sources_music_1d(snapshots: np.ndarray, cfg: SimulationConfig, direct_mu: tuple[float, float],
                                  grid: np.ndarray | None = None) -> dict:
    if grid is None:
        grid = np.linspace(-1.0, 1.0, 161)
    Rfb = spatially_smoothed_covariance(snapshots, cfg)
    Rx, Ry = marginal_covariances(Rfb, cfg)
    sx = music_spectrum_1d(Rx, grid, cfg, 'x')
    sy = music_spectrum_1d(Ry, grid, cfg, 'y')
    idx_x = np.argsort(sx)[::-1][:6]
    idx_y = np.argsort(sy)[::-1][:6]
    peaks_x = [float(grid[i]) for i in idx_x]
    peaks_y = [float(grid[i]) for i in idx_y]
    dir_x = min(peaks_x, key=lambda v: (v-direct_mu[0])**2)
    dir_y = min(peaks_y, key=lambda v: (v-direct_mu[1])**2)
    scat_x = max([v for v in peaks_x if v != dir_x], key=lambda v: sx[np.argmin(np.abs(grid-v))], default=dir_x)
    scat_y = max([v for v in peaks_y if v != dir_y], key=lambda v: sy[np.argmin(np.abs(grid-v))], default=dir_y)
    return {"Rfb": Rfb, "Rx": Rx, "Ry": Ry, "sx": sx, "sy": sy, "direct": (dir_x, dir_y), "scattered": (scat_x, scat_y)}
