from __future__ import annotations

import argparse
from dataclasses import asdict, fields
from pathlib import Path
import sys

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from leofsr import SimulationConfig, TargetState, crossing_initial_state, receiver_node_centers, target_position, localize_from_los, CWNAKalmanFilter
from leofsr.geometry import unit_vectors_from_satellite
from leofsr.zone_b import simulate_zone_b_snapshots, estimate_scattered_direction_residual
from leofsr.zone_a import simulate_zone_a_fssr, retrieve_shadow_profile, refine_motion_parameters, rectangle_shadow_pixels, target_shadow_pixels_fine, zone_parameter_xi, pixel_difference, objective, node_relative_geometry


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Run LEOFSR simulation')
    for f in fields(SimulationConfig):
        if f.type in (int, float) or isinstance(f.default, (int, float)):
            p.add_argument(f'--{f.name}', type=type(f.default), default=f.default)
        elif isinstance(f.default, str):
            p.add_argument(f'--{f.name}', type=str, default=f.default)
    p.add_argument('--figdir', default='figures', type=str)
    return p


def cfg_from_args(args: argparse.Namespace) -> SimulationConfig:
    kwargs = {f.name: getattr(args, f.name, None) for f in fields(SimulationConfig)}
    return SimulationConfig(**kwargs)


def plot_motion_parameters(true_state: TargetState, zone_b_est: np.ndarray, zone_a_est: TargetState, figdir: Path) -> None:
    labels = ['X0', 'Y0', 'H0', 'VX', 'VY', 'VH']
    true_vals = np.array([true_state.X0, true_state.Y0, true_state.H0, true_state.VX, true_state.VY, true_state.VH])
    zb_vals = zone_b_est
    za_vals = np.array([zone_a_est.X0, zone_a_est.Y0, zone_a_est.H0, zone_a_est.VX, zone_a_est.VY, zone_a_est.VH])
    x = np.arange(len(labels))
    w = 0.25
    plt.figure(figsize=(10, 4))
    plt.bar(x - w, true_vals, width=w, label='True')
    plt.bar(x, zb_vals, width=w, label='Zone B')
    plt.bar(x + w, za_vals, width=w, label='Zone A')
    plt.xticks(x, labels)
    plt.title('True and recovered motion parameters')
    plt.legend()
    plt.tight_layout()
    plt.savefig(figdir / 'motion_parameters.png', dpi=160)
    plt.close()


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    cfg = cfg_from_args(args)
    figdir = Path(args.figdir)
    figdir.mkdir(parents=True, exist_ok=True)
    obsolete = [figdir / 'fssr_all_nodes.png', figdir / 'zone_a_zone_b_fssrs.png']
    for path in obsolete:
        if path.exists():
            path.unlink()

    true_state = crossing_initial_state(cfg, exact=(cfg.d_near == 0.0))
    times = np.linspace(cfg.t_start, cfg.t_end, cfg.num_times)
    times_plot = np.linspace(cfg.t_start, cfg.t_end, cfg.num_times_plot)
    nodes = receiver_node_centers(cfg)
    node_indices = [(int(r[3]), int(r[4])) for r in nodes]

    # Determine the full time support of Zone A from a dense probe, then sample Zone A and pre-entry Zone B uniformly.
    probe_times = np.linspace(cfg.t_start, cfg.t_end, max(4001, cfg.num_times_plot // 2))
    any_zone_a_probe = []
    for t in probe_times:
        any_zone_a_probe.append(any(zone_parameter_xi(float(t), idx, true_state, cfg) <= cfg.xi_th for idx in node_indices))
    any_zone_a_probe = np.array(any_zone_a_probe, dtype=bool)
    if np.any(any_zone_a_probe):
        t_zone_a_start = float(probe_times[np.argmax(any_zone_a_probe)])
        t_zone_a_end = float(probe_times[len(probe_times) - 1 - np.argmax(any_zone_a_probe[::-1])])
    else:
        t_zone_a_start = 0.0
        t_zone_a_end = 0.0
    times_zone_a = np.linspace(t_zone_a_start, t_zone_a_end, cfg.num_times_zone_a) if t_zone_a_end >= t_zone_a_start else np.array([0.0])
    if t_zone_a_start > cfg.t_start:
        times_zone_b = np.linspace(cfg.t_start, t_zone_a_start, cfg.num_times_zone_b, endpoint=False)
    else:
        times_zone_b = np.linspace(cfg.t_start, min(cfg.t_start + cfg.dt, 0.0), min(cfg.num_times_zone_b, 2))

    # Dense FSSR sampling for figures using the measurement equation directly, with measurement noise
    # at the SNR set by cfg.snr_db. A per-figure independent RNG is used so that repeated runs with
    # the same seed produce the same noisy FSSR traces.
    fssr_all_plot = np.zeros((len(times_plot), len(node_indices)))
    link_distance_plot = np.zeros((len(times_plot), len(node_indices)))
    zone_a_mask_plot = np.zeros_like(fssr_all_plot, dtype=bool)
    zone_b_mask_plot = np.zeros_like(fssr_all_plot, dtype=bool)
    fssr_plot_rng = np.random.default_rng(cfg.seed + 1)
    for ti, t in enumerate(times_plot):
        for ni, idx in enumerate(node_indices):
            fssr_all_plot[ti, ni] = simulate_zone_a_fssr(
                float(t), idx, true_state, cfg, rng=fssr_plot_rng, add_noise=True)
            dx, _, dz = node_relative_geometry(float(t), idx, true_state, cfg)
            link_distance_plot[ti, ni] = np.sqrt(dx * dx + dz * dz)
            xi = zone_parameter_xi(float(t), idx, true_state, cfg)
            zone_a_mask_plot[ti, ni] = xi <= cfg.xi_th
            zone_b_mask_plot[ti, ni] = xi > cfg.xi_th

    # Coarser samples for recovery/retrieval
    fssr_all = np.zeros((len(times), len(node_indices)))
    zone_a_mask = np.zeros_like(fssr_all, dtype=bool)
    zone_b_mask = np.zeros_like(fssr_all, dtype=bool)
    for ti, t in enumerate(times):
        for ni, idx in enumerate(node_indices):
            fssr_all[ti, ni] = simulate_zone_a_fssr(float(t), idx, true_state, cfg)
            xi = zone_parameter_xi(float(t), idx, true_state, cfg)
            zone_a_mask[ti, ni] = xi <= cfg.xi_th
            zone_b_mask[ti, ni] = xi > cfg.xi_th

    # Figure 1: per-node FSSR time series as multiple subfigures
    fig, axes = plt.subplots(cfg.K, cfg.K, figsize=(4 * cfg.K, 2.8 * cfg.K), sharex=True)
    axes = np.atleast_2d(axes)
    for ni, idx in enumerate(node_indices):
        ax = axes[idx[0], idx[1]]
        ax.plot(times_plot, fssr_all_plot[:, ni], '-', lw=1.0)
        ax.set_title(f'Node ({idx[0]},{idx[1]})')
        ax.set_xlabel('Time relative to closest link approach t=0 (s)')
        ax.set_ylabel('FSSR')
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"FSSR vs time per node (SNR = {cfg.snr_db:.1f} dB, delta_x = {cfg.delta_x:.3f} m, delta_z = {cfg.delta_z:.3f} m)")
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(figdir / 'fssr_all_nodes_vs_time.png', dpi=160)
    plt.close(fig)

    # Figure 2: per-node target-to-link distance vs time
    fig, axes = plt.subplots(cfg.K, cfg.K, figsize=(4 * cfg.K, 2.8 * cfg.K), sharex=True, sharey=True)
    axes = np.atleast_2d(axes)
    for ni, idx in enumerate(node_indices):
        ax = axes[idx[0], idx[1]]
        ax.plot(times_plot, link_distance_plot[:, ni], '-', lw=1.0)
        ax.set_title(f'Node ({idx[0]},{idx[1]})')
        ax.set_xlabel('Time relative to closest link approach t=0 (s)')
        ax.set_ylabel('Distance to link (m)')
        ax.grid(True, alpha=0.3)
    fig.suptitle('Per-node target-to-link perpendicular distance vs time')
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(figdir / 'target_to_link_distance_by_node.png', dpi=160)
    plt.close(fig)

    # Figure 3: per-node Zone A/Zone B classification vs time
    fig, axes = plt.subplots(cfg.K, cfg.K, figsize=(4 * cfg.K, 2.8 * cfg.K), sharex=True, sharey=True)
    axes = np.atleast_2d(axes)
    for ni, idx in enumerate(node_indices):
        ax = axes[idx[0], idx[1]]
        cls = np.where(zone_a_mask_plot[:, ni], 0.0, 1.0)
        ax.step(times_plot, cls, where='mid', lw=1.2)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(['Zone A', 'Zone B'])
        ax.set_ylim(-0.3, 1.3)
        ax.set_title(f'Node ({idx[0]},{idx[1]})')
        ax.set_xlabel('Time relative to closest link approach t=0 (s)')
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"Zone A / Zone B classification vs time per node (threshold xi_th={cfg.xi_th:.3f})")
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(figdir / 'zone_classification_vs_time.png', dpi=160)
    plt.close(fig)

    # Figure 4: Zone-A FSSRs node by node
    fig, axes = plt.subplots(cfg.K, cfg.K, figsize=(4 * cfg.K, 2.8 * cfg.K), sharex=True, sharey=True)
    axes = np.atleast_2d(axes)
    for ni, idx in enumerate(node_indices):
        ax = axes[idx[0], idx[1]]
        yy_full = fssr_all_plot[:, ni]
        yy_zone = np.where(zone_a_mask_plot[:, ni], yy_full, np.nan)
        ax.plot(times_plot, yy_full, color='0.85', lw=0.8)
        ax.plot(times_plot, yy_zone, '-', lw=1.2)
        ax.set_title(f'Node ({idx[0]},{idx[1]})')
        ax.set_xlabel('Time relative to closest link approach t=0 (s)')
        ax.set_ylabel('FSSR')
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"Zone-A FSSRs by node (strictly Zone A only; SNR = {cfg.snr_db:.1f} dB)")
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(figdir / 'zone_a_fssrs_by_node.png', dpi=160)
    plt.close(fig)

    # Figure 5: Zone-B FSSRs node by node, strictly Zone-B samples only
    fig, axes = plt.subplots(cfg.K, cfg.K, figsize=(4 * cfg.K, 2.8 * cfg.K), sharex=True, sharey=True)
    axes = np.atleast_2d(axes)
    for ni, idx in enumerate(node_indices):
        ax = axes[idx[0], idx[1]]
        tt = times_plot[zone_b_mask_plot[:, ni]]
        yy = fssr_all_plot[:, ni][zone_b_mask_plot[:, ni]]
        if len(tt) > 0:
            ax.plot(tt, yy, '-', lw=1.0)
        ax.axhline(1.0, color='k', ls='--', lw=0.8, alpha=0.6)
        ax.set_title(f'Node ({idx[0]},{idx[1]})')
        ax.set_xlabel('Time relative to closest link approach t=0 (s)')
        ax.set_ylabel('FSSR')
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"Zone-B FSSRs by node (strictly Zone B only; SNR = {cfg.snr_db:.1f} dB; dashed line = 1)")
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(figdir / 'zone_b_fssrs_by_node.png', dpi=160)
    plt.close(fig)

    # Zone B recovery using direct-path cancellation followed by residual scattered-direction estimation.
    def fit_state_from_positions(samples):
        tb = np.array([t for t, _ in samples], dtype=float)
        pb = np.array([p for _, p in samples], dtype=float)
        A = np.column_stack([np.ones_like(tb), tb])
        coef_x, *_ = np.linalg.lstsq(A, pb[:, 0], rcond=None)
        coef_y, *_ = np.linalg.lstsq(A, pb[:, 1], rcond=None)
        coef_h, *_ = np.linalg.lstsq(A, pb[:, 2], rcond=None)
        return np.array([coef_x[0], coef_y[0], coef_h[0], coef_x[1], coef_y[1], coef_h[1]])

    if cfg.bypass_zone_b:
        t_last = float(times_zone_b[-1]) if len(times_zone_b) > 0 else float(t_zone_a_start)
        true_pos_last = target_position(float(t_last), true_state)
        true_zone_b_end = np.array([true_pos_last[0], true_pos_last[1], true_pos_last[2], true_state.VX, true_state.VY, true_state.VH], dtype=float)
        est_zone_b_end = true_zone_b_end.copy()
        # Ideal-motion input to Zone A is the true state at t_K.
        zone_b_state = true_zone_b_end.copy()
        zone_b_source = 'bypassed: ideal motion parameters used for Zone A'
    else:
        zb_est_positions = []
        mu_x_grid = np.linspace(cfg.music_mu_min, cfg.music_mu_max, cfg.music_grid_residual_x)
        mu_y_grid = np.linspace(cfg.music_mu_min, cfg.music_mu_max, cfg.music_grid_residual_y)
        for t in times_zone_b:
            yhat, _ = unit_vectors_from_satellite(float(t), cfg)
            dirs = []
            pos = []
            candidates = []
            for idx, row in zip(node_indices, nodes):
                xi = zone_parameter_xi(float(t), idx, true_state, cfg)
                if xi <= cfg.xi_th:
                    continue
                candidates.append((xi, idx, row))
            candidates.sort(key=lambda x: x[0], reverse=True)
            for _, idx, row in candidates[:4]:
                rnode = np.array(row[:3], dtype=float)
                snaps = simulate_zone_b_snapshots(float(t), idx, true_state, cfg, L=cfg.L_B)
                est = estimate_scattered_direction_residual(snaps, cfg, (float(yhat[0]), float(yhat[1])), mu_x_grid=mu_x_grid, mu_y_grid=mu_y_grid)
                qx, qy = est['scattered']
                if qx * qx + qy * qy >= 1.0:
                    continue
                # Scattered-path direction is from target (above ground) to receiver (on ground),
                # so the vertical cosine is negative. The sign cannot be recovered by MUSIC alone
                # (which only determines the (mu_x, mu_y) direction cosines), but is fixed by the
                # physical constraint that the target lies above the receiver plane.
                qz = -np.sqrt(max(0.0, 1.0 - qx * qx - qy * qy))
                dirs.append([qx, qy, qz])
                pos.append(rnode)
            if len(dirs) >= 3:
                p_est, _ = localize_from_los(np.asarray(pos), np.asarray(dirs))
                zb_est_positions.append((float(t), p_est))

        if len(zb_est_positions) < 2:
            raise RuntimeError('Zone B recovery failed to produce enough localization points without fallback')
        dt_track = float(times_zone_b[1] - times_zone_b[0]) if len(times_zone_b) > 1 else cfg.dt
        kf = CWNAKalmanFilter(dt_track, cfg.q_x, cfg.q_y, cfg.q_h, r_var=10.0)
        z0 = zb_est_positions[0][1]
        z1 = zb_est_positions[1][1]
        print(f'Kalman initialize: time_index=0, t={zb_est_positions[0][0]}')
        print(f'Kalman initialize: time_index=1, t={zb_est_positions[1][0]}')
        kf.initialize(z0, z1)
        for k, (t_meas, z) in enumerate(zb_est_positions[2:], start=2):
            print(f'Kalman update: time_index={k}, t={t_meas}')
            kf.predict()
            kf.update(z)
        xk = kf.x.copy()
        t_last = zb_est_positions[-1][0]
        true_pos_last = target_position(float(t_last), true_state)
        true_zone_b_end = np.array([true_pos_last[0], true_pos_last[1], true_pos_last[2], true_state.VX, true_state.VY, true_state.VH], dtype=float)
        est_zone_b_end = np.array([xk[0], xk[1], xk[2], xk[3], xk[4], xk[5]], dtype=float)
        # Pass the state at t_K directly to Zone A (no back-propagation to t=0).
        zone_b_state = est_zone_b_end.copy()
        zone_b_source = 'direct-cancel-residual + kalman'

    # Zone A retrieval/refinement using many more Zone-A samples than the coarse recovery grid.
    measurements = []
    for t in times_zone_a:
        for idx in node_indices:
            if zone_parameter_xi(float(t), idx, true_state, cfg) <= cfg.xi_th:
                measurements.append((float(t), idx, float(simulate_zone_a_fssr(float(t), idx, true_state, cfg))))
    zone_b_init_state = TargetState(X0=float(zone_b_state[0]), Y0=float(zone_b_state[1]), H0=float(zone_b_state[2]),
                                    VX=float(zone_b_state[3]), VY=float(zone_b_state[4]), VH=float(zone_b_state[5]),
                                    t_ref=float(t_last))
    print('Zone B end time used as Zone-A handoff:', float(t_last))
    print('Zone B terminal true state [x, y, h, vx, vy, vh]:', true_zone_b_end)
    print('Zone B terminal estimated state [x, y, h, vx, vy, vh]:', est_zone_b_end)
    print('Zone B input parameter vector for Zone A [X0, Y0, H0, VX, VY, VH]:', zone_b_state)

    current_zone_a_state = TargetState(**zone_b_init_state.__dict__)
    current_pixel_counts = {'true': 0, 'retrieved': 0, 'diff': 0}
    motion_history = []  # list of (iter_idx, [X0, Y0, H0, VX, VY, VH], cost)

    def write_summary() -> None:
        summary_lines = [
            'LEOFSR figure parameter summary',
            'Time convention: t=0 is the instant of closest approach to the satellite-receiver link.',
            'Zone B Kalman tracking uses only pre-Zone-A time blocks.',
            'FSSR figures use numerical sums for Eq. (41)-(42).',
            f"delta_x = {cfg.delta_x} m",
            f"delta_z = {cfg.delta_z} m",
            f"num_times (coarse) = {cfg.num_times}",
            f"num_times_zone_b = {cfg.num_times_zone_b}",
            f"zone_b_kalman_blocks_used = {len(times_zone_b)}",
            f"zone_b_time_range = [{times_zone_b[0] if len(times_zone_b)>0 else 'NA'}, {times_zone_b[-1] if len(times_zone_b)>0 else 'NA'}]",
            f"num_times_zone_a = {cfg.num_times_zone_a}",
            f"zone_a_time_range = [{times_zone_a[0] if len(times_zone_a)>0 else 'NA'}, {times_zone_a[-1] if len(times_zone_a)>0 else 'NA'}]",
            f"num_times_plot (figures) = {cfg.num_times_plot}",
            f"music_grid = {cfg.music_grid}",
            f"music_mu_range = [{cfg.music_mu_min}, {cfg.music_mu_max}]",
            f"music_grid_residual_x = {cfg.music_grid_residual_x}",
            f"music_grid_residual_y = {cfg.music_grid_residual_y}",
            f"music_two_stage = {cfg.music_two_stage}",
            f"music_grid_refine_x = {cfg.music_grid_refine_x}",
            f"music_grid_refine_y = {cfg.music_grid_refine_y}",
            f"xi_th = {cfg.xi_th}",
            f"zone_b_source = {zone_b_source}",
            f"bypass_zone_b = {cfg.bypass_zone_b}",
            f"true_pixel_count = {current_pixel_counts['true']}",
            f"retrieved_pixel_count = {current_pixel_counts['retrieved']}",
            f"pixel_difference = {current_pixel_counts['diff']}",
            '',
            'True state (at t = 0):',
            f"  X0: {true_state.X0}",
            f"  Y0: {true_state.Y0}",
            f"  H0: {true_state.H0}",
            f"  VX: {true_state.VX}",
            f"  VY: {true_state.VY}",
            f"  VH: {true_state.VH}",
            f"True state (at t = t_K = {float(t_last)}):",
            f"  X_ref: {float(target_position(float(t_last), true_state)[0])}",
            f"  Y_ref: {float(target_position(float(t_last), true_state)[1])}",
            f"  H_ref: {float(target_position(float(t_last), true_state)[2])}",
            f"  VX: {true_state.VX}",
            f"  VY: {true_state.VY}",
            f"  VH: {true_state.VH}",
            f"Zone B state (input to Zone A at t_K = {float(t_last)}):",
            f"  X_ref: {float(zone_b_state[0])}",
            f"  Y_ref: {float(zone_b_state[1])}",
            f"  H_ref: {float(zone_b_state[2])}",
            f"  VX: {float(zone_b_state[3])}",
            f"  VY: {float(zone_b_state[4])}",
            f"  VH: {float(zone_b_state[5])}",
            'Zone A state (latest after Algorithm 3):',
            f"  X0: {current_zone_a_state.X0}",
            f"  Y0: {current_zone_a_state.Y0}",
            f"  H0: {current_zone_a_state.H0}",
            f"  VX: {current_zone_a_state.VX}",
            f"  VY: {current_zone_a_state.VY}",
            f"  VH: {current_zone_a_state.VH}",
            '',
            'SimulationConfig:',
        ]
        for k, v in asdict(cfg).items():
            summary_lines.append(f"  {k}: {v}")
        (figdir / 'figure_parameters.txt').write_text('\n'.join(summary_lines) + '\n')

    def on_zone_a_iteration(iter_idx: int, state_iter, profile_iter, cost_iter) -> None:
        current_zone_a_state.X0 = float(state_iter.X0)
        current_zone_a_state.Y0 = float(state_iter.Y0)
        current_zone_a_state.H0 = float(state_iter.H0)
        current_zone_a_state.VX = float(state_iter.VX)
        current_zone_a_state.VY = float(state_iter.VY)
        current_zone_a_state.VH = float(state_iter.VH)
        motion_history.append((
            int(iter_idx),
            [float(state_iter.X0), float(state_iter.Y0), float(state_iter.H0),
             float(state_iter.VX), float(state_iter.VY), float(state_iter.VH)],
            float(cost_iter),
        ))
        write_summary()
        tot = max(int(cfg.N_alt), 1)
        true_pos_ref = target_position(float(t_last), true_state)
        print(
            f"Algorithm 3 iteration {iter_idx}/{tot}: cost = {cost_iter}  (t_ref = {t_last})\n"
            f"                 refined       true (at t_ref)\n"
            f"  X_ref (m)= {state_iter.X0:>14.6g}   {true_pos_ref[0]:>14.6g}\n"
            f"  Y_ref (m)= {state_iter.Y0:>14.6g}   {true_pos_ref[1]:>14.6g}\n"
            f"  H_ref (m)= {state_iter.H0:>14.6g}   {true_pos_ref[2]:>14.6g}\n"
            f"  VX (m/s) = {state_iter.VX:>14.6g}   {true_state.VX:>14.6g}\n"
            f"  VY (m/s) = {state_iter.VY:>14.6g}   {true_state.VY:>14.6g}\n"
            f"  VH (m/s) = {state_iter.VH:>14.6g}   {true_state.VH:>14.6g}"
        )

    # Write an initial snapshot so figure_parameters.txt is never stale.
    write_summary()

    # Algorithm 3 uses an all-zero initial profile internally; no caller-side P_init is needed.
    zone_a_state, ref_hist, P_hat, cost_hist, profiles_by_iteration = refine_motion_parameters(
        measurements,
        zone_b_init_state,
        cfg,
        steps=max(cfg.N_alt, 1),
        step_scale=1e-5,
        return_history=True,
        log_prefix='Zone A refinement',
        return_profile=True,
        return_profiles_by_iteration=True,
        on_iteration=on_zone_a_iteration,
    )
    # Ensure the returned state is reflected in the summary sink.
    current_zone_a_state.X0 = float(zone_a_state.X0)
    current_zone_a_state.Y0 = float(zone_a_state.Y0)
    current_zone_a_state.H0 = float(zone_a_state.H0)
    current_zone_a_state.VX = float(zone_a_state.VX)
    current_zone_a_state.VY = float(zone_a_state.VY)
    current_zone_a_state.VH = float(zone_a_state.VH)

    # Figure: evolution of refined motion parameters across Algorithm-3 iterations
    if motion_history:
        iters = [row[0] for row in motion_history]
        vals = np.array([row[1] for row in motion_history], dtype=float)  # shape (N, 6)
        # Reference values evaluated at the Zone-A handoff time t_K so that the comparison is consistent
        # with the t_ref=t_last convention used by Zone A processing.
        true_pos_ref = target_position(float(t_last), true_state)
        true_vec = np.array([true_pos_ref[0], true_pos_ref[1], true_pos_ref[2],
                             true_state.VX, true_state.VY, true_state.VH], dtype=float)
        zb_vec = np.array([float(zone_b_state[0]), float(zone_b_state[1]), float(zone_b_state[2]),
                            float(zone_b_state[3]), float(zone_b_state[4]), float(zone_b_state[5])], dtype=float)
        labels = [r'$X_0$ (m)', r'$Y_0$ (m)', r'$H_0$ (m)', r'$V_X$ (m/s)', r'$V_Y$ (m/s)', r'$V_H$ (m/s)']
        fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True)
        for k, ax in enumerate(axes.flat):
            ax.plot(iters, vals[:, k], 'o-', lw=1.2, label='refined')
            ax.axhline(true_vec[k], color='k', ls='--', lw=0.9, label='true')
            ax.axhline(zb_vec[k], color='tab:orange', ls=':', lw=0.9, label='Zone B init')
            ax.set_ylabel(labels[k])
            ax.grid(True, alpha=0.3)
            if k == 0:
                ax.legend(loc='best', fontsize=8)
        for ax in axes[-1, :]:
            ax.set_xlabel('Algorithm 3 iteration')
        fig.suptitle('Refined motion parameters across Algorithm 3 iterations')
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        fig.savefig(figdir / 'zone_a_motion_evolution.png', dpi=160)
        plt.close(fig)

    # Build the single shared scene grid used by every profile figure below. Both the
    # per-iteration plot and the final true-vs-retrieved plot embed the 21x21 retrieval
    # profile into this same padded grid so that the coordinate frame is identical across
    # figures. The scene grid is symmetric about zero with the same pixel spacing as the
    # retrieval grid, so retrieval-pixel centres coincide exactly with scene-pixel centres.
    xs, zs, P_true_local = rectangle_shadow_pixels(cfg)
    x_extent_local = [xs[0] - cfg.delta_x / 2.0, xs[-1] + cfg.delta_x / 2.0]
    z_extent_local = [zs[0] - cfg.delta_z / 2.0, zs[-1] + cfg.delta_z / 2.0]
    xlim = 1.5 * max(abs(x_extent_local[0]), abs(x_extent_local[1]), cfg.target_width / 2.0)
    zlim = 1.5 * max(abs(z_extent_local[0]), abs(z_extent_local[1]), cfg.target_height / 2.0)
    n_half_x = int(np.ceil(xlim / cfg.delta_x))
    n_half_z = int(np.ceil(zlim / cfg.delta_z))
    x_scene = (np.arange(2 * n_half_x + 1) - n_half_x) * cfg.delta_x
    z_scene = (np.arange(2 * n_half_z + 1) - n_half_z) * cfg.delta_z
    scene_extent = [x_scene[0] - cfg.delta_x / 2.0, x_scene[-1] + cfg.delta_x / 2.0,
                    z_scene[0] - cfg.delta_z / 2.0, z_scene[-1] + cfg.delta_z / 2.0]

    def _embed_in_scene(P_local: np.ndarray) -> np.ndarray:
        out = np.zeros((len(z_scene), len(x_scene)), dtype=float)
        x0_scene = float(x_scene[0])
        z0_scene = float(z_scene[0])
        for i_local, zc in enumerate(zs):
            zi = int(round((float(zc) - z0_scene) / cfg.delta_z))
            if not (0 <= zi < len(z_scene)):
                continue
            for j_local, xc in enumerate(xs):
                xi = int(round((float(xc) - x0_scene) / cfg.delta_x))
                if not (0 <= xi < len(x_scene)):
                    continue
                out[zi, xi] = P_local[i_local, j_local]
        return out

    # Figure 6: retrieved shadow profile at each Algorithm-3 iteration, embedded in the same
    # scene grid as the final true-vs-retrieved figure.
    if profiles_by_iteration:
        nprof = len(profiles_by_iteration)
        ncols = min(5, nprof)
        nrows = int(np.ceil(nprof / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.2 * nrows), squeeze=False)
        for i, P_iter in enumerate(profiles_by_iteration):
            ax = axes[i // ncols, i % ncols]
            ax.imshow(_embed_in_scene(P_iter), origin='lower', cmap='gray', extent=scene_extent,
                      interpolation='nearest', vmin=0.0, vmax=1.0)
            ax.set_xlim(x_scene[0] - cfg.delta_x / 2.0, x_scene[-1] + cfg.delta_x / 2.0)
            ax.set_ylim(z_scene[0] - cfg.delta_z / 2.0, z_scene[-1] + cfg.delta_z / 2.0)
            ax.set_aspect('equal')
            ax.set_title(f'Alg. 3 iter {i + 1}')
            ax.set_xlabel("x' (m)")
            ax.set_ylabel("z' (m)")
        for j in range(nprof, nrows * ncols):
            axes[j // ncols, j % ncols].axis('off')
        fig.suptitle('Retrieved shadow profile by Algorithm-3 iteration')
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(figdir / 'zone_a_profile_by_algorithm3_iteration.png', dpi=160)
        plt.close(fig)

    # Render the TRUE profile on the fine forward grid (cfg.delta_fwd). We plot the fine
    # profile array directly with its own extent rather than re-binning it into a scene grid:
    # any half-pixel mismatch between the source and a synthesised scene grid would otherwise
    # cause aliasing (every source pixel landing on the same target pixel as its neighbour,
    # producing a regular dotted/mesh pattern on the rendered triangle).
    xs_fwd, zs_fwd, P_true_fwd = target_shadow_pixels_fine(cfg)
    delta_fwd = float(cfg.delta_fwd)
    # Pad the fine true profile with zeros so it spans the full scene extent
    # (-xlim..+xlim, -zlim..+zlim). Without this padding, when the scene is larger than the
    # native target-pixel bounding box (>6 m x 6 m at default delta_fwd), the matplotlib
    # axes set_xlim/set_ylim would enlarge the visible region beyond the imshow extent and
    # render the four border strips with the figure background colour (white) instead of
    # value 0 (black). The padded fine grid is centred on the same lattice as xs_fwd/zs_fwd
    # so the rendered triangle is bit-identical to the unpadded case in the interior.
    n_pad_x_left = max(0, int(np.ceil((float(xs_fwd[0]) - (-xlim)) / delta_fwd)))
    n_pad_x_right = max(0, int(np.ceil((xlim - float(xs_fwd[-1])) / delta_fwd)))
    n_pad_z_bot = max(0, int(np.ceil((float(zs_fwd[0]) - (-zlim)) / delta_fwd)))
    n_pad_z_top = max(0, int(np.ceil((zlim - float(zs_fwd[-1])) / delta_fwd)))
    if n_pad_x_left or n_pad_x_right or n_pad_z_bot or n_pad_z_top:
        true_scene_fwd = np.pad(
            P_true_fwd,
            ((n_pad_z_bot, n_pad_z_top), (n_pad_x_left, n_pad_x_right)),
            mode='constant', constant_values=0.0,
        )
        x0_fwd_padded = float(xs_fwd[0]) - n_pad_x_left * delta_fwd
        x1_fwd_padded = float(xs_fwd[-1]) + n_pad_x_right * delta_fwd
        z0_fwd_padded = float(zs_fwd[0]) - n_pad_z_bot * delta_fwd
        z1_fwd_padded = float(zs_fwd[-1]) + n_pad_z_top * delta_fwd
        scene_extent_fwd = [x0_fwd_padded - delta_fwd / 2.0, x1_fwd_padded + delta_fwd / 2.0,
                            z0_fwd_padded - delta_fwd / 2.0, z1_fwd_padded + delta_fwd / 2.0]
    else:
        true_scene_fwd = P_true_fwd
        scene_extent_fwd = [xs_fwd[0] - delta_fwd / 2.0, xs_fwd[-1] + delta_fwd / 2.0,
                            zs_fwd[0] - delta_fwd / 2.0, zs_fwd[-1] + delta_fwd / 2.0]
    retrieved_scene = _embed_in_scene(P_hat)
    # Downsample the fine-grid true profile to the coarse grid by majority vote within each
    # coarse pixel; this gives a like-for-like comparison against the retrieved profile.
    true_scene_coarse = _embed_in_scene(P_true_local)
    diff_map = np.abs(true_scene_coarse.astype(int) - retrieved_scene.astype(int))
    pix_diff = int(diff_map.sum())
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    # Use distinct extents per panel: the true panel uses the fine grid, the retrieved panel
    # and the absolute-difference panel use the coarse grid.
    axes[0].imshow(true_scene_fwd, origin='lower', cmap='gray', extent=scene_extent_fwd, interpolation='nearest', vmin=0.0, vmax=1.0)
    axes[0].set_title(f'True full pixel scene (delta_fwd={delta_fwd:g} m)')
    axes[1].imshow(retrieved_scene, origin='lower', cmap='gray', extent=scene_extent, interpolation='nearest', vmin=0.0, vmax=1.0)
    axes[1].set_title(f'Retrieved full pixel scene (delta_x={cfg.delta_x:g} m)')
    axes[2].imshow(diff_map, origin='lower', cmap='gray', extent=scene_extent, interpolation='nearest')
    axes[2].set_title('Absolute difference (coarse grid)')
    for ax in axes:
        ax.set_xlim(-xlim, xlim)
        ax.set_ylim(-zlim, zlim)
        ax.set_aspect('equal')
        ax.set_xlabel("x' (m)")
        ax.set_ylabel("z' (m)")
    fig.suptitle(f"Target profile comparison on the full pixel scene | pixel difference = {pix_diff}")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(figdir / 'target_true_vs_retrieved.png', dpi=160)
    plt.close(fig)

    # Figure 4: retrieval cost history
    plt.figure(figsize=(6, 4))
    plt.plot(cost_hist, label='Profile cost')
    if ref_hist:
        plt.plot(np.linspace(0, len(cost_hist)-1, len(ref_hist)), ref_hist, 'o--', label='Refinement cost')
    plt.xlabel('Iteration')
    plt.ylabel('Cost')
    plt.legend()
    plt.title(f'Retrieval cost history (Zone A samples: {len(measurements)})')
    plt.tight_layout()
    plt.savefig(figdir / 'retrieval_cost.png', dpi=160)
    plt.close()

    # Figure 5: motion parameter comparison
    plot_motion_parameters(true_state, zone_b_state, zone_a_state, figdir)

    current_pixel_counts['true'] = int(true_scene_coarse.sum())
    current_pixel_counts['retrieved'] = int(retrieved_scene.sum())
    current_pixel_counts['diff'] = pix_diff
    write_summary()

    print('Figures written to', figdir)
    print('True state:', true_state)
    print('Zone B state:', zone_b_state)
    print('Zone B source:', zone_b_source)
    print('Zone B Kalman blocks used:', len(times_zone_b))
    if len(times_zone_b) > 0:
        print('Zone B time range:', (float(times_zone_b[0]), float(times_zone_b[-1])))
    if len(times_zone_a) > 0:
        print('Zone A time range:', (float(times_zone_a[0]), float(times_zone_a[-1])))
    print('Zone A state:', zone_a_state)
    print('True pixel count (coarse grid):', int(true_scene_coarse.sum()))
    print('True pixel count (fine forward grid):', int(true_scene_fwd.sum()))
    print('Retrieved pixel count:', int(retrieved_scene.sum()))
    print('Pixel difference:', pix_diff)


if __name__ == '__main__':
    main()
