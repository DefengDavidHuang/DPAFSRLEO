from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from leofsr import (
    SimulationConfig,
    crossing_initial_state,
    receiver_node_centers,
    target_position,
    simulate_zone_b_snapshot,
    simulate_zone_a_fssr,
    localize_from_los,
    CWNAKalmanFilter,
)
from leofsr.geometry import unit_vectors_from_satellite
from leofsr.zone_b import simulate_zone_b_snapshots, estimate_two_sources_music_2d, estimate_two_sources_music_1d
from leofsr.zone_a import retrieve_shadow_profile, refine_motion_parameters


def main() -> None:
    cfg = SimulationConfig()
    state = crossing_initial_state(cfg, exact=False)
    print('Target initial state:', state)

    t = cfg.t_c
    nodes = receiver_node_centers(cfg)
    center_nodes = nodes[:4, :3]
    qdirs = []
    for row in nodes[:4]:
        rnode = row[:3]
        rt = target_position(t, state)
        q = (rnode - rt)
        q /= np.linalg.norm(q)
        qdirs.append(q)
    qdirs = np.array(qdirs)

    p_est, A = localize_from_los(center_nodes, qdirs)
    print('LOS localization estimate:', p_est)
    print('True target position:', target_position(t, state))
    print('Normal matrix cond:', np.linalg.cond(A))

    snap = simulate_zone_b_snapshot(t, (0, 0), state, cfg)
    print('Zone-B snapshot shape:', snap.shape, 'mean abs=', np.mean(np.abs(snap)))

    snaps = simulate_zone_b_snapshots(t, (0, 0), state, cfg)
    yhat, _ = unit_vectors_from_satellite(t, cfg)
    mus2 = estimate_two_sources_music_2d(snaps, cfg, (float(yhat[0]), float(yhat[1])))
    mus1 = estimate_two_sources_music_1d(snaps, cfg, (float(yhat[0]), float(yhat[1])))
    print('2D MUSIC direct/scattered:', mus2['direct'], mus2['scattered'])
    print('1D MUSIC direct/scattered:', mus1['direct'], mus1['scattered'])

    meas = []
    for node_index in [(0, 0), (1, 1), (2, 2)]:
        meas.append((t, node_index, simulate_zone_a_fssr(t, node_index, state, cfg)))
    P_hat = retrieve_shadow_profile(meas, state, cfg, iterations=5)
    print('Retrieved shadow sum:', float(P_hat.sum()))
    refined = refine_motion_parameters(meas, state, cfg, steps=1)
    print('Refined state:', refined)

    fssr = simulate_zone_a_fssr(t, (0, 0), state, cfg)
    print('Zone-A FSSR sample:', fssr)

    kf = CWNAKalmanFilter(cfg.dt, cfg.q_x, cfg.q_y, cfg.q_h, r_var=10.0)
    z0 = target_position(0.0, state)
    z1 = target_position(cfg.dt, state)
    kf.initialize(z0, z1)
    kf.predict()
    x, P = kf.update(target_position(2 * cfg.dt, state))
    print('KF state after one update:', x)
    print('KF covariance trace:', np.trace(P))


if __name__ == '__main__':
    main()
