from __future__ import annotations

import unittest
import numpy as np

from leofsr import (
    SimulationConfig,
    crossing_initial_state,
    satellite_position,
    simulate_zone_b_snapshot,
    simulate_zone_a_fssr,
    localize_from_los,
    target_position,
    receiver_node_centers,
    CWNAKalmanFilter,
)
from leofsr.zone_b import simulate_zone_b_snapshots, estimate_two_sources_music_2d, estimate_two_sources_music_1d
from leofsr.zone_a import retrieve_shadow_profile


class SmokeTests(unittest.TestCase):
    def test_satellite_position_finite(self):
        cfg = SimulationConfig()
        r = satellite_position(0.0, cfg)
        self.assertEqual(r.shape, (3,))
        self.assertTrue(np.all(np.isfinite(r)))

    def test_zone_b_snapshot_shape(self):
        cfg = SimulationConfig(seed=1)
        state = crossing_initial_state(cfg)
        x = simulate_zone_b_snapshot(0.0, (0, 0), state, cfg)
        self.assertEqual(x.shape, (cfg.N_x * cfg.N_y,))

    def test_zone_a_fssr_positive(self):
        cfg = SimulationConfig(seed=1)
        state = crossing_initial_state(cfg)
        y = simulate_zone_a_fssr(cfg.t_c, (0, 0), state, cfg)
        self.assertGreaterEqual(y, 0.0)

    def test_localization(self):
        cfg = SimulationConfig()
        state = crossing_initial_state(cfg)
        t = cfg.t_c
        nodes = receiver_node_centers(cfg)[:4, :3]
        rt = target_position(t, state)
        dirs = []
        for r in nodes:
            q = (r - rt)
            q /= np.linalg.norm(q)
            dirs.append(q)
        p_est, _ = localize_from_los(nodes, np.array(dirs))
        self.assertTrue(np.linalg.norm(p_est - rt) < 1e-6)

    def test_kalman(self):
        cfg = SimulationConfig()
        state = crossing_initial_state(cfg)
        z0 = target_position(0.0, state)
        z1 = target_position(cfg.dt, state)
        kf = CWNAKalmanFilter(cfg.dt, cfg.q_x, cfg.q_y, cfg.q_h)
        kf.initialize(z0, z1)
        kf.predict()
        x, P = kf.update(target_position(2*cfg.dt, state))
        self.assertEqual(x.shape, (6,))
        self.assertEqual(P.shape, (6, 6))

    def test_music_helpers(self):
        cfg = SimulationConfig(seed=2)
        state = crossing_initial_state(cfg)
        snaps = simulate_zone_b_snapshots(cfg.t_c, (0, 0), state, cfg, L=8)
        out2 = estimate_two_sources_music_2d(snaps, cfg, (0.0, 0.0))
        out1 = estimate_two_sources_music_1d(snaps, cfg, (0.0, 0.0))
        self.assertIn('scattered', out2)
        self.assertIn('scattered', out1)

    def test_profile_retrieval_shape(self):
        cfg = SimulationConfig(seed=3)
        state = crossing_initial_state(cfg)
        measurements = [(cfg.t_c, (0, 0), simulate_zone_a_fssr(cfg.t_c, (0, 0), state, cfg))]
        P = retrieve_shadow_profile(measurements, state, cfg, iterations=2)
        self.assertEqual(P.shape, (cfg.M_z_pix, cfg.M_x_pix))


if __name__ == '__main__':
    unittest.main()
