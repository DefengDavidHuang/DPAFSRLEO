# DPAFSRLEO

Simulation code accompanying the conference paper

> D. Huang, "Distributed Phased Array Forward Scatter Radar with
> Opportunistic Signals from LEO Satellites."

The code reproduces the numerical results of Section V of the paper, including:

- Per-element URA snapshot generation in Zone B (far from the
  satellite-to-receiver link), with direct-path cancellation and
  separable 1D MUSIC on axis-marginalised covariances.
- Closed-form multi-node DoA triangulation followed by a
  continuous-white-noise-acceleration (CWNA) Kalman filter that produces
  the Zone-B motion-parameter handoff.
- Pixelwise forward scatter shadow ratio (FSSR) simulation in Zone A
  (near the link) using the Fresnel--Kirchhoff diffraction model with
  Babinet's principle.
- Algorithm 2: monotone FISTA with Chambolle TV proximal map and
  adaptive restart for shadow-profile retrieval.
- Algorithm 3: centroid-first alternating refinement of the shadow
  profile and motion parameters.

## Repository layout

| Path                          | Contents                                                      |
| ----------------------------- | ------------------------------------------------------------- |
| `leofsr/`                     | Python simulation package                                     |
| `leofsr/config.py`            | `SimulationConfig`, `TargetState` dataclasses                 |
| `leofsr/geometry.py`          | satellite/orbit, ground-network and rotational-frame geometry |
| `leofsr/scattering.py`        | bistatic forward-scatter amplitude / RCS                      |
| `leofsr/tracking.py`          | LOS triangulation and CWNA Kalman filter                      |
| `leofsr/zone_b.py`            | URA snapshot simulation, direct-path cancel, 1D/2D MUSIC      |
| `leofsr/zone_a.py`            | FSSR forward model, Algorithm 2, Algorithm 3                  |
| `scripts/run_main.py`         | end-to-end driver, generates all paper figures                |
| `scripts/run_demo.py`         | minimal demo (small grid, fast)                               |
| `tests/test_smoke.py`         | smoke tests                                                   |

## Requirements

- Python 3.10+
- `numpy`
- `scipy`
- `matplotlib`

```bash
python3 -m pip install numpy scipy matplotlib
```

## Running the simulation

End-to-end run that reproduces the paper figures:

```bash
python3 scripts/run_main.py --figdir figures
```

This writes the following PNGs into `figures/`:

- `target_true_vs_retrieved.png` — Fig. 2: true silhouette vs final
  retrieved profile.
- `fssr_all_nodes_vs_time.png` — Fig. 3: FSSR time series at all
  $K^2 = 36$ nodes of the $6 \times 6$ network.
- `zone_a_profile_by_algorithm3_iteration.png` — Fig. 4: retrieved
  shadow profile at outer iterations 1, 2, 9, and 10 of Algorithm 3.

Lightweight demo:

```bash
python3 scripts/run_demo.py
```

Tests:

```bash
python3 -m unittest discover -s tests -p 'test_*.py'
```

## Default parameters

The default `SimulationConfig` matches Table I of the paper:

- LEO orbit: $h_\mathrm{Sat} = 550$ km, $T_\mathrm{Sat} = 5739$ s,
  carrier $f_c = 30$ GHz, satellite elevation $\theta_0 = 90^\circ$
  (zenith).
- Ground network: $K = 6$ ($K \times K = 36$ nodes), URA per node
  $N_X = N_Y = 30$ with intra-node spacing $\lambda/2$ and inter-node
  spacing $\sqrt{\lambda H_0}$.
- Target: simplified small-plane silhouette at altitude
  $H_0 = 500$ m flying at $V_X = 40$ m/s.
- Per-element SNR: 0 dB.

Use `python3 scripts/run_main.py --help` for the full list of CLI flags
that override individual configuration entries.

## Citation

If you use this code, please cite the conference paper above.

## License

This code is released under the MIT License; see `LICENSE`.
