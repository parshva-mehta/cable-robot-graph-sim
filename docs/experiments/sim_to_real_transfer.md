# Experiment plan: sim-to-real transfer of the GNN process model

Written 2026-12-12 against `main` @ `23b0104`. Planning only: nothing below has been run yet.

## Where things stand

- **Sim:** fixed. With `dataset_idx=0` and the swing-only rotation metric, the raw GNN reaches COM MSE 0.102 m² over the full horizon (commit `03d1fc2`), and the GTSAM-MEKF beats the raw GNN.
- **Real:** broken. On `real_2026-06-17_11-42-54` the sim checkpoint is 4.3x / 6.2x / 5.4x worse than a "robot frozen" baseline at 1 / 5 / 20 frames, at every `dataset_idx` (commit `d3ac1b3`, `scripts/real_transfer_retest.py`). Absolute error is ~1.7-2 m at 20 frames.
- **Working explanation so far:** an ~8.19x scale gap and ~7 Hz irregular real frames. Neither has been isolated by an experiment yet. That is the main gap this plan closes.
- **Never committed:** the `dataset_idx_dropout 0.5` / `null_dataset_idx 9` sim retrain. Not on any branch.
- **Unknown:** whether `train_real_data_only.py` was ever run, and on what. Its config trains from scratch (`load_sim: false`) on 2 real trajectories and validates on 1 segment. Only 2 of ~35 raw `new_platform_data` trajectories had been unzipped as of July.

## Facts in the code that shape the plan

1. **Time is not rescaled.** `scripts/convert_new_platform.py` multiplies lengths by 8.19 but keeps real seconds. The sim robot uses g = 9.81 m/s² at 8.19x size, so under gravity (Froude) similarity, sim time should be real time x sqrt(8.19) ≈ 2.86. As converted, the real robot moves ~2.86x too fast for the sim's physics, and its accelerations are 8.19x too large relative to gravity.
2. **Control sign is unverified** (converter docstring). `controls = motors.speed / max_speed` with a global `--control-sign` flag that nobody has checked.
3. **Real data shares the sim dataset slot.** `_enum_dataset` reads the index from the parent folder name. Converted real data lives in `new_platform_processed/dataset_0/`, so it trains as `dataset_idx=0`, the same one-hot slot as sim `3bar_new_platform_high_friction/dataset_0`. Upstream put real data in `dataset_9` (`3_bar_real_train_config.json`) and mixed it with system-identified MuJoCo runs (`mjc_6d_new_platform_real_dl_v1`).
4. **The paper's own recipe was never tried here.** Upstream `train_real_data.py` warm-starts from a sim model (`load_sim=True` after run 1) and keeps 90-95% sim in the mix. Our real-only path does neither.

## Before any experiment

- **P1. Ask Nelson** whether the paper's real-data checkpoint or the `mjc_6d_new_platform_real_dl_v1` dataset exists. Either one gives a known-good reference that every experiment below can be compared against, and it may already answer E2.
- **P2. Convert all raw trajectories**, not just 2. Hold out whole trajectories (not segments of the same run) for every evaluation below. Record per-trajectory frame rate, gap count and control regime in a small table in `docs/experiments/`.

## Experiments, in order of expected information per hour

### E1. Control sign and actuation check (model-free, ~1 hour)

- **Hypothesis:** the control sign or motor-to-cable mapping is wrong for some or all of the 6 actuated cables. If so, every real-data number so far is invalid.
- **Run:** new `scripts/check_control_sign.py`. Per trajectory and per motor j, correlate `extra[k].controls[j]` with the finite difference of `extra[k].rest_lengths[j]`, and with the change in the matching endcap-pair distance from `processed[k].end_pts` (cable `end_pts` in `simulators/configs/3_bar_gnn_sim_config.json`). Also check `sensor_lens` against endcap distances.
- **Metrics:** sign and Pearson r per motor per trajectory; fraction of frames where the training engine's `sensor_lens` filter drops data.
- **Success:** all 6 motors show the same sign as the sim convention with |r| > 0.5 across trajectories. If any motor is flipped or unmapped, fix the converter (per-motor sign/permutation) before E2.

### E2. Froude time rescaling (no training, ~half a day)

- **Hypothesis:** most of the transfer gap is the missing time rescale (fact 1), not a learned-physics gap.
- **Step 1, model-free:** compare rolling speed (COM displacement per second, sim units) of real trajectories vs sim `traj_*` under similar control patterns. A ratio near 2.86 supports the hypothesis before any model runs.
- **Step 2:** add `--time-scale` to `convert_new_platform.py` (multiply timestamps; velocities divide by it automatically since they are finite-differenced). Convert into a new folder and run
  `python scripts/real_transfer_retest.py --traj <held-out> --idxs 0` for time scales {1.0, 2.0, 2.86, 4.0}.
  `real_transfer_retest.py` derives substeps from frame dt, so ~7 Hz becomes ~2.5 Hz of sim time (≈40 substeps per frame); note it.
- **Metrics:** GNN / frozen ratio at 1, 5, 20 frames; absolute COM error at 20 frames.
- **Success:** ratio falls monotonically toward 2.86 and reaches < 1.5 at 5 frames. If the curve is flat, rule time scale out and put the weight on E3.

### E3. Warm-start and data-slot fine-tuning (training, 1-2 days of GPU)

- **Hypothesis:** real-only training from scratch on 2 trajectories cannot learn the dynamics; warm-starting from the sim checkpoint with real data in its own dataset slot can.
- **Arms** (all on the best time scale from E2, same held-out trajectories):
  - A: current `train_real_data_only.py` as is (scratch, real data in slot 0).
  - B: `load_sim: true` with `load_sim_path` = sim checkpoint, real data moved to a `dataset_9/` folder.
  - C: B plus sim mix (`mix_ratio` 0.9, as upstream). Needs sim trajectories named so `_get_dataset` treats them as sim (no `real` in the name).
- **Smoke first:** run only the first curriculum phase (`target_dt=0.04`, ~50 epochs) per arm before committing to the full schedule.
- **Metrics:** `real_transfer_retest.py` ratio at 1/5/20 frames on held-out real trajectories; per-step COM RMS; sim regression on `traj_6` via `python eval.py --mode raw --dataset_idx 0` (arm C must not lose the sim result).
- **Success:** ratio < 1 at 5 frames on held-out trajectories, with sim COM MSE within 2x of 0.102 m² for arm C.

### E4. Isolate the 7 Hz rate gap in sim (no training, ~half a day)

- **Hypothesis:** sparse measurements plus zero-order-hold controls are a secondary effect, not the main failure.
- **Run:** on sim `traj_0,traj_5,traj_6`, (a) replace controls with a ZOH sampled every 14 steps and roll the raw GNN; (b) run the GTSAM-MEKF with a measurement every 14 steps. (b) can reuse `phase5_missing_measurements` in `scripts/gtsam_refiner_eval.py` with a fixed stride instead of random dropout.
- **Metrics:** COM MSE and swing error vs the full-rate baseline.
- **Success (for the hypothesis):** ZOH controls cost < 2x error and the 7 Hz filter still beats the raw GNN. If not, real data needs interpolated controls or IMU updates between frames, and that moves up the list.

### E5. Does the filter help on real data? (no training, after E3)

- **Hypothesis:** once some process model beats the frozen baseline, the GTSAM-MEKF improves on measurement-only on real data.
- **Run:** `ekf_gtsam.run_ekf_rollout` on held-out real trajectories with process models {best E3 model, constant velocity, frozen}. Use `scripts/phase4_ekf_noise_validation.py` scoring (swing metric, convergence window).
- **Metrics:** one-frame-ahead predicted pose error, NEES/dim, innovation gate rejection rate.
- **Success:** the GNN filter beats both the constant-velocity filter and raw measurements on one-step-ahead error, with NEES/dim in [0.05, 20].
- **Follow-up if it fails between frames:** add the unused IMU as a measurement.

### E6. Housekeeping (cheap, low information for transfer)

- Port the joint Q x R grid from `scripts/mekf_noise_sweep.py` (MEKF branch, see below) to `ekf_gtsam` and rerun on sim. Main only has the 1-D sweeps.
- Retrain the sim model with `dataset_idx_dropout 0.5`, `null_dataset_idx 9`. Worth it only if E3 arm B/C uses slot 9 and starts badly.

## Merge check (main @ 23b0104)

- **Clean:** `claude/dreamy-cori-0oi9b2`'s per-rod Path trails are on main as `6c81791` (same diff). `claude/hopeful-dijkstra-hstl9x` and `claude/serene-tesla-ieoimp` have no commits main lacks. The MEKF branch's pose-comparison eval, `convert_new_platform.py`, the real-only training pipeline and the MEKF helper tests are on main. What is left on GSTAM, `list`, `real_world_sim` and the two old branches is `.DS_Store`, `__pycache__`, `.claude/settings.local.json` and the removed `ekf_alt.py`.
- **Not carried over, only partly replaced:** `scripts/mekf_noise_sweep.py`. Main has `phase3_noise_sweep` (R tied to the injected noise) and `phase3_R_sweep` (Q fixed at 1e-6), but not the decoupled 2-D Q x R grid with the true sensor noise held fixed. Also only on MEKF: `jacobian_prediction_eval.py`, `plot_jacobian_fd_convergence.py`, `validate_mekf_option_A.py`, `tests/test_jacobian_ekf.py`, `tests/phase0_jacobian_diagnostic.py`.
- **Tag missing:** `CLAUDE.md` says the pre-merge MEKF line is kept as tag `archive/mekf`, but no tags exist on GitHub. If it only exists locally, push it (`git push origin archive/mekf`) before deleting the MEKF branch, or those files are lost.
