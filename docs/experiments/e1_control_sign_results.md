# E1 results: control sign and actuation check

Plan: `docs/experiments/sim_to_real_transfer.md`, experiment E1. Run 2026-12-12 from a cloud session.

## Verdict: inconclusive, blocked on data

The real recordings are not reachable from the cloud session, so the sign itself is not checked yet.
The code side is checked: the sim convention is known, the converter and training engine agree with
each other on the cable order, and the check script is written and tested. One command on a machine
with the data gives the answer (see "Run it locally").

## Attempt log

| # | What | Result |
|---|------|--------|
| 1 | Look for real trajectories in the repo, its git history (156 commits, all branches) and docs | None. Data lives under `$TENSEGRITY_ROOT`, outside the repo. No download links documented. |
| 2 | Look in Google Drive | Only 2024 R2S2R recordings from the old platform (`R2S2Rrolling_*`, already converted). No `new_platform_data`, no `config.json` with `cam_extr`. Wrong robot for this check. |
| 3 | Look in past sessions | July notes confirm only 2 of ~35 raw trajectories were unzipped, on the local machine. Nothing uploaded. |
| 4 | Read the sim actuation code (no data needed) | Convention established, see below. |
| 5 | Write `scripts/check_control_sign.py` and self-test it on synthetic trajectories (`tests/test_check_control_sign.py`) | First version reported "inconclusive" when the sign was strong in every recording but flipped between two of them. Changed the verdict to call that case out by name ("sign differs by trajectory; flipped in X"), since the July notes say 2026-06-17 is bang-bang and 2026-04-20 is smooth. 7/7 tests pass: correct sign, flipped sign, per-trajectory flip, swapped sensor, bang-bang and smooth control, raw and converted input. The synthetic data only tests the script; it says nothing about the robot. |

## What the code shows

1. **Sim convention: positive control shortens the cable.** `ActuatedCable.update_rest_length` sets
   `rest <- rest - dl` with `dl = omega * winch_r * dt` and `omega = motor_speed * max_omega * control`
   (`state_objects/cables.py`, `actuation/dc_motor.py`). All three factors are positive
   (0.7, 23.04 rad/s, 0.035). At control = +1 the rest length falls 0.564 sim units/s.
   So on real data we expect `corr(control_j, d/dt length_j) < 0`.
2. **Cable order is consistent in code.** The converter maps motor j and sensor j to sim cable j. The
   training engine's `sensor_lens` filter assumes sensor j spans endcaps
   (3,5),(1,3),(1,5),(0,2),(0,4),(2,4),(2,5),(0,3),(1,4); the first six are exactly the endpoints of
   sim cables 0..5 in `3_bar_gnn_sim_config.json`. Whether the real sensor j sits on that cable is a
   data question; the script reports the endcap pair each sensor actually tracks.
3. **`rest_lengths` is the measured cable length, not the motor's rest length.** The converter copies
   `sensors[j].length` into both `rest_lengths` and `sensor_lens`. With sim stiffness 1e5 the stretch is
   small, so this is a fair approximation, but the sim clamps rest length to [0.4, 2.5] sim units.
   The script reports the fraction of frames outside that range.
4. **`real_transfer_retest.py` seeds the motor with raw device speed.** It sets
   `motor_state.omega_t = motor_speeds[k]` (raw, up to 70) where the sim expects rad/s (at most 16.1),
   and it ignores `--control-sign`. This only affects the first substep of each window (about
   0.009 sim units of extra cable motion), but it is a second place where the sign enters. Suggested fix
   before E2: `omega_t = 0.7 * max_omega * controls[k]`.
5. **`max_speed` defaults to 70** when `config.json` lacks it (it does in the two recordings checked in
   July), and only `motors.speed` is used as the control. The script also correlates every other
   numeric motor field (e.g. `position`, `target`) with cable motion, to show which one drives the cable.

## What it means for E2 and E3

- **Don't run E2 or E3 until this passes.** Both drive the GNN with `controls`, so a wrong sign makes
  their numbers uninterpretable in the same way as the earlier real-data results.
- **If every motor is flipped:** reconvert with `--control-sign -1` and rerun
  `scripts/real_transfer_retest.py` before E2. That retest alone may move the GNN/frozen ratio.
- **If only some motors or some trajectories are flipped, or a sensor is remapped:** the converter only
  has a global sign flag. It needs a per-motor sign and permutation (or a per-trajectory override)
  first.
- **If the sign matches:** E2 goes ahead as planned. The script's `gain` column (measured cable speed per
  unit control, sim units/s in real seconds) also feeds E2: the sim's -0.564 corresponds to 6.9 cm/s
  on the real robot without a time rescale and 19.7 cm/s with the Froude rescale of 2.86, so the real
  motors' speed is a second, independent estimate of the right time scale.

## Run it locally

```bash
git fetch && git checkout experiment/sim-to-real-transfer
export TENSEGRITY_ROOT=/path/to/tensegrity        # if not the default ../tensegrity

# Preferred: raw unzipped recordings (each dir has config.json, data/, poses-proposed/)
python scripts/check_control_sign.py \
  --raw "/path/to/new_platform_data/*/" \
  --out docs/experiments/e1_control_sign_output.json

# Or the already-converted segments
python scripts/check_control_sign.py \
  --converted "$TENSEGRITY_ROOT/data_sets/new_platform_processed/dataset_0/real_*/"

# Self-test of the script (synthetic data, no robot data needed)
python -m pytest tests/test_check_control_sign.py -q
```

Success, as in the plan: every motor reads "matches sim" with |r| > 0.5 across trajectories, and every
sensor's `best_pair` equals its `sim_pair`.
