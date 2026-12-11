# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

GNN-based physics simulator for cable-driven tensegrity robots. The learned model is used for dynamics prediction, state estimation (MEKF / GTSAM-MEKF), and MPPI-based control. Associated paper: arXiv 2602.21331.

This repo is a fork of `nchen9191/cable-robot-graph-sim` (the paper's code). The state-estimation layer, the ROS bridge and the real-data-only training path are this fork's additions; prefer leaving upstream modules (`gnn_physics/`, `state_objects/`, `mujoco_physics_engine/`, ...) unchanged unless a fix requires it.

## Setup

```bash
conda create --name cable_robot_gnn python=3.10
conda activate cable_robot_gnn
pip install -r requirements.txt
```

Key dependencies: `torch`, `torch-geometric`, `mujoco`, `dm-control`, `numpy-quaternion`, `gtsam`.

## Common Commands

```bash
# Train GNN (simulation data only)
python3 train_sim_data.py

# Train GNN (real robot + simulation data mixed)
python3 train_real_data.py

# Train GNN (real data only; convert raw new_platform recordings first)
python3 scripts/convert_new_platform.py --raw <raw_traj_dir> --out <dataset_dir>
python3 train_real_data_only.py

# Evaluate: raw GNN rollout
python3 eval.py --mode raw

# Evaluate: MEKF (manual Kalman, exp-map covariance; defaults Q=1e-2, R=1e-1)
python3 eval.py --mode ekf

# Evaluate: GTSAM-MEKF (same filter, GTSAM GaussianFactorGraph backend)
python3 eval.py --mode gtsam

# Compare filter vs raw GNN in one run
python3 eval.py --mode ekf --compare_raw

# Run MPPI control on real robot
python3 mppi_run.py

# Phase 3–5 GTSAM-MEKF evaluation suite (noise sweep, NEES, gating, ablations)
python3 scripts/gtsam_refiner_eval.py --phases 3,4,5 --traj traj_6,traj_3

# Observation-noise validation (EKF vs measurement-only vs predict-only)
python3 scripts/phase4_ekf_noise_validation.py

# Run tests (model-gated tests skip unless assets exist under $TENSEGRITY_ROOT)
python3 -m pytest tests/ -q
```

## Configuration

Two config types must be kept consistent:

- **Training configs**: `nn_training/configs/*.json` — epochs, LR, batch size, data paths, `num_steps_fwd`
- **Simulator/robot configs**: `simulators/configs/*.json` — GNN architecture, robot geometry (rods/cables), physics params (gravity, dt, `num_ctrls_hist`)

Training scripts hard-code which config files to load. To switch, edit the file paths at the top of `train_sim_data.py`, `train_real_data.py` or `train_real_data_only.py`.

**Model and data paths** for eval and analysis scripts come from `utilities/paths.py`: everything sits under `$TENSEGRITY_ROOT` (default: a `tensegrity/` directory next to the repo) with `models/` and `data_sets/` inside. Never hard-code absolute personal paths; add a constant there instead.

## Architecture

### Data Flow

```
Robot state (pos, quaternion, vel per rod)
    ↓ GraphDataProcessor (gnn_physics/data_processors/graph_data_processor.py)
Graph: nodes = rod bodies, edges = cable/contact/rigid constraints
    ↓ EncodeProcessDecode GNN (gnn_physics/gnn.py)
Predicted accelerations (3 DOF per node)
    ↓ Physics integrator
Next state
```

### Module Responsibilities

- **`gnn_physics/`** — GNN architecture (`EncodeProcessDecode`) + `AccumulatedNormalizer` + `GraphDataProcessor` that converts physics states into node/edge feature tensors. The data processor is the most complex component (~1300 lines).
- **`state_objects/`** — Physics state hierarchy: `PrimitiveShape` → `RigidObject` → `CompositeBody` → `TensegrityRod`. Cables are separate (`Cable`, `ActuatedCable`). All state is quaternion-based.
- **`robots/`** — `TensegrityRobot` assembles rods and cables from config. `TensegrityRobotGNN` precomputes inverse mass/inertia for graph features.
- **`simulators/`** — `TensegrityGNNSimulator` wraps the GNN for rollout; manages control history (`ctrls_hist`) and LSTM hidden states (`node_hidden_state`).
- **`nn_training/`** — Training engines: `TensegrityGNNTrainingEngine` (sim-only) and `RealTensegrityMultiSimMultiStepMotorGNNTrainingEngine` (real+sim with curriculum scheduling).
- **`actuation/`** — `DCMotor` model (RPM-based) + `PIDController`. Actuated cables change rest length to modulate tension.
- **`mujoco_physics_engine/`** — Ground-truth MuJoCo simulator for data generation only; not used in the GNN training loop.
- **`utilities/`** — Quaternion math (`torch_quaternion.py`), inertia tensors, tensor helpers, default model/data paths (`paths.py`).

### GNN Architecture

`EncodeProcessDecode` in `gnn_physics/gnn.py`:
- **Encoder**: Separate MLPs per node type and edge type
- **Processor**: N steps of message passing (default 4), optionally shared weights
- **Decoder**: Predicts 3-DOF accelerations; separate cable decoder available
- Recurrent variants (LSTM/GRU) via `recurrent_type` config field

### State Estimation Layer (MEKF / GTSAM-MEKF)

Two parallel implementations of the same Multiplicative Extended Kalman Filter:

| File | Backend |
|------|---------|
| `ekf.py` | Manual numpy Kalman gain + Joseph-form covariance |
| `ekf_gtsam.py` | GTSAM `GaussianFactorGraph` (QR/Cholesky solver) |

Both share the same public API (`run_ekf_rollout`, `OnlineEKF`) and all helper functions. `ekf_gtsam.py` imports helpers from `ekf.py` and replaces only `_gtsam_update()`.

`ekf_gtsam.py` is the filter the live ROS bridge runs on — see **EKF → ROS bridge** below.

**State representation** (both implementations):
- Mean: 39D quat space (3 pos + 4 quat + 3 linvel + 3 angvel per rod)
- Covariance: 36D exp-map space (3 pos + 3 exp_rot + 3 linvel + 3 angvel per rod)

**Supporting modules**:
- `linearization.py` — quaternion tangent-space projections; `_save_model_ctx` / `_restore_model_ctx` for LSTM state snapshots
- `linearization_exp.py` — exp-map state conversions (`quat_state_to_exp_state`, `exp_state_to_quat_state`), `linearize_dynamics_exp` (finite-diff or autograd Jacobian), spectral radius clamping

### LSTM Cadence

`simulator.step(x, ctrls)` advances `ctrls_hist` and `node_hidden_state` as a side effect. Any code calling `step` must either save/restore the context (`_save_model_ctx` / `_restore_model_ctx`) or own the GNN cadence explicitly. This is the primary source of subtle bugs — the EKF batch rollout (`run_ekf_rollout`) saves context before the batch GNN call and re-advances LSTM exactly once per batch to match `sim.run`'s cadence.

### Robot Structure

The 3-bar tensegrity has 3 rods, each a `CompositeBody` of cylinder + two spherical endcaps + motor housings. State per rod: 3 pos + 4 quat + 3 linvel + 3 angvel = 13 values. Six actuated cables (DC motor winches) control tension; passive cables provide structural constraints.

### Multi-Step Training

Progressive curriculum: phases increase `num_steps_fwd` (e.g., 4→4→8→8→16) with decreasing learning rates. Real-data training additionally schedules `mix_ratio` (real:sim) and `target_dt`.

## Key Design Decisions

- **Quaternion representation** throughout (not Euler angles). Use `utilities/torch_quaternion.py` for all rotation operations.
- **Graph features** encode physics properties (stiffness, damping, mass) directly as edge/node attributes — the GNN is physics-aware, not purely data-driven.
- **Contact edges** (rod-to-ground) are dynamically added/removed based on current state.
- **Control history** (`num_ctrls_hist` timesteps of past controls) is concatenated to node features.
- **Exp-map covariance**: The MEKF keeps mean in quat space (no round-trip error) and covariance in 36D exp-map space (naturally full-rank; no tangent projection or ε·qqᵀ regularization needed).
- **Monkey-patching `_ekf_step`**: `scripts/gtsam_refiner_eval.py` and `scripts/phase4_ekf_noise_validation.py` replace `ekf_gtsam._ekf_step` at module level to capture per-step diagnostics. Always restore the original in a `finally` block.

## Tests

Run everything with `python3 -m pytest tests/ -q`. Almost all tests are model-free (stub simulator); the two model-gated tests in `test_ekf_unit.py` skip unless the model and `traj_6` exist under `$TENSEGRITY_ROOT`. The wire tests need `websockets` (`pip install websockets`).

| File | Covers |
|------|--------|
| `test_ekf_unit.py` | `ekf.py` helpers: exp-map retraction, `_make_pd`, predict/update covariance, innovation gate, FD velocity injection; model-gated predict-only and update-toward-truth checks |
| `test_ekf_gtsam_unit.py` | GTSAM-specific measurement handling (canonicalization, pose de-interleaving, FD velocities) |
| `test_ekf_publisher_hooks.py` | Both `ekf_gtsam` entry points call the `publisher=` sink on every frame |
| `test_sim_data_publisher*.py` | Odometry mapping, units, covariance layout, rosbridge wire frames |
| `test_stream_live_wire.py` | `scripts/stream_live.py` end to end against a stub rosbridge |

### EKF → ROS bridge

`sim_data_publisher.py` streams the filter to ROS over rosbridge (`roslibpy`, no rospy/catkin needed). Both EKF entry points in `ekf_gtsam.py` take an optional `publisher=` sink, called once per frame.

| Sink | Topic | Message |
|------|-------|---------|
| `RodStatePublisher` | `/tensegrity/rod_<i>/odom` | `nav_msgs/Odometry` (pose + twist + per-rod 6x6 covariance) |
| `MatrixStreamPublisher(source="covariance")` | `/tensegrity/ekf/covariance` | `std_msgs/Float64MultiArray` |
| `MatrixStreamPublisher(source="jacobian")` | `/tensegrity/ekf/jacobian` | `std_msgs/Float64MultiArray` |

The matrix channels carry the filter's own 36x36 exp-map matrices (`P_exp`, `F_exp`) **as-is** — already the minimal, full-rank joint tangent form a factor graph consumes, with cross-rod blocks intact. Per-rod order is `[x y z rot_x rot_y rot_z vx vy vz wx wy wz]`, so the covariance and Jacobian share one coordinate system. `Odometry` has no raw-matrix field, hence the stock `Float64MultiArray` side-channel rather than a custom message.

Entry points: `run_all.sh` (drives the whole pipeline end to end, `--stream` for a live Foxglove view), `scripts/e2e_check.py` (one-command verification), `scripts/stream_live.py --best` (stream the trained model + trajectory; also publishes `/tf` and per-rod `nav_msgs/Path` trails). Setup and verification guides: `docs/ros_bridge_setup.md`, `docs/ros_bridge_testing.md`.

## Branches

`main` is the only long-lived branch. It carries the GTSAM-MEKF filter (`ekf_gtsam.py`), the EKF→ROS bridge, and the manual MEKF (`ekf.py`) that supplies the shared helpers. Work on short-lived topic branches, merge them into `main`, and delete them once merged.

The pre-merge manual-MEKF line is preserved as the tag `archive/mekf`. It holds eval scripts and Jacobian diagnostics that were never ported (`mekf_refiner_eval.py`, `mekf_noise_sweep.py`, `test_jacobian_ekf.py`, ...). Read from it with `git show archive/mekf:<path>`; don't build on it.
