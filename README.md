# CableRobotGraphSim

Code for the paper
[CableRobotGraphSim: A Graph Neural Network for Modeling Partially Observable
Cable-Driven Robot Dynamics](https://arxiv.org/abs/2602.21331).

This fork of [nchen9191/cable-robot-graph-sim](https://github.com/nchen9191/cable-robot-graph-sim)
adds state estimation on top of the learned dynamics model:

- **GTSAM-MEKF** (`ekf_gtsam.py`): a multiplicative EKF that uses the GNN as
  its process model. The mean stays in quaternion form; the covariance lives in
  the 36-D exp-map tangent space. `ekf.py` holds the shared helpers and a
  manual-Kalman reference implementation of the same filter.
- **EKF → ROS bridge** (`sim_data_publisher.py`): streams per-rod
  `nav_msgs/Odometry` plus the full covariance and Jacobian to ROS Noetic over
  rosbridge. See [docs/ros_bridge_setup.md](docs/ros_bridge_setup.md).
- **Real-data training** (`train_real_data_only.py`,
  `scripts/convert_new_platform.py`).

## Install

```bash
conda create --name cable_robot_gnn python=3.10
conda activate cable_robot_gnn
pip install -r requirements.txt
```

On Windows, install GTSAM from conda-forge (`conda install -c conda-forge gtsam`).

## Data layout

Models and datasets live outside the repo, by default in a `tensegrity/`
directory next to it:

```
tensegrity/
  models/best_rollout_model.pt
  data_sets/3bar_new_platform_high_friction/dataset_0/traj_*/
```

To keep them elsewhere, point `TENSEGRITY_ROOT` at that directory.
`utilities/paths.py` defines every default path.

```bash
export TENSEGRITY_ROOT=/path/to/tensegrity
```

## Train

```bash
python3 train_sim_data.py         # simulation data only
python3 train_real_data.py        # real + simulation data mixed
python3 train_real_data_only.py   # real data only (convert raw recordings first
                                  # with scripts/convert_new_platform.py)
```

## Evaluate

```bash
python3 eval.py --mode raw                 # open-loop GNN rollout
python3 eval.py --mode gtsam               # GTSAM-MEKF
python3 eval.py --mode ekf --compare_raw   # manual MEKF, compared against raw GNN
```

## Stream the filter to ROS

```bash
./run_all.sh --stream   # tests -> rosbridge container -> live stream for Foxglove
```

Setup, configuration and units: [docs/ros_bridge_setup.md](docs/ros_bridge_setup.md).
Verification steps: [docs/ros_bridge_testing.md](docs/ros_bridge_testing.md).

## Tests

```bash
pip install pytest websockets
python3 -m pytest tests/ -q
```

Tests that need a trained model and dataset are skipped when those aren't
under `TENSEGRITY_ROOT`.

## Config files

1. `nn_training/configs/*`: training parameters (epochs, learning rate, data paths)
2. `simulators/configs/*`: robot geometry, physics parameters and GNN architecture

## Citation

If this work was useful for your research, please cite:

```bibtex
@article{chen2026cablerobotgraphsim,
  title   = {CableRobotGraphSim: A Graph Neural Network for
             Modeling Partially Observable Cable-Driven
             Robot Dynamics},
  author  = {Chen, Nelson and Johnson III, William R. and
             Kramer-Bottiglio, Rebecca and Bekris, Kostas and
             Aanjaneya, Mridul},
  journal = {arXiv preprint arXiv:2602.21331},
  year    = {2026}
}
```
