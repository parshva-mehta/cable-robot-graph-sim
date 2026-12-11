"""Default locations of trained models and datasets.

Models and data live outside the repo under one root, laid out as in the README:

    $TENSEGRITY_ROOT/
        models/best_rollout_model.pt
        data_sets/3bar_new_platform_high_friction/dataset_0/traj_*/   (sim)
        data_sets/new_platform_processed/dataset_0/...                (real)

The root defaults to a ``tensegrity/`` directory next to this repository (the
layout ``nn_training/configs/3_bar_sim_train_config.json`` assumes). Point it
anywhere else, e.g. a synced cloud folder, with the environment variable:

    export TENSEGRITY_ROOT="$HOME/path/to/tensegrity"

Every path here is only a default: scripts still accept explicit CLI overrides.
This module imports nothing heavy, so lightweight tools can use it without
pulling in torch.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

TENSEGRITY_ROOT = Path(
    os.environ.get("TENSEGRITY_ROOT", REPO_ROOT.parent / "tensegrity")
).expanduser()

MODELS_DIR = TENSEGRITY_ROOT / "models"
DATA_SETS_DIR = TENSEGRITY_ROOT / "data_sets"

DEFAULT_MODEL = MODELS_DIR / "best_rollout_model.pt"

# Simulated training data and the trajectory used for headline evals.
SIM_DATASET = DATA_SETS_DIR / "3bar_new_platform_high_friction" / "dataset_0"
DEFAULT_TRAJ = SIM_DATASET / "traj_6"

# Real-robot data converted by scripts/convert_new_platform.py.
REAL_DATASET = DATA_SETS_DIR / "new_platform_processed" / "dataset_0"
