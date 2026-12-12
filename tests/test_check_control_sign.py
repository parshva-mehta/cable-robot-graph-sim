"""Self-test of scripts/check_control_sign.py on SYNTHETIC trajectories.

These are not real-robot data. They only check that the script reports the sign and the
mapping it was built to detect: a correct sign, a flipped sign, and a swapped sensor.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import check_control_sign as ccs  # noqa: E402

ROD_LEN_REAL = 0.36


def _make_raw(tmp, name, sign=1, swap=None, n=300, seed=0, bang_bang=True):
    """Write a fake raw new_platform trajectory. Endcaps wander smoothly; each motor's
    'speed' is set from the sign of the shortening rate of its sim cable, times `sign`."""
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.uniform(0.1, 0.2, n))          # ~7 Hz, irregular
    base = rng.normal(0, 0.15, (6, 3))
    # smooth random motion, real metres
    walk = np.cumsum(rng.normal(0, 0.004, (n, 6, 3)), axis=0)
    ec = base[None] + walk
    scale = ccs.SIM_ROD_LEN / ROD_LEN_REAL
    d = np.stack([ccs.pair_dist(ec, p) for p in ccs.SENSOR_PAIRS], axis=1)   # real metres
    rate = np.vstack([np.diff(d[:, :6], axis=0) / np.diff(t)[:, None], np.zeros((1, 6))])
    if bang_bang:
        speed = np.where(np.abs(rate) > 1e-3, -np.sign(rate) * 70.0, 0.0)
    else:
        speed = np.clip(-rate / 0.07 * 70.0, -70, 70)
    speed *= sign
    sens = d.copy()
    if swap is not None:
        a, b = swap
        sens[:, [a, b]] = sens[:, [b, a]]

    root = Path(tmp) / name
    (root / "data").mkdir(parents=True)
    (root / "poses-proposed").mkdir()
    json.dump({"rod_length": ROD_LEN_REAL, "cam_extr": np.eye(4).tolist()}, open(root / "config.json", "w"))
    for i in range(6):
        np.save(root / "poses-proposed" / f"{i}_pos.npy", ec[:, i])
    for c in ("red", "green", "blue"):
        np.save(root / "poses-proposed" / f"{c}.npy", np.tile(np.eye(4), (n, 1, 1)))
    for k in range(n):
        fr = {"header": {"secs": float(t[k])},
              "motors": {str(j): {"speed": float(speed[k, j]), "position": float(k)} for j in range(6)},
              "sensors": {str(j): {"length": float(sens[k, j] * 1000.0)} for j in range(9)}}
        json.dump(fr, open(root / "data" / f"{k:04d}.json", "w"))
    return root


def _verdicts(dirs):
    res = [ccs.analyse(ccs.load_raw(d)) for d in dirs]
    return res, [v["verdict"] for v in ccs.verdict(res)]


def test_sim_gain_value():
    assert ccs.SIM_GAIN == pytest.approx(-0.5644, abs=1e-3)


@pytest.mark.parametrize("bang_bang", [True, False])
def test_correct_sign(tmp_path, bang_bang):
    dirs = [_make_raw(tmp_path, f"t{s}", sign=1, seed=s, bang_bang=bang_bang) for s in range(2)]
    res, v = _verdicts(dirs)
    assert v == ["matches sim"] * 6
    for m in res[0]["motors"]:
        assert m["best_pair"] == m["sim_pair"]
        assert m["r_sensor"] < -0.5 and m["r_endcap"] < -0.5


def test_flipped_sign(tmp_path):
    dirs = [_make_raw(tmp_path, f"t{s}", sign=-1, seed=s) for s in range(2)]
    _, v = _verdicts(dirs)
    assert v == ["flipped"] * 6


def test_sign_that_differs_between_trajectories(tmp_path):
    a = _make_raw(tmp_path, "good", sign=1, seed=1)
    b = _make_raw(tmp_path, "bad", sign=-1, seed=2)
    _, v = _verdicts([a, b])
    assert all(x == "sign differs by trajectory; flipped in bad" for x in v)


def test_swapped_sensor_is_reported(tmp_path):
    d = _make_raw(tmp_path, "t0", sign=1, swap=(0, 3))
    res, v = _verdicts([d])
    assert v[0].startswith("remapped") and v[3].startswith("remapped")
    assert res[0]["motors"][0]["best_pair"] == list(ccs.SIM_PAIRS[3])
    assert all(x == "matches sim" for i, x in enumerate(v) if i not in (0, 3))


def test_converted_input_gives_same_verdict(tmp_path):
    from scripts import convert_new_platform as conv
    raw = _make_raw(tmp_path / "raw", "t0", sign=-1, seed=3)
    segs = conv.convert(str(raw), str(tmp_path / "out"), gap_split=5.0, min_frames=20)
    res = [ccs.analyse(ccs.load_converted(p)) for p, _ in segs]
    assert [v["verdict"] for v in ccs.verdict(res)] == ["flipped"] * 6
