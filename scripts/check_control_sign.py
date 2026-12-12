"""E1: check the real robot's control sign and motor-to-cable mapping against the sim.

Model-free. Needs only numpy. Works on either input:

  --raw  <new_platform_data trajectory dir>   (config.json, data/NNNN.json, poses-proposed/)
  --converted <segment dir from convert_new_platform.py>   (processed_data.json, extra_state_data.json)

Both flags take several dirs (shell globs are fine). Raw input is preferred because it
also lets us look at every numeric motor field, not just ``speed``.

Sim convention (read from code, see docs/experiments/e1_control_sign_results.md):
    state_objects/cables.py   ActuatedCable.update_rest_length: rest <- rest - dl
    actuation/dc_motor.py     dl = omega * winch_r * dt, omega = motor_speed * max_omega * control
    with motor_speed = 0.7, max_omega = 220 rpm = 23.04 rad/s, winch_r = 0.035 (all > 0)
=> control > 0 SHORTENS the cable. At control = +1 the rest length falls by
   0.7 * 23.04 * 0.035 = 0.564 sim units per second.
So on real data we expect corr(control_j, d/dt length_j) < 0 for every motor j.

Sim cable j joins endcaps SIM_PAIRS[j] (3_bar_gnn_sim_config.json, sites s_k = endcap k),
the same order nn_training/real_tensegrity_gnn_training_engine.py uses for sensor_lens.

What it reports, per trajectory and per motor j:
  r_sensor   Pearson r between control_j(k) and the rate of change of sensor length j over
             [k, k+1]. Negative = matches sim.
  r_endcap   Same, with the distance between the endcaps of sim cable j instead of the
             sensor (independent of the sensor; tests the mapping as well as the sign).
  best_pair  Endcap pair whose distance tracks sensor j best (by length correlation).
             Should equal SIM_PAIRS[j].
  gain       Least-squares slope of d/dt length vs control in sim units / s (sim: -0.564).
plus the fraction of frames the training engine's sensor_lens filter would drop and the
fraction of rest lengths outside the sim clamp [0.4, 2.5].

Usage:
  python scripts/check_control_sign.py --raw "$TENSEGRITY_ROOT/new_platform_data/*/" \
      --out docs/experiments/e1_control_sign_output.json
"""
import argparse
import glob
import itertools
import json
from pathlib import Path

import numpy as np

SIM_ROD_LEN = 2.95
SIM_GAIN = -0.7 * (220 * 2 * np.pi / 60.0) * 0.035   # d(rest length)/dt at control=+1, sim units/s
SIM_PAIRS = [(3, 5), (1, 3), (1, 5), (0, 2), (0, 4), (2, 4)]                  # actuated cables 0..5
SENSOR_PAIRS = SIM_PAIRS + [(2, 5), (0, 3), (1, 4)]                          # engine's 9 sensor_lens
ROD_PAIRS = {(0, 1), (2, 3), (4, 5)}
ALL_PAIRS = [p for p in itertools.combinations(range(6), 2) if p not in ROD_PAIRS]
REST_CLAMP = (0.4, 2.5)
FILTER_THRESHOLD = 0.5
MIN_ACTIVE = 0.05        # |control| below this counts as "motor idle"


# --------------------------------------------------------------------------- loading

def load_raw(traj_dir):
    """Return dict(t, ctrl, motor_fields, sensor_len, endcaps, name) in sim units."""
    d = Path(traj_dir)
    cfg = json.load(open(d / "config.json"))
    files = sorted(glob.glob(str(d / "data" / "*.json")))
    frames = [json.load(open(f)) for f in files]
    ec = np.stack([np.load(d / "poses-proposed" / f"{i}_pos.npy") for i in range(6)], axis=1)
    n = min(len(frames), ec.shape[0])
    frames, ec = frames[:n], ec[:n]
    scale = SIM_ROD_LEN / cfg["rod_length"]
    max_speed = cfg.get("max_speed", 70.0)

    t = np.array([f["header"]["secs"] for f in frames], dtype=float)
    ctrl = np.array([[f["motors"][str(j)]["speed"] / max_speed for j in range(6)] for f in frames])
    # every numeric motor field, so we can see which one actually drives the cable
    fields = {}
    for key, val in frames[0]["motors"]["0"].items():
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            try:
                fields[key] = np.array([[float(f["motors"][str(j)][key]) for j in range(6)]
                                        for f in frames])
            except (KeyError, TypeError, ValueError):
                pass
    n_sensors = len(frames[0]["sensors"])
    sens = np.array([[f["sensors"][str(j)]["length"] / 1000.0 * scale
                      for j in range(min(9, n_sensors))] for f in frames])
    # endcap distances are invariant to the camera->world rigid transform, so camera frame is fine
    return dict(name=d.name, t=t, ctrl=ctrl, fields=fields, sensor_len=sens,
                endcaps=ec * scale, max_speed=max_speed, scale=scale)


def load_converted(seg_dir):
    d = Path(seg_dir)
    proc = json.load(open(d / "processed_data.json"))
    extra = json.load(open(d / "extra_state_data.json"))
    n = min(len(proc), len(extra))
    t = np.array([e["time"] for e in extra[:n]])
    ctrl = np.array([e["controls"] for e in extra[:n]])
    sens = np.array([e["sensor_lens"] for e in extra[:n]])
    ec = np.array([p["end_pts"] for p in proc[:n]])
    rest = np.array([e["rest_lengths"] for e in extra[:n]])
    return dict(name=d.name, t=t, ctrl=ctrl, fields={"speed": np.array([e["motor_speeds"] for e in extra[:n]])},
                sensor_len=sens, endcaps=ec, rest=rest, max_speed=None, scale=None)


# --------------------------------------------------------------------------- analysis

def pair_dist(ec, pair):
    a, b = pair
    return np.linalg.norm(ec[:, a] - ec[:, b], axis=-1)


def pearson(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 5 or x.std() < 1e-12 or y.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def rate(length, t):
    """Forward difference: rate over [k, k+1], aligned with the control applied at k."""
    dt = np.diff(t)
    ok = dt > 1e-6
    out = np.full(len(t), np.nan)
    out[:-1][ok] = np.diff(length)[ok] / dt[ok]
    return out


def gain(ctrl, r):
    m = np.isfinite(r) & (np.abs(ctrl) > MIN_ACTIVE)
    if m.sum() < 5:
        return float("nan")
    return float(np.sum(ctrl[m] * r[m]) / np.sum(ctrl[m] ** 2))


def analyse(traj, max_gap=1.0):
    t, ctrl, sens, ec = traj["t"], traj["ctrl"], traj["sensor_len"], traj["endcaps"]
    dt = np.diff(t)
    # drop intervals across big time gaps: rates over a multi-second hole mean nothing
    gap_mask = np.concatenate([dt <= max_gap, [False]])
    res = dict(name=traj["name"], n_frames=int(len(t)),
               median_dt=float(np.median(dt)) if len(dt) else float("nan"),
               n_gaps_over_max=int((dt > max_gap).sum()),
               control_values=sorted({round(float(v), 3) for v in np.unique(ctrl)})[:20],
               motors=[])
    for j in range(6):
        c = ctrl[:, j].copy()
        active = np.abs(c) > MIN_ACTIVE
        r_s = rate(sens[:, j], t) if sens.shape[1] > j else np.full(len(t), np.nan)
        r_e = rate(pair_dist(ec, SIM_PAIRS[j]), t)
        r_s[~gap_mask] = np.nan
        r_e[~gap_mask] = np.nan
        # which endcap pair does sensor j actually measure?
        if sens.shape[1] > j:
            scores = {p: pearson(sens[:, j], pair_dist(ec, p)) for p in ALL_PAIRS}
            best = max(scores, key=lambda p: (-np.inf if np.isnan(scores[p]) else scores[p]))
            rms_sim_pair = float(np.sqrt(np.nanmean((sens[:, j] - pair_dist(ec, SIM_PAIRS[j])) ** 2)))
        else:
            scores, best, rms_sim_pair = {}, None, float("nan")
        m = dict(
            motor=j, sim_pair=list(SIM_PAIRS[j]),
            frac_active=float(active.mean()),
            r_sensor=pearson(c[gap_mask], r_s[gap_mask]),
            r_endcap=pearson(c[gap_mask], r_e[gap_mask]),
            gain_sensor=gain(c, r_s), gain_endcap=gain(c, r_e),
            best_pair=list(best) if best else None,
            best_pair_r=float(scores[best]) if best else float("nan"),
            sim_pair_r=float(scores.get(SIM_PAIRS[j], np.nan)),
            rms_sensor_vs_sim_pair=rms_sim_pair,
        )
        # other numeric motor fields, e.g. position/target: does their rate track length rate?
        extra = {}
        for key, arr in traj["fields"].items():
            if key == "speed":
                continue
            fr = rate(arr[:, j], t)
            fr[~gap_mask] = np.nan
            extra[key] = dict(r_level_vs_len=pearson(arr[:, j], sens[:, j]) if sens.shape[1] > j else float("nan"),
                              r_rate_vs_len_rate=pearson(fr, r_s))
        m["other_fields"] = extra
        res["motors"].append(m)

    # training-engine sensor_lens filter (threshold 0.5 sim units on all 9 sensors)
    k = min(sens.shape[1], len(SENSOR_PAIRS))
    d = np.stack([pair_dist(ec, SENSOR_PAIRS[i]) for i in range(k)], axis=1)
    keep = (np.abs(d - sens[:, :k]) < FILTER_THRESHOLD).all(axis=1)
    res["filter_keep_frac"] = float(keep.mean())
    res["sensor_minus_endcap_median"] = [float(v) for v in np.median(sens[:, :k] - d, axis=0)]
    rest = traj.get("rest", sens[:, :6])
    res["rest_outside_clamp_frac"] = float(((rest < REST_CLAMP[0]) | (rest > REST_CLAMP[1])).mean())
    res["rest_range"] = [float(rest.min()), float(rest.max())]
    return res


def verdict(results, r_min=0.5):
    """Per motor across trajectories: 'matches sim', 'flipped', 'remapped' or 'inconclusive'."""
    out = []
    for j in range(6):
        rs = [r["motors"][j]["r_sensor"] for r in results if np.isfinite(r["motors"][j]["r_sensor"])]
        re = [r["motors"][j]["r_endcap"] for r in results if np.isfinite(r["motors"][j]["r_endcap"])]
        pairs = [tuple(r["motors"][j]["best_pair"]) for r in results if r["motors"][j]["best_pair"]]
        mapped = bool(pairs) and all(p == SIM_PAIRS[j] for p in pairs)
        med = float(np.median(rs)) if rs else float("nan")
        med_e = float(np.median(re)) if re else float("nan")
        if not rs:
            v = "inconclusive (motor never active)"
        elif pairs and not mapped:
            v = "remapped: sensor tracks endcaps " + ",".join(str(list(p)) for p in sorted(set(pairs)))
        elif med <= -r_min and all(x < 0 for x in rs):
            v = "matches sim"
        elif med >= r_min and all(x > 0 for x in rs):
            v = "flipped"
        elif all(abs(x) >= r_min for x in rs) and any(x < 0 for x in rs) and any(x > 0 for x in rs):
            # strong but opposite signs: the convention changes between recordings
            flipped = [r["name"] for r in results
                       if np.isfinite(r["motors"][j]["r_sensor"]) and r["motors"][j]["r_sensor"] > 0]
            v = "sign differs by trajectory; flipped in " + ", ".join(flipped)
        else:
            v = "inconclusive"
        out.append(dict(motor=j, verdict=v, median_r_sensor=med, median_r_endcap=med_e,
                        n_traj=len(rs)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", nargs="*", default=[], help="raw trajectory dirs (globs ok)")
    ap.add_argument("--converted", nargs="*", default=[], help="converted segment dirs (globs ok)")
    ap.add_argument("--max-gap", type=float, default=1.0, help="ignore rate intervals longer than this (s)")
    ap.add_argument("--out", default=None, help="write full results as JSON here")
    args = ap.parse_args()

    dirs = [("raw", p) for g in args.raw for p in sorted(glob.glob(g))] + \
           [("converted", p) for g in args.converted for p in sorted(glob.glob(g))]
    if not dirs:
        ap.error("no trajectory dirs found")

    results = []
    for kind, p in dirs:
        try:
            traj = load_raw(p) if kind == "raw" else load_converted(p)
        except (FileNotFoundError, KeyError, ValueError) as e:
            print(f"skip {p}: {type(e).__name__}: {e}")
            continue
        results.append(analyse(traj, args.max_gap))

    print(f"sim convention: control>0 shortens the cable, d(len)/dt = {SIM_GAIN:.3f} su/s at control=+1\n")
    for r in results:
        print(f"{r['name']}: {r['n_frames']} frames, median dt {r['median_dt']:.3f}s, "
              f"{r['n_gaps_over_max']} gaps > max-gap, filter keeps {100*r['filter_keep_frac']:.0f}%, "
              f"rest outside clamp {100*r['rest_outside_clamp_frac']:.0f}% (range {r['rest_range'][0]:.2f}..{r['rest_range'][1]:.2f})")
        print(f"  {'motor':>5} {'active':>7} {'r_sensor':>9} {'r_endcap':>9} {'gain_s':>8} {'gain_e':>8} "
              f"{'sim_pair':>9} {'best_pair':>9} {'r_best':>7}")
        for m in r["motors"]:
            print(f"  {m['motor']:>5} {m['frac_active']:>7.2f} {m['r_sensor']:>9.2f} {m['r_endcap']:>9.2f} "
                  f"{m['gain_sensor']:>8.3f} {m['gain_endcap']:>8.3f} {str(tuple(m['sim_pair'])):>9} "
                  f"{str(tuple(m['best_pair'])) if m['best_pair'] else '-':>9} {m['best_pair_r']:>7.2f}")
    v = verdict(results)
    print("\nverdict (negative r = matches sim):")
    for x in v:
        print(f"  motor {x['motor']}: {x['verdict']}  (median r_sensor {x['median_r_sensor']:.2f}, "
              f"r_endcap {x['median_r_endcap']:.2f}, {x['n_traj']} traj)")
    if args.out:
        json.dump(dict(sim_gain=SIM_GAIN, trajectories=results, verdict=v), open(args.out, "w"), indent=1)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
