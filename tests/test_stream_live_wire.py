"""End-to-end smoke test: scripts/stream_live.py against a stub rosbridge.

Runs the real streaming loop (GTSAM OnlineEKF on the stub simulator, real
roslibpy client) for ~1.5 s and checks that every topic family is published.
Guards the glue between stream_live and the filter: a renamed filter attribute
once crashed the stream on its first frame while every unit test stayed green.

Skipped unless `roslibpy`, `websockets` and `gtsam` are installed.
"""
import collections
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

pytest.importorskip("roslibpy")
pytest.importorskip("websockets")
pytest.importorskip("gtsam")

from test_sim_data_publisher_wire import StubRosbridge  # noqa: E402


def _published_topics(ops):
    return collections.Counter(
        op["topic"] for op in ops if op.get("op") == "publish")


def _run_stream_live(url, *extra):
    # A subprocess per run: roslibpy's Twisted reactor cannot be restarted in
    # one process. 1.5 s at 10 Hz crosses frame 10, where progress is printed.
    proc = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "stream_live.py"),
         "--duration", "1.5", "--rate", "10", *extra],
        env={**os.environ, "ROSBRIDGE_URL": url},
        capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-4000:]


def test_stream_live_publishes_every_topic():
    with StubRosbridge() as srv:
        _run_stream_live(f"ws://127.0.0.1:{srv.port}")
    pubs = _published_topics(srv.ops)

    rods = ("rod_01", "rod_23", "rod_45")
    for rod in rods:
        assert pubs[f"/tensegrity/{rod}/odom"] >= 10, pubs
        assert pubs[f"/tensegrity/{rod}/path"] >= 3, pubs
    assert pubs["/tf"] >= 10, pubs
    assert pubs["/tensegrity/ekf/covariance"] >= 10, pubs
    assert pubs["/tensegrity/ekf/jacobian"] >= 10, pubs

    last_path = [op for op in srv.ops if op.get("op") == "publish"
                 and op["topic"] == "/tensegrity/rod_01/path"][-1]["msg"]
    assert len(last_path["poses"]) > 1
    assert last_path["header"]["frame_id"] == "world"


def test_stream_live_optional_topics_can_be_disabled():
    with StubRosbridge() as srv:
        _run_stream_live(f"ws://127.0.0.1:{srv.port}",
                         "--trail", "0", "--no-tf")
    pubs = _published_topics(srv.ops)

    assert pubs["/tensegrity/rod_01/odom"] >= 10, pubs
    assert "/tf" not in pubs
    assert not any(topic.endswith("/path") for topic in pubs)
