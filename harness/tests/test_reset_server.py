"""`selfimprove reset` and `selfimprove server`, in a throwaway folder: nothing here touches a real store.

reset deletes relative to the working directory (mlartifacts/, mlruns/), so every call runs with
cwd set to a temp dir, never the harness. The one test that points SI_STATE_DIR at a real, broad
folder answers "no" to the prompt, so even a broken guard could not delete anything.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[1]


def _env(tmp: Path, tracking: str | None = None, state: Path | None = None) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SI_", "MLFLOW_"))}
    env.update({"SI_ENV_FILE": str(HARNESS / ".env.example"), "SI_STATE_DIR": str(state or tmp / "state"),
                "MLFLOW_TRACKING_URI": tracking or f"sqlite:///{tmp}/state/mlflow.db"})
    return env


def _run(tmp: Path, *args: str, stdin: str = "", tracking: str | None = None, state: Path | None = None):
    return subprocess.run([sys.executable, "-m", "selfimprove.cli", *args], cwd=tmp,
                          env=_env(tmp, tracking, state), input=stdin, capture_output=True, text=True, timeout=120)


def _populate(tmp: Path) -> None:
    (tmp / "state" / "checkpoints").mkdir(parents=True)
    (tmp / "state" / "mlflow.db").write_text("db")
    (tmp / "state" / "mlflow.db-wal").write_text("wal")
    (tmp / "mlartifacts" / "0").mkdir(parents=True)
    (tmp / "keep.txt").write_text("not ours")


def test_reset_asks_first_and_cancels(tmp_path):
    _populate(tmp_path)
    out = _run(tmp_path, "reset", stdin="no\n")
    assert out.returncode != 0 and "cancelled" in out.stderr
    assert (tmp_path / "state" / "mlflow.db").exists() and (tmp_path / "mlartifacts").exists()


def test_reset_yes_deletes_state_store_and_artifacts_only(tmp_path):
    _populate(tmp_path)
    out = _run(tmp_path, "reset", "--yes")
    assert out.returncode == 0, out.stderr
    assert not (tmp_path / "state").exists() and not (tmp_path / "mlartifacts").exists()
    assert (tmp_path / "keep.txt").read_text() == "not ours"
    assert "selfimprove init" in out.stdout


def test_reset_removes_a_sqlite_file_outside_the_state_dir(tmp_path):
    _populate(tmp_path)
    (tmp_path / "other.db").write_text("db")
    out = _run(tmp_path, "reset", "--yes", tracking=f"sqlite:///{tmp_path}/other.db")
    assert out.returncode == 0, out.stderr
    assert not (tmp_path / "other.db").exists() and not (tmp_path / "state").exists()


def test_reset_with_nothing_to_reset(tmp_path):
    out = _run(tmp_path, "reset", "--yes")
    assert out.returncode == 0 and "nothing to reset" in out.stdout


def test_reset_leaves_a_server_store_alone_and_says_so(tmp_path):
    _populate(tmp_path)
    out = _run(tmp_path, "reset", "--yes", tracking="http://127.0.0.1:9")
    assert out.returncode == 0 and "reset cannot empty it" in out.stdout
    assert not (tmp_path / "state").exists()


def test_reset_refuses_a_state_dir_that_contains_the_harness(tmp_path):
    # No --yes, and the answer is "no": if the guard ever broke, this would cancel, not delete.
    for broad in (HARNESS.parent, Path.home()):
        out = _run(tmp_path, "reset", stdin="no\n", state=broad)
        assert out.returncode != 0 and "too broad" in out.stderr, out.stderr
        assert "reset will delete" not in out.stdout
    assert (HARNESS / "selfimprove").is_dir()


def test_server_refuses_a_non_sqlite_store(tmp_path):
    out = _run(tmp_path, "server", tracking="http://127.0.0.1:5003")
    assert out.returncode != 0 and "not a sqlite file" in out.stderr


def test_server_refuses_a_port_that_is_already_taken(tmp_path):
    # An older server on the same port would answer in the browser with a different store's traces.
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        out = _run(tmp_path, "server", "--port", str(port))
    assert out.returncode != 0 and f"port {port} is already in use" in out.stderr
    assert f"--port {port + 1}" in out.stderr
    assert not (tmp_path / "state" / "mlflow.db").exists()      # it never got as far as touching the store


def test_server_serves_the_sqlite_store(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([sys.executable, "-m", "selfimprove.cli", "server", "--port", str(port)],
                            cwd=tmp_path, env=_env(tmp_path), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    try:
        for _ in range(90):
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).status == 200:
                    break
            except OSError:
                time.sleep(1)
        else:
            raise AssertionError("the MLflow server never answered /health")
        assert (tmp_path / "state" / "mlflow.db").exists()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
