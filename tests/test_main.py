"""main.py before it needs a webcam: finding the hand tracking model."""

import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from main import MODEL_URL, check_model

REPO = Path(__file__).resolve().parent.parent


def test_main_without_the_model_explains_how_to_download_it(tmp_path):
    # A copy of the app with no model beside it, started from another folder.
    app = tmp_path / "app"
    app.mkdir()
    for module in ("main.py", "chords.py", "synth.py"):
        shutil.copy(REPO / module, app)

    result = subprocess.run(
        [sys.executable, str(app / "main.py")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,  # once the camera is open, main.py loops until you quit
    )

    model = (app / "hand_landmarker.task").resolve()
    assert result.returncode == 1
    assert "Traceback" not in result.stderr
    # It looks beside main.py, not in the working directory.
    assert f"curl -o {shlex.quote(str(model))} {MODEL_URL}" in result.stderr
    assert "using camera index" not in result.stdout  # stopped before opening the camera


def test_check_model_lets_the_app_start_when_the_model_is_there(tmp_path):
    model = tmp_path / "hand_landmarker.task"
    model.write_bytes(b"model weights")
    check_model(model)  # returns instead of exiting


def test_the_readme_downloads_the_model_from_the_same_url():
    assert f"curl -O {MODEL_URL}" in (REPO / "README.md").read_text()
