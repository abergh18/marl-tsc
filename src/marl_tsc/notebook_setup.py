"""Setup helpers shared by the project notebooks."""

from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path


DEFAULT_DRIVE_OUTPUT_DIR = (
    "/content/drive/MyDrive/Uni-Masters/Group Project/outputs/exp_histories"
)


def setup_notebook(in_colab: bool, root: Path) -> None:
    """Set up paths and dependencies for a notebook run."""
    if in_colab:
        _setup_colab_dependencies(root)
    _prepend_sys_path(root / "src")
    os.chdir(root)
    print(f"Running in {'Colab' if in_colab else 'VS Code'} from {root}")


def enable_colab_downloads(in_colab: bool) -> None:
    """Enable the city-network download when using Colab."""
    if not in_colab:
        return

    opener = urllib.request.build_opener()
    opener.addheaders = [("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64)")]
    urllib.request.install_opener(opener)


def mount_drive_output(in_colab: bool, output_dir: str = DEFAULT_DRIVE_OUTPUT_DIR) -> Path:
    """Mount Google Drive and return the output folder."""
    if not in_colab:
        raise RuntimeError("Google Drive output is available only when running in Colab.")

    from google.colab import drive

    drive.mount("/content/drive")
    return Path(output_dir)


def _setup_colab_dependencies(root: Path) -> None:
    """Install the packages needed when running in Colab."""
    import subprocess

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "eclipse-sumo"], check=True)
    subprocess.run([
        sys.executable, "-m", "pip", "install", "-q",
        "-r", str(root / "requirements.txt"),
    ], check=True)

    import sumo

    os.environ["SUMO_HOME"] = sumo.SUMO_HOME
    _prepend_sys_path(Path(sumo.SUMO_HOME) / "tools")


def _prepend_sys_path(path: Path) -> None:
    path_string = str(path)
    if path_string not in sys.path:
        sys.path.insert(0, path_string)
