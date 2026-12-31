"""Open Cube Dance listening to the Scarlett's S/PDIF input (inputs 9-10) through its ASIO driver.

    .venv\\Scripts\\python.exe maps/run_spdif.py [any other cube-dance options]

The driver calls itself 44.1 kHz whatever the mixer sends, and opening it at the wrong rate knocks S/PDIF
out of sync. So the rate is set here: change RATE if the mixer's digital output changes.
"""
import os
import sys
from pathlib import Path

RATE = 96000
os.environ["SD_ENABLE_ASIO"] = "1"  # before sounddevice loads
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cube_dance.audio.live import LiveAudioInput  # noqa: E402
from cube_dance.cli import main  # noqa: E402

LiveAudioInput._query_default_sr = staticmethod(lambda device: RATE)

if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    raise SystemExit(main(["--live", "--input-device", "Focusrite USB ASIO", "--input-channels", "9-10",
                           "--map-config", str(here / "all-corners.toml"), *sys.argv[1:]]))
