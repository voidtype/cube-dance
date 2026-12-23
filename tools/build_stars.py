"""Pack the Yale Bright Star Catalogue (BSC5) for offline use by both viewers.

Run with a local bsc5-short.json from https://brettonw.github.io/YaleBrightStarCatalog/bsc5-short.json
See https://github.com/brettonw/YaleBrightStarCatalog for the source and field definitions.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np


def angle(s):
    a, b, c = map(float, re.findall(r"[\d.]+", s))
    return (-1 if s.startswith("-") else 1) * (a + b / 60 + c / 3600)


if __name__ == "__main__":
    rows = json.loads(Path(sys.argv[1]).read_text())
    stars = [
        [angle(r["RA"]) * 15, angle(r["Dec"]), float(r["V"]), float(r.get("K", 6000))]
        for r in rows
        if float(r["V"]) <= 6.5
    ]
    path = Path(__file__).resolve().parents[1] / "cube_dance/assets/stars.npy"
    np.save(path, np.asarray(sorted(stars, key=lambda s: s[2]), dtype="<f4"))
    print(len(stars), path)
