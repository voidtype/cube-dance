"""Shows on the real cube whether maps/strip_map.json is right.  python maps/check_map.py 192.168.0.10 [--level .3] [--minutes 60]

What faces the crowd is red, right (as the crowd sees it) green, back blue, left yellow, up cyan, down magenta.
A white band rises from bottom to top, then crosses left to right, then comes from back to front, again and again.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cube_dance.hardware.model import build_hardware_model  # noqa: E402
from cube_dance.hardware.sacn import make_sacn_sink  # noqa: E402
from cube_dance.hardware.strip_map import strip_map_for  # noqa: E402

p = argparse.ArgumentParser(); p.add_argument("host"); p.add_argument("--level", type=float, default=.3); p.add_argument("--minutes", type=float, default=60)
a = p.parse_args()
cfg = str(HERE / "all-corners.toml"); m = build_hardware_model(config_path=cfg); sm = strip_map_for(m); order = sm.order()
base = np.zeros((len(m.positions), 3), np.float32)
INK = {(2, 1): (1, 0, 0), (0, 1): (0, 1, 0), (2, 0): (0, 0, 1), (0, 0): (1, .7, 0), (1, 1): (0, .8, 1), (1, 0): (1, 0, .8)}
for q in m.panels:
    k = int(np.argmax(np.abs(q["normal"])))
    for s, n in q["spans"]:
        base[s:s + n] = INK[k, int(q["normal"][k] > 0)]
sink = make_sacn_sink(a.host, config_path=cfg, universe_offset=1, gamma=1.0)
print(time.strftime("%H:%M:%S"), "check pattern on,", len(sm.places), "strips mapped", sm.problem, flush=True)
t0 = time.monotonic()
try:
    while (t := time.monotonic() - t0) < a.minutes * 60:
        axis = (1, 0, 2)[int(t // 4) % 3]
        at = -1.6 + 3.2 * (t % 4) / 4
        f = base * .5; f[np.abs(m.positions[:, axis] - at) < .14] = (1, 1, 1)
        sink.send_frame((f * a.level)[order]); time.sleep(1 / 30)
except KeyboardInterrupt:
    pass
finally:
    for _ in range(5):
        sink.blackout()
    sink.close(); print("dark", flush=True)
