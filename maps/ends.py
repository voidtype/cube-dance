"""Lights only the ends of every strip: first LED green, last LED red.  python maps/ends.py 192.168.0.10 [--level .5] [--minutes 90]"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cube_dance.hardware.mapping import build_mapping  # noqa: E402
from cube_dance.hardware.sacn import make_sacn_sink  # noqa: E402

p = argparse.ArgumentParser(); p.add_argument("host"); p.add_argument("--level", type=float, default=.5); p.add_argument("--minutes", type=float, default=90)
a = p.parse_args()
cfg = str(HERE / "all-corners.toml"); rows = []
for f in build_mapping(config_path=cfg).output_order():
    s = np.zeros((f.raw.led_count, 3), np.float32); s[0] = (0, 1, 0); s[-1] = (1, 0, 0); rows.append(s)
frame = np.concatenate(rows) * a.level
sink = make_sacn_sink(a.host, config_path=cfg, universe_offset=1, gamma=1.0)
print(time.strftime("%H:%M:%S"), "ends lit on", len(rows), "strips; lights on:", int(frame.any(1).sum()), flush=True)
end = time.monotonic() + a.minutes * 60
try:
    while time.monotonic() < end:
        sink.send_frame(frame); time.sleep(.1)
except KeyboardInterrupt:
    pass
finally:
    for _ in range(5):
        sink.blackout()
    sink.close(); print("dark", flush=True)
