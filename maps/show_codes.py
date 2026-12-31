"""Light every strip at once, each with its own colour code, to read the real layout from photos.

  python maps/show_codes.py 192.168.0.10 [--level .3] [--minutes 60]     Ctrl-C ends it, dark
  python maps/show_codes.py list                                         only print the codes

From its first LED: WHITE, then three colours, then a dark end. No colour is next to itself, so each block
shows. Long (113) and short (18, 25) strips are told apart by length, so a code can be used once in each.
"""
import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
INK = {"R": (1, 0, 0), "G": (0, 1, 0), "B": (0, 0, 1), "Y": (1, .7, 0), "C": (0, .8, 1), "M": (1, 0, .8)}
CODES = ["".join(c) for c in itertools.product("RGBYCM", repeat=3) if c[0] != c[1] != c[2]]
CODES = [CODES[i * 37 % len(CODES)] for i in range(len(CODES))]  # so neighbours look different


def codes(fixtures):
    """{strip name: code}"""
    out, used = {}, {True: 0, False: 0}
    for f in fixtures:
        long = f.raw.led_count > 60
        out[f.raw.name] = CODES[used[long]]
        used[long] += 1
    return out


def paint(n, code):
    c = np.zeros((n, 3), np.float32)
    at = [round(n * p) for p in (0, 3 / 18, 7 / 18, 11 / 18, 15 / 18)]
    for a, b, ink in zip(at, at[1:], [(.6, .6, .6), *(INK[k] for k in code)]):
        c[a:b] = ink
    return c


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("host")
    p.add_argument("--level", type=float, default=.3)
    p.add_argument("--minutes", type=float, default=60)
    p.add_argument("--map", default="maps/all-corners.toml")
    a = p.parse_args()
    from cube_dance.hardware.mapping import build_mapping
    from cube_dance.hardware.sacn import make_sacn_sink

    fixtures = list(build_mapping(config_path=a.map).output_order())
    code = codes(fixtures)
    if a.host == "list":
        for f in fixtures:
            print(f"{f.raw.name:26}{f.raw.led_count:4}  W {' '.join(code[f.raw.name])}")
        return
    frame = np.concatenate([paint(f.raw.led_count, code[f.raw.name]) for f in fixtures]) * a.level
    sink = make_sacn_sink(a.host, config_path=a.map, universe_offset=1, gamma=1.0)
    print(time.strftime("%H:%M:%S"), len(fixtures), "strips lit,", len(frame), "LEDs", flush=True)
    end = time.monotonic() + a.minutes * 60
    try:
        while time.monotonic() < end:
            sink.send_frame(frame)
            time.sleep(.1)
    except KeyboardInterrupt:
        pass
    finally:
        for _ in range(5):
            sink.blackout()
        sink.close()
        print(time.strftime("%H:%M:%S"), "dark", flush=True)


if __name__ == "__main__":
    main()
