"""Draws what the colour codes should look like from each side if maps/strip_map.json is right: predict.py OUT.png"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from show_codes import codes, paint  # noqa: E402
from cube_dance.hardware.model import build_hardware_model  # noqa: E402
from cube_dance.hardware.strip_map import strip_map_for  # noqa: E402

m = build_hardware_model(config_path=str(HERE / "all-corners.toml")); sm = strip_map_for(m)
print("loads:", len(sm.places), sm.problem or "ok")
fx = list(m.mapping.output_order()); C = codes(fx); N = len(m.positions)
led = np.zeros((N, 3)); led[sm.order()] = np.concatenate([paint(f.raw.led_count, C[f.raw.name]) for f in fx])
nrm = np.zeros((N, 3))
for p in m.panels:
    for a, n in p["spans"]:
        nrm[a:a + n] = p["normal"]
W = 900; sh = Image.new("RGB", (W * 2, W * 2))
for i, (eye, t) in enumerate([((5.5, .3, .6), "photo 1: right side"), ((.6, .3, -5.5), "photo 3: back"), ((-5.5, .5, -.6), "photo 4: left side"), ((-3.2, .6, 5), "photo 5: front")]):
    e = np.array(eye); f = -e / np.linalg.norm(e); r = np.cross(f, [0, 1, 0]); r /= np.linalg.norm(r); u = np.cross(r, f)
    v = m.positions - e; z = v @ f; vis = (nrm * -v).sum(1) > 0
    im = Image.new("RGB", (W, W), (25, 25, 25)); d = ImageDraw.Draw(im); x = W / 2 + 1300 * (v @ r) / z; y = W / 2 - 1300 * (v @ u) / z
    for j in np.where(vis)[0]:
        c = tuple(int(255 * q) for q in np.clip(led[j] * 1.3, 0, 1)); d.ellipse((x[j] - 2, y[j] - 2, x[j] + 2, y[j] + 2), fill=c if max(c) else (60, 60, 60))
    d.text((8, 8), t, fill="white"); sh.paste(im, (i % 2 * W, i // 2 * W))
sh.save(sys.argv[1])
