"""Standing since the first stop on a packed train. Dark coats fill the cube from wall to wall and all you
see is tired cream tube-light between the shoulders. They lurch on every kick, the wobbling bass, which is
the hero, squeezes them apart, and every eight bars two more get on. Along the top front edge runs a thin
red cord nobody may touch. It trembles, a hand goes up the post towards it, thinks of the fine and comes down.
The drop pulls it: the red line jerks into a V down the front, the doors fly open on daylight blue
inside it, sparks scream along the floor and every coat pitches over and surges out past the posts.
The second pull opens them wider, and for the third the whole thing is turned on its head.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Can't Stand No More", "artist": "Skope", "bpm": 120, "seconds": 221}
SWATCHES = {"tube": "#ffd58a", "cord": "#ff0a1e", "day": "#2f9dff", "hand": "#ff6a2a", "spark": "#fff0c8", "coat": "#0d0d1c"}


def setup(cube):
    x, y, z = cube.xyz.astype(np.float32).T
    front = z > 1.0
    along = np.where(np.abs(z) > 1.05, x, z)  # along whichever wall this light is on
    return {"hero": Hero("bass"), "score": Score(), "x": x, "y": y, "z": z, "ax": np.abs(x), "front": front,
            "w": np.where(front, 1.0, 0.26 + 0.14 * (z + 1.3)).astype(np.float32),
            "u": (x + 0.62 * z).astype(np.float32), "along": np.abs(along).astype(np.float32),
            "cord": front & (y > 1.05), "floor": y < -1.1, "wire": x * 7.0,
            "post": np.abs(y) < 1.02, "right": x > 0,
            "lean": 0.0, "to": 0.12, "walk": 0.0, "crowd": 5.0, "pull": 999.0, "pulls": 0, "tug": 0.0, "door": 0.0,
            "snatch": 9.0, "run": 0.0, "wave": 0.0, "jolt": 0.0, "strap": 0.0, "side": 0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, x, y = s.ear, st["x"], st["y"]
    beats = f.dt / s.span
    if f.discontinuity:
        st.update(pull=999.0, crowd=5.0, door=0.0, snatch=9.0)
    alive = 0.12 + 0.88 * min(1.0, 3 * f.energy)
    w = st["w"] * np.float32(alive)
    st["pull"] = min(999.0, st["pull"] + beats)
    st["snatch"] += beats
    if s.drop:
        st["pull"], st["snatch"], st["crowd"] = 0.0, 0.0, 5.0
        st["pulls"] += 1
    pulled = st["pull"] < 64
    hold = float(np.clip(s.togo / 12, 0, 1))
    loud = s.drive * hold
    st["jolt"] *= np.exp(-beats / 0.35)
    st["strap"] *= np.exp(-beats / 0.5)
    if ear.kick and s.drive > 0.3:
        st["jolt"] = 1.0
    if ear.snap and s.drive > 0.3 and st["strap"] < 0.5:
        st["strap"], st["side"] = 1.0, 1 - st["side"]
    if ear.beat:
        st["to"] = -np.sign(st["to"] or 1) * (0.14 + 0.24 * loud)
        if not pulled and ear.beats % 32 == 0:
            st["crowd"] = min(9.0, st["crowd"] + 1)
        if pulled and ear.beats % 4 == 0 and st["snatch"] > 2:
            st["snatch"] = 0.0
    st["wave"] += beats
    st["run"] += beats * 1.1

    # --- the coats, and the light between them ------------------------------------------
    lean_to = 0.95 if pulled else st["to"]
    st["lean"] += (lean_to - st["lean"]) * (1 - np.exp(-beats / 0.22))
    st["walk"] += beats * ((0.30 if pulled else 0.05 * loud) + 0.25 * st["jolt"] * loud)
    width = 2.6 / st["crowd"]
    flow = -np.sign(x) * st["walk"] if pulled else st["walk"]  # pouring out both ways, or shuffling along
    tilt = st["lean"] * (np.sign(x) if pulled else 1)
    where = ((st["u"] + tilt * (y + 1.3) + flow) / width) % 1.0
    gap = (0.13 + 0.24 * h.level * (0.4 + 0.6 * loud)) * (0.5 + 0.5 * hold)
    chink = (where < (0.8 * gap if pulled else gap)).astype(np.float32)
    rgb += c["coat"] * ((1 - chink) * w)[:, None]
    rgb += c["tube"] * (chink * w * (0.45 + 0.30 * h.level + 0.25 * st["jolt"]) * (0.35 + 0.65 * hold))[:, None]
    # straps swing on the snare: a block across one front post, then the other
    strap = np.clip(1.5 - np.abs(y - 0.55 + 0.35 * st["strap"]) / 0.22, 0, 1) * st["post"] * (st["right"] == bool(st["side"]))
    rgb += c["tube"] * (strap * st["strap"] * w * hold)[:, None]

    if not pulled:
        # the lurch: weight lands on the floor
        rgb += c["tube"] * (st["floor"] * (np.abs((where + 0.5) % 1.0 - 0.5) > 0.2) * st["jolt"] * 0.55 * loud * w)[:, None]
        # --- the hand that nearly does it --------------------------------------------------
        t = (ear.beats % 16 + min(1.0, float(getattr(f.audio, "beat", 0) or 0))) / 16
        reach = min(1.0, t * 2.2) if t < 0.72 else max(0.0, 1 - (t - 0.72) * 6)
        if s.togo < 12:
            reach = 1 - 0.7 * hold  # this time it doesn't stop
        shake = 0.05 * np.sin(st["wave"] * 25) * (reach > 0.9)
        top = -1.1 + 2.0 * reach + shake
        mine = st["front"] & st["post"] & (st["right"] | (loud > 0.6))
        arm = mine * np.clip((top - y) / 0.03, 0, 1) * np.clip((y - top + 0.62) / 0.03, 0, 1)
        rgb *= (1 - arm)[:, None]
        rgb += c["hand"] * (arm * alive * (0.55 + 0.3 * st["jolt"]))[:, None]
        # and the cord, more nervous the closer it gets
        nerves = 0.15 + 0.5 * reach + 0.35 * st["jolt"]
        hum = 0.5 + 0.5 * np.sin(st["wire"] * (1 + st["pulls"] % 3)) * np.sin(st["wave"] * 9)
        line = st["cord"] * ((1 - nerves) * 0.6 + nerves * hum)
        rgb *= (1 - 0.85 * st["cord"])[:, None]
        rgb += c["cord"] * (line * alive * (0.45 + 0.55 * max(hold, reach)))[:, None]
    else:
        # --- pulled ---------------------------------------------------------------------------
        upset = st["pulls"] % 3 == 0
        # doors: open on the drop, then half shut and thrown open again every two bars
        beat8 = st["pull"] % 8
        open_ = min(1.0, st["pull"] * 3 + 0.35) if st["pull"] < 7 else (0.45 if beat8 > 7 else min(1.0, 0.45 + beat8 * 2.5))
        st["door"] += (open_ - st["door"]) * (1 - np.exp(-beats / 0.06))
        wide = 0.75 if st["pulls"] == 1 else 0.95
        h01 = (y + 1.3) / 2.6
        h01 = 1 - h01 if upset else h01
        half = st["door"] * (0.24 + wide * h01) + 0.07 * st["jolt"]
        d = st["ax"] - half
        wall = st["front"]
        sky = np.clip(-d / 0.02, 0, 1) * wall
        mull = (np.abs(st["ax"] - 0.06) > 0.05)  # the slit between two doors
        rgb *= (1 - sky)[:, None]
        rgb += c["day"] * (sky * mull * w * (0.60 + 0.25 * h.level + 0.15 * st["jolt"]))[:, None]
        cord = np.clip(1.5 - np.abs(d - 0.07) / 0.08, 0, 1) * wall
        # the jerk itself runs down both front posts
        head = 1.3 - 2.6 * st["snatch"] / 0.8
        head = -head if upset else head
        jerk = np.clip(1.5 - np.abs(y - head) / 0.36, 0, 1) * st["post"] * (st["z"] > 0) * (st["snatch"] < 1.2)
        red = np.maximum(cord, jerk)
        rgb *= (1 - red)[:, None]
        rgb += c["cord"] * (red * w)[:, None]
        # sparks off the floor edges
        edge = y > 1.1 if upset else st["floor"]
        fly = (st["along"] * 0.8 - st["run"]) % 0.5
        spark = np.clip(1 - fly / 0.09, 0, 1) * edge * (0.35 + 0.65 * st["jolt"])
        rgb += c["spark"] * (spark * w)[:, None]
    np.minimum(rgb, 1, out=rgb)
    rgb *= s.light
