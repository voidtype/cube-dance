"""Paper parasols on a lake pier at midnight. Three milk-white discs stand at different heights in the front of
the frame, tilting and twirling, and their ribs throw a turning wheel of shadow on the ink-blue rails behind.
Each kick pops one open, the snare lights coral lanterns along the pier, and the lead sets one parasol blazing and
turns it by a rib. At a drop all three tip edge-on, become long thin lines, and open the other way up holding
rippling pools of moonlight. After that one flips over on every beat.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "4069670_Moonlight_Party_Original_Mix", "artist": "", "bpm": 130.0, "seconds": 413}
SWATCHES = {"ink": "#1420a8", "milk": "#fff2e2", "moon": "#7fb4ff", "coral": "#ff4a2e"}
HOME = np.array([[-0.86, 0.42], [0.30, 0.92], [0.80, -0.50]], np.float32)   # where the three stand
SIZE = np.array([0.72, 0.60, 0.80])
RIBS = 9


def cut(d, soft=0.03):
    return np.clip(0.5 - d / (2 * soft), 0, 1)


def setup(cube):
    p = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (p.x, p.y, p.z))
    front, back = np.flatnonzero(z > 0.7), np.flatnonzero(z < -0.7)
    lamp = np.minimum(np.abs((x + 1.125) % 0.25 - 0.125), np.abs((z + 1.125) % 0.25 - 0.125))
    on_rail = (y < -0.8) & (((np.abs(x) < 0.99) & (np.abs(z) > 0.7)) | (np.abs(x) > 0.7))
    along = np.where(np.abs(z) > 0.7, x, z)
    lantern = on_rail * cut(np.abs((along + 1.2) % 0.4 - 0.2) - 0.075, 0.02)
    return {"hero": Hero("lead", 350, 1500), "score": Score(), "x": x, "y": y, "z": z, "lamp": lamp,
            "faces": ((front, x[front], y[front], 1.0), (back, -x[back], y[back], 0.55)),
            "lantern": lantern.astype(np.float32), "odd": (np.floor((along + 1.2) / 0.4) % 2).astype(np.float32),
            "wheel": np.arctan2(y, x) / TAU, "behind": (z < 0.7).astype(np.float32),
            "tilt": np.zeros(3), "goal": np.zeros(3), "spin": np.array([0.0, 0.3, 0.6]), "twirl": np.zeros(3),
            "pop": np.zeros(3), "blaze": np.zeros(3), "drift": 0.0, "shade": 0.0, "one": 0, "beats": 0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, x, y = s.ear, st["x"], st["y"]
    way = 0 if f.freeze else -1 if f.reverse else 1
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    drive = s.drive
    calm = (1 - drive) * alive
    if f.discontinuity:
        st["goal"] = np.round(st["goal"])
        st["tilt"] = st["goal"].copy()
        st["blaze"][:] = st["pop"][:] = 0

    # --- what the parasols do ----------------------------------------------------------------------
    st["pop"] *= np.exp(-beats / 0.45)
    st["blaze"] *= np.exp(-beats / 0.7)
    st["twirl"] *= np.exp(-beats / 0.5)
    if s.drop:
        st["goal"] = np.round(st["goal"]) + 1
        st["tilt"] = st["goal"] - 0.5                 # edge-on, all of them, at once
        st["pop"][:] = 0
    elif ear.beat and drive > 0.4:
        st["beats"] += 1
        k = st["beats"] % 3
        st["pop"][k] = 1.0
        st["twirl"][k] = 1.0
        if 8 < s.since < 900 or st["beats"] % 4 == 0:
            st["goal"][k] += 1                        # over it goes
    if h.note:
        st["one"] = int(np.clip(3 * (1 - h.pitch), 0, 2)) if h.pitch < 0.95 else (st["one"] + 1) % 3
        st["blaze"][st["one"]] = 1.0
        st["twirl"][st["one"]] = 1.5
    if s.since > 0.6:
        st["tilt"] += (st["goal"] - st["tilt"]) * (1 - np.exp(-beats / 0.28))
    st["spin"] += way * beats * (0.05 + 0.10 * drive + 0.35 * st["twirl"]) * np.array([1, -1, 1])
    st["shade"] += way * beats * (0.02 + 0.045 * drive)
    st["drift"] += way * beats / 16
    line = np.clip(1.6 - 1.4 * s.since, 0, 1)          # the moment they're only lines

    ink = np.zeros((f.cube.n, 4), np.float32)          # ink, milk, moon, coral

    # --- the pier behind them, and the shadow of the ribs going round it ------------------------------------
    wheel = ((st["wheel"] + st["shade"]) * 6 + 0.25 * st["z"]) % 1.0
    lit = cut(np.abs(wheel - 0.5) - 0.15 - 0.05 * ear.thump * drive, 0.03)
    ink[:, 0] += lit * st["behind"] * alive * (0.42 + 0.40 * ear.thump * drive) * (1 - 0.8 * line)

    # --- the lake under the pier, broken by the bass ------------------------------------------------------------
    ripple = np.sin(9 * x + TAU * st["drift"] * 4) + np.sin(7 * st["z"] - TAU * st["drift"] * 3)
    swell = -0.92 + 0.30 * ear.rumble * drive + 0.05 * ripple
    ink[:, 0] += cut(y - swell, 0.03) * alive * 0.55
    ink[:, 2] += cut(np.abs(y - swell) - 0.035, 0.02) * alive * (0.3 + 0.5 * ear.rumble) * (1 - 0.6 * calm)

    # --- the snare lights every other lantern ------------------------------------------------------------------------
    swap = np.abs(st["odd"] - (ear.beats // 2 % 2))
    ink[:, 3] += st["lantern"] * swap * ear.crack * drive * 1.3
    ink[:, 3] += st["lantern"] * calm * 0.28

    # --- the parasols -------------------------------------------------------------------------------------------------
    sway = np.sin(TAU * (st["drift"] + np.array([0, 0.33, 0.67])))
    glow = min(1.0, alive * 1.2) * s.light
    ink *= (1 - 0.35 * h.shine) * s.light
    for k in range(3):
        turn = np.cos(np.pi * st["tilt"][k])
        milk = turn > 0
        lean = 0.5 * sway[k] + (0.5, -0.4, 0.9)[k] + 0.12 * st["pop"][k]
        ca, sa = np.cos(lean), np.sin(lean)
        flat = max(0.045, abs(turn) * (0.80 + 0.12 * np.sin(TAU * st["drift"] * 1.7 + 2 * k)))
        size = SIZE[k] * (1 + 0.22 * st["pop"][k] * drive + 0.10 * calm) * f.size
        long = size * (1 + 2.2 * line)
        cx, cy = HOME[k] + 0.10 * calm * np.array([sway[k], sway[(k + 1) % 3]])
        blaze = st["blaze"][k] * h.level ** 0.5 * s.hero_light if h.level > 0 else 0.0
        for idx, fx, fy, share in st["faces"]:
            dx, dy = fx - cx, fy - cy
            u, v = (dx * ca + dy * sa) / long, (dy * ca - dx * sa) / (size * flat)
            r = np.hypot(u, v)
            disc = cut((r - 1) * size, 0.03)
            rim = cut(np.abs(r - 0.95) * size - 0.05, 0.03)
            ang = np.arctan2(v, u) / TAU
            rib = ((ang * RIBS + st["spin"][k] * RIBS) % 1.0 < 0.62).astype(np.float32)
            if milk or line > 0.01:
                paper = np.maximum(disc * (0.05 + 0.95 * rib), 0.9 * rim)
                bright = (0.50 + 0.22 * calm + 0.35 * st["pop"][k] * drive + 0.7 * line)
                ink[idx, 1] += paper * share * glow * (bright + 0.8 * blaze)
            else:                                      # upside down it holds a pool, with rings going out
                ring = ((r * 2.6 - st["spin"][k] * 5) % 1.0 < 0.55).astype(np.float32)
                pool = disc * (0.16 + 0.84 * ring)
                bright = 0.62 + 0.45 * st["pop"][k] * drive
                ink[idx, 2] += pool * share * glow * (bright + 0.3 * blaze)
                ink[idx, 1] += (rim * 0.55 * glow + disc * ring * blaze * 0.8) * share
    rgb += ink @ np.stack([c["ink"], c["milk"], c["moon"], c["coral"]])
