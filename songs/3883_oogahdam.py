"""A brass car horn far too big for the car. The front face is the bell: gold flutes that swell with every honk, get
knocked crooked and spring back, while fat gold rings blow out of the middle and run off down the sides. Behind it hangs
a pink rubber bulb that every kick squeezes flat and that never gets time to fill. The snare crosses its eyes, up in the
two top front corners. The drop is both feet on the bulb: the bell turns inside out, pink where it was gold and lit
where it was dark, and the rings get sucked in from the back instead of blown out. The second one does both at once."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, ball, inside, skin

API = 1
SONG = {"title": "01 OOGAHDAM!", "artist": "", "bpm": 188.0, "seconds": 171}
SWATCHES = {"brass": "#ffa80a", "shine": "#fff0b0", "rubber": "#ff1f78", "tongue": "#7a0638"}


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    big = np.maximum(np.abs(x), np.abs(y)) + 1e-6
    a, b = x / big, y / big  # once round the front square, four sides, whole numbers in the corners
    p = np.where(b >= 0.9999, 0.5 + a / 2, np.where(a >= 0.9999, 1.5 - b / 2, np.where(b <= -0.9999, 2.5 - a / 2, 3.5 + b / 2)))
    mouth = np.sqrt(x**2 + y**2 + (z - 1) ** 2)
    eye = [at.corner & (z > 0.7) & (y > 0.7) & (x * k > 0.7) for k in (-1, 1)]
    return {"hero": Hero("stab", 320, 1500), "score": Score(), "at": at, "p": p.astype(np.float32),
            "mouth": mouth.astype(np.float32), "front": z > 0.74, "eye": eye,
            "bulb": (cube.xyz / 1.35 - np.array([0, 0, -1.1])).astype(np.float32),
            "left": x < 0, "rings": [], "bent": 0.0, "speed": 0.0, "honk": np.zeros(2), "air": 1.0, "cross": 0.0,
            "n": 0, "slam": 0.0, "flip": 0.0}


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = min(f.dt / s.span, 0.3)
    if f.discontinuity:
        st["rings"] = []
        st["bent"] = st["speed"] = 0.0
    alive = min(1.0, 3 * f.energy)
    wild = s.storm > 0.6 and s.drops > 0
    hold = float(np.clip(1 - (8 - s.togo) / 8, 0.12, 1)) if s.togo < 8 else 1.0  # hold your breath before the jump

    # --- what the lunatic does ---
    if s.drop:
        st["slam"], st["rings"] = 1.0, []
    if ear.kick or s.drop:
        st["n"] += 1
        side = st["n"] % 2
        st["honk"][side] = 1.0
        st["speed"] += (1 if side else -1) * (2.0 + 1.6 * s.drive)
        st["air"] = max(0.0, st["air"] - 0.75)
        st["rings"] = st["rings"][-1:] + [[0.0, side]]
    elif h.note and (not st["rings"] or st["rings"][-1][0] > 0.4):
        st["rings"] = st["rings"][-1:] + [[0.0, 2]]
        st["speed"] += 1.0 if h.pitch > 0.5 else -1.0
    if ear.snap:
        st["cross"] = 1.0
    st["honk"] *= np.exp(-beats / 0.9)
    st["cross"] *= np.exp(-beats / 0.8)
    st["slam"] *= np.exp(-beats / 3.0)
    st["air"] += (1 - st["air"]) * (1 - np.exp(-beats / 1.3))
    for _ in range(2):  # the bell on its loose bracket
        st["speed"] += (-9.0 * st["bent"] - 1.7 * st["speed"]) * beats / 2
        st["bent"] += st["speed"] * beats / 2
    bent = float(np.clip(st["bent"], -0.6, 0.6))
    st["flip"] += (float(wild) - st["flip"]) * (1 - np.exp(-beats / (0.12 if wild else 1.0)))
    inside_out = st["flip"] > 0.5

    # --- the bulb ---
    r = 0.95 + 0.85 * st["air"] + 0.05 * np.sin(9 * f.t) * (1 - st["air"])
    gap = ball(st["bulb"], r)
    rgb += c["rubber"] * (skin(gap, 0.13) * (0.65 + 0.3 * ear.rumble) * alive * hold)[:, None]
    rgb += c["tongue"] * (inside(gap, 0.03) * 0.2 * alive * hold)[:, None]

    # --- the bell ---
    flutes = 3 if s.scene % 2 and wild else 2
    q = np.abs(((st["p"] + bent) * flutes / 2) % 1.0 - 0.5) * 2  # 0 in the middle of a flute, 1 between two
    puff = np.where(st["left"], st["honk"][0], st["honk"][1])
    open_ = (0.12 + 0.15 * h.level + 0.24 * puff + 0.06 * s.drive) * (0.45 + 0.55 * hold)
    if inside_out:
        q = 1 - q
        open_ = open_ + 0.05 + 0.3 * st["slam"]
    flute = np.clip((open_ - q) * 14 + 0.5, 0, 1) * st["front"]
    lip = np.clip(1 - np.abs(open_ - 0.07 - q) / 0.09, 0, 1) * st["front"]
    body, edge = (c["rubber"], c["brass"]) if inside_out else (c["brass"], c["shine"])
    loud = (0.50 + 0.22 * puff + 0.25 * h.level) * alive * (0.35 + 0.65 * hold)
    rgb += body * (flute * loud)[:, None]
    rgb += edge * (lip * (0.3 + 0.7 * h.level) * alive * hold)[:, None]

    # --- the rings, blown out or sucked in ---
    keep = []
    for ring in st["rings"]:
        ring[0] += beats
        if ring[0] > 2.0:
            continue
        keep.append(ring)
        ways = (0, 1) if wild and s.drops > 1 else (1,) if inside_out else (0,)
        for back in ways:
            far = 0.85 + 1.75 * (ring[0] / 2.0)
            far = 3.35 - far if back else far
            shell = np.clip(2 - np.abs(st["mouth"] - far) / 0.05, 0, 1)
            if ring[1] < 2 and not wild:
                shell = shell * (st["left"] == (ring[1] == 0))
            rgb += (c["shine"] if back else c["brass"]) * (shell * (1.0 - 0.3 * ring[0]) * alive * hold)[:, None]
    st["rings"] = keep
    rgb *= s.light

    # --- cross-eyed ---
    if st["cross"] > 0.04:
        for k, eye in zip((-1, 1), st["eye"]):
            look = 0.93 - 0.17 * st["cross"]
            pupil = np.abs(g.x[eye] * k - look) < 0.05
            rgb[eye] *= 1 - 0.8 * min(1.0, 2 * st["cross"])
            rgb[eye] += c["shine"] * (np.where(pupil, 0.0, 0.85) * st["cross"] * alive * s.hero_light * hold)[:, None]
