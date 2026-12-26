"""You are looking down a gun barrel. The front of the cube is the muzzle and the back is the breech.

Four cream spiral grooves are cut round a black bore and turn slowly; the intro has only the breech, then
the rifling winds its way towards you. Each sung or stabbed note is a lipstick-red kiss: blown one way over the
far end, then back under it, and in a breakdown it floats down the barrel at you. The drop is bang, bang: two
gold bullets screw out along their own grooves and burst round the muzzle while red runs down from the top
edge. Later the barrel locks to a thin fast thread, or a white gunsight drifts about looking for someone. Every
second drop fires from both sides at once and the red soaks back along the barrel instead.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, skin

API = 1
SONG = {"title": "Kiss Kiss Bang Bang", "artist": "High Contrast", "bpm": 173, "seconds": 343}
SWATCHES = {"cream": "#ffe2b0", "lips": "#ff0a2c", "gold": "#ffa010", "steel": "#28324a", "white": "#fff6e8"}
KNOBS = {"rifling": Knob(0.8, 0, 1.3), "spin": Knob(1.0, 0, 3)}
PADS = {"bang": Pad("fire", "gold"), "kiss": Pad("fire", "lips")}
TAU = 2 * np.pi
WIND = 0.42  # turns a groove makes from breech to muzzle


def setup(cube):
    at = Place(cube)
    x, y, z = at.x.astype(np.float32), at.y.astype(np.float32), at.z.astype(np.float32)
    drip = 0.55 + 0.25 * np.sin(5.1 * x + 1.0) + 0.20 * np.sin(11.7 * x + 2.2 * z)
    return {"hero": Hero("voice", 300, 1100), "score": Score(), "xyz": np.stack((x, y, z), 1), "x": x, "y": y, "z": z,
            "phi": (np.arctan2(y, x) / TAU).astype(np.float32), "deep": (z + 1) / 2, "drip": drip.astype(np.float32),
            "mouth": z > 0.66, "breech": z < -0.66, "turn": 0.0, "reach": 0.0, "shots": [], "kisses": [], "count": 0,
            "side": 0, "owed": [], "blood": 0.0, "sight": 0.0, "wait": 0.0, "thread": 0.0}


def _apart(a):
    """Distance round a circle of one turn, 0 to a half."""
    return np.abs((a + 0.5) % 1.0 - 0.5)


def render(f, rgb):
    st, c, h, ear_dt = f.state, f.colour, f.state["hero"], f.dt
    s = st["score"].follow(f, h)
    ear, beats, alive = s.ear, ear_dt / s.span, min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["shots"].clear(), st["kisses"].clear(), st["owed"].clear()
        st.update(blood=0.0, reach=0.0, thread=0.0)
    way = 0 if f.freeze else -1 if f.reverse else 1
    storm, even = s.storm, s.drops > 0 and s.drops % 2 == 0
    raging = storm > 0.5
    scene = s.scene % 4 if raging else -1
    z, y, deep = st["z"], st["y"], st["deep"]

    # --- the rifling: four hard grooves that wind from the breech to the muzzle
    st["turn"] += way * beats * f.knob["spin"] * (0.018 + 0.02 * s.drive + 0.025 * storm + 0.05 * (scene == 1))
    goal = 1.0 if s.drops else min(1.0, 0.34 + s.opened / 80)
    if s.calm > 8:
        goal = min(goal, 0.62 + 0.38 * np.sin(s.calm * TAU / 64) ** 2)  # it breathes in and out in a breakdown
    st["reach"] += (goal - st["reach"]) * (1 - np.exp(-beats / 5))
    st["thread"] += ((scene == 1) - st["thread"]) * (1 - np.exp(-beats / 1.5))
    lanes = st["phi"] - WIND * deep - st["turn"]
    groove = _apart(lanes * 4)
    wide = 0.125 - 0.055 * st["thread"] + 0.03 * ear.thump * s.drive
    cut = np.clip((wide - groove) * 28, 0, 1) * np.clip((st["reach"] * 1.08 - deep) * 14, 0, 1)
    dim = (0.88 + 0.25 * ear.thump * s.drive) * (1 - 0.35 * storm * (scene != 1)) * (1 - 0.25 * h.shine)
    near = 0.7 + 0.3 * deep
    rgb += c["cream"] * (cut * near * dim * alive * f.knob["rifling"])[:, None]
    if st["thread"] > 0.02:  # a second, finer thread cut the other way
        cross = np.clip((0.06 - _apart((st["phi"] + WIND * deep + 1.6 * st["turn"]) * 4)) * 28, 0, 1)
        rgb += c["gold"] * (cross * st["thread"] * storm * (0.35 + 0.45 * ear.crack))[:, None]

    # --- the gunsight: a white ring wandering across the bore
    st["sight"] += beats
    look = (scene == 2) * storm
    if look > 0.02:
        q = st["sight"] * TAU / 32
        ring = skin(ball(st["xyz"] - np.array([0.75 * np.sin(q), 0.6 * np.sin(2 * q + 0.6), 0.9], np.float32), 0.95), 0.10)
        rgb *= 1 - 0.6 * look
        rgb += c["white"] * (ring * look * (0.6 + 0.4 * ear.thump))[:, None]

    # --- the red: runs down the muzzle, or soaks back along the barrel on every second drop
    if s.drop:
        st["blood"] = 0.0
    if s.since < 32 or scene == 3:
        st["blood"] = min(1.0, st["blood"] + beats / 14)
    else:
        st["blood"] = max(0.0, st["blood"] - beats / 6)
    if st["blood"] > 0 and storm > 0.02:
        if even:
            wet = np.clip((st["blood"] * 1.9 * st["drip"] - (1 - deep)) * 12, 0, 1) * (y > 0.6)
        else:
            wet = np.clip((y - 1.0 + (0.18 + 1.5 * st["blood"]) * st["drip"]) * 12, 0, 1) * st["mouth"]
        rgb *= (1 - wet * storm)[:, None]
        rgb += c["lips"] * (wet * storm * (0.50 + 0.30 * ear.rumble))[:, None]

    # --- bang, bang
    st["wait"] -= beats
    if s.drop or f.pad["bang"].pressed:
        st["owed"] = [0.0, 1.0]
    elif raging and ear.snap and st["wait"] < 0 and not st["owed"] and s.since > 2:
        st["owed"] = [0.0]
    st["owed"] = [v - beats for v in st["owed"]]
    while st["owed"] and st["owed"][0] <= 0:
        st["owed"].pop(0)
        st["wait"] = 0.8
        st["side"] += 1
        for k in ((0, 2) if even else (0,)):
            st["shots"].append([0.0, (st["side"] + k) % 4 / 4])
    st["shots"] = st["shots"][-4:]
    for shot in st["shots"]:
        shot[0] += beats
        head = 0.05 + shot[0] * 1.35  # breech to muzzle in under a beat
        mine = _apart(lanes - shot[1])
        behind = head - deep
        track = np.clip((0.10 - mine) * 22, 0, 1) * np.clip(behind * 14, 0, 1) * np.exp(-np.maximum(behind, 0) / 0.38)
        rgb += c["gold"] * (track * 1.25)[:, None]
        if head > 1:  # it leaves: the flash runs both ways round the muzzle from where it came out
            gone = (head - 1) / 1.35
            run = np.clip((0.07 - np.abs(mine - 0.04 - 0.62 * gone)) * 22, 0, 1) * st["mouth"]
            rgb += c["gold"] * (run * 1.2 * np.clip(1.4 - 1.5 * gone, 0, 1))[:, None]
    st["shots"] = [v for v in st["shots"] if v[0] < 1.8]

    rgb *= s.light

    # --- the kiss: over the far end one way, back under it the other
    if h.note or f.pad["kiss"].pressed:
        if not st["kisses"] or st["kisses"][-1][0] > 0.45:
            st["count"] += 1
            st["kisses"] = st["kisses"][-2:] + [[0.0, st["count"] % 2, s.calm > 8, h.pitch]]
    for kiss in st["kisses"]:
        kiss[0] += beats
        age, low, blown, high = kiss
        u = min(1.0, age / 1.6)
        side = (1 if low else -1) * (2 * u - 1)
        depth = -0.9 + (1.75 * min(1.0, age / 3.2) if blown else 1.8 * raging)
        # wider than tall, like a mouth
        d = np.square(0.72 * (st["x"] - 0.98 * side)) + np.square(y + (0.88 if low else -0.88)) + np.square(z - depth)
        lips = np.clip((0.36 + 0.12 * blown + 0.08 * high - np.sqrt(d)) * 9, 0, 1)
        fade = np.clip((3.4 if blown else 2.1) - age, 0, 1) * (0.55 + 0.45 * h.level) * alive * s.hero_light
        rgb *= (1 - lips * min(1.0, 1.5 * fade))[:, None]
        rgb += (c["lips"] + 0.25 * c["white"] * np.exp(-age / 0.3)) * (lips * fade * 1.2)[:, None]
    st["kisses"] = [v for v in st["kisses"] if v[0] < (3.4 if v[2] else 2.1)]
    np.clip(rgb, 0, 1, out=rgb)
