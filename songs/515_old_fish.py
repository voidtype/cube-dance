"""A coelacanth in a tank: one long steel-blue fish, older than the dinosaurs, nosing round the front glass.

It swims along the front frame and turns only at the corners, chalky spots down its side, three lobed fins paddling out
of step. Each kick sends a swell of light from nose to tail and gives it a push, the lead lights its spots, the clap throws its fins
wide, and the bass stirs the green water behind. Every so often it stops and looks out: the front frame becomes its
face, chalk eyes in the top corners and a coral mouth along the bottom that opens with the kick. At the drop it yawns, the mouth
climbs right up the posts, and its ribbed body comes through the tank behind it. In the quiet only the spots and the eye glow.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "My Pet Coelacanth", "artist": "deadmau5", "bpm": 128.73, "seconds": 494}
SWATCHES = {"scale": "#2c86c8", "water": "#00604c", "chalk": "#fff0cc", "coral": "#ff3f4a", "belly": "#7fd0d8"}
FINS = ((0.42, 0.0, 0.85), (0.82, 2.1, 1.0), (1.25, 4.0, 0.8))     # how far back, when it paddles, how long


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    at = Place(cube)
    e = 1.2                                   # the glass: a square, walked right, up, left and down
    a, b = np.clip(x, -e, e), np.clip(y, -e, e)
    gaps = np.stack((np.hypot(x - a, y + e), np.hypot(x - e, y - b), np.hypot(x - a, y - e), np.hypot(x + e, y - b)))
    way = np.stack((a + e, b + e, e - a, e - b)) / (2 * e) + np.arange(4)[:, None]
    side = gaps.argmin(axis=0)
    pick = np.arange(cube.n)
    front = z > 0
    round_ = way[side, pick] + np.where(front, 0, 2)      # the back glass holds its reflection, half a lap away
    return {
        "hero": Hero("lead", 300, 950), "score": Score(), "at": at, "x": x, "y": y, "z": z,
        "round": (round_ % 4).astype(np.float32),
        "off": np.hypot(gaps[side, pick], np.maximum(0, 1.2 - np.abs(z))).astype(np.float32),
        "glass": np.where(front, 1.0, 0.16).astype(np.float32),
        "face": z > 1.0, "deep": ((1.3 - z) / 2.6).astype(np.float32),
        "lane": at.lane.astype(np.float32), "corner": at.corner, "post": at.post,
        "eye": (at.corner & (y > 0.9) & (z > 0.9)),
        "nose": 0.9, "way": 1, "push": 0.0, "paddle": 0.0, "flare": 0.0, "swells": [], "spot": 0, "glow": 0.0,
        "act": 0, "fresh": 99.0, "mouth": 0.0, "stir": 0.0, "quiet": 0.0, "yawn": 0.0, "through": 0.0, "steady": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st["swells"], st["quiet"] = [], 0.0
    drive, storm = s.drive, s.storm
    alive = min(1.0, 3 * f.energy)
    hold = float(np.clip(1 - s.togo / 8, 0, 1)) if s.since > 8 else 0.0

    # When the beat comes back after a rest it yawns as well, chorus or not
    woke = s.drop
    st["quiet"] = st["quiet"] + beats if drive < 0.7 else st["quiet"]
    st["steady"] = st["steady"] + beats if drive > 0.8 else 0.0
    if st["steady"] > 1 and st["quiet"] > 0:
        woke = woke or st["quiet"] > 6
        st["quiet"] = 0.0
    if woke:
        st["yawn"] = 1.0
    st["yawn"] *= np.exp(-beats / 9)

    # Swimming or looking out at us
    act = (1 if s.since < 32 else (s.scene % 4)) if storm > 0.7 else s.scene % 4
    act = 1 if st["yawn"] > 0.4 else act
    act = 0 if drive < 0.4 else act
    looking = act in (1, 3) and (act == 1 or storm > 0.7)
    if act != st["act"]:
        if looking is False and st["act"] in (1, 3):
            st["way"] = -st["way"]
        st["act"], st["fresh"] = act, 0.6 if woke else 0.0
    st["fresh"] += beats
    come = min(1.0, st["fresh"] / 0.75)

    kick = ear.kick or ear.beat and drive > 0.5
    if kick and drive > 0.4 and (not st["swells"] or st["swells"][-1] > 0.5):
        st["swells"] = st["swells"][-3:] + [0.0]
        st["push"] = 1.0
    st["push"] *= np.exp(-beats / 0.35)
    if ear.snap:
        st["flare"] = 1.0
    st["flare"] *= np.exp(-beats / 0.4)
    if h.note:
        st["spot"], st["glow"] = st["spot"] + 1, 1.0
    st["glow"] *= np.exp(-beats / 0.7)
    fast = 0.07 + drive * (0.09 + 0.42 * st["push"]) * (1.35 if storm > 0.7 else 1.0)
    st["nose"] = (st["nose"] + st["way"] * beats * fast) % 4
    st["paddle"] += beats * (0.9 + 1.5 * drive)
    st["stir"] += beats * (0.25 + 0.5 * drive * ear.rumble)
    st["swells"] = [v + beats for v in st["swells"] if v + beats < 2.2]
    x, y, z, deep, lane = st["x"], st["y"], st["z"], st["deep"], st["lane"]
    fade = alive * (1 - 0.72 * hold)

    # The water: bands of green light wandering over the back and sides of the tank
    q = st["stir"]
    band = np.sin(2.6 * x + 1.7 * np.sin(1.4 * y + q) + 1.3 * q) + np.sin(2.9 * z + 2.2 * y - q)
    web = np.clip(2.6 * band - 3.0, 0, 1) * np.clip(0.25 + 1.6 * deep, 0, 1)
    rgb += c["water"] * (web * fade * (0.30 + 0.55 * drive * (0.4 + ear.rumble)))[:, None]

    if not looking:
        # --- side on, nosing along the glass
        length = 1.25 + 0.30 * drive
        back = (st["way"] * (st["nose"] - st["round"])) % 4.0          # edges behind the nose
        t = back / length
        fat = np.where(t < 1, 0.40 * np.sqrt(np.clip(t * 6 + 0.25, 0, 1)) * np.clip(1.25 - 0.9 * t, 0, 1), 0)
        tail = np.clip(1 - np.abs(back - length * 0.97) / 0.17, 0, 1)
        fat = np.maximum(fat, tail * (0.34 + 0.25 * st["push"]))
        for where, phase, reach in FINS:
            beat = 0.5 + 0.5 * np.sin(st["paddle"] * 2.4 + phase)
            lobe = np.clip(1 - np.square((back - where * length / 1.65) / 0.20), 0, 1)
            fat = np.maximum(fat, lobe * reach * (0.35 + 0.65 * beat + 0.55 * st["flare"]))
        off = st["off"]
        body = np.clip((fat - off) * 16, 0, 1) * come
        swell = np.zeros_like(back)
        for v in st["swells"]:
            swell += np.clip(1.2 - np.abs(back - 1.25 * v) / 0.17, 0, 1) * (1 - 0.3 * v)
        far = np.clip(off * 1.6 - 0.75, 0, 1)                           # the fins are paler than the back
        sheen = (0.30 + 0.30 * drive + 0.65 * swell) * body * st["glass"] * (0.35 + 0.65 * max(drive, 0.35))
        rgb += (c["scale"] + (c["belly"] - c["scale"]) * far[:, None]) * (sheen * fade)[:, None]
        rgb *= s.light
        cell = back * 7.0 + 3.0 * lane
        spots = (np.abs(cell % 1.0 - 0.5) < 0.17) & (t < 0.93) & (off < 0.36)
        mine = (cell.astype(int) + st["spot"]) % 2 == 0
        shine = np.where(mine, 0.35 + 0.75 * st["glow"], 0.35) * (0.55 + 0.45 * h.level)
        eye = np.clip(1.5 - np.abs(back - 0.13) / 0.05, 0, 1) * (off < 0.4)
        chalk = np.maximum(spots * shine, eye) * body * np.maximum(st["glass"], 0.5)
        rgb *= (1 - 0.8 * np.minimum(chalk, 1))[:, None]
        rgb += c["chalk"] * (chalk * alive * (1 - 0.6 * hold) * s.hero_light)[:, None]
        return

    # --- face on. The mouth opens with the kick, and right up to the eyes in a yawn
    face, up = st["face"], (y + 1.3) / 2.6
    gape = 0.16 + 0.34 * st["push"] + 0.14 * ear.rumble + 0.62 * st["yawn"] * min(1.0, st["fresh"] / 1.0)
    st["mouth"] += (gape - st["mouth"]) * (1 - np.exp(-beats / 0.12))
    gape = min(0.86, st["mouth"])
    smile = up + 0.10 * np.cos(2.4 * x)
    mouth = np.clip((gape - smile) * 24, 0, 1) * face
    lips = np.clip(1.5 - np.abs(smile - gape - 0.03) / 0.035, 0, 1) * face
    gum = 0.55 + 0.45 * np.clip(3 * np.sin(30 * (up - gape)), 0, 1)
    rgb += c["coral"] * (mouth * gum * fade * come * (0.55 + 0.40 * st["push"] + 0.3 * st["yawn"]))[:, None]

    # The brow and the cheeks
    brow = np.clip((up - 0.93) * 40, 0, 1) * ~st["corner"] * face * (0.35 + 0.4 * st["push"])
    gill = 0.5 + 0.5 * np.sin(st["paddle"] * 2.4 + 2 * np.sign(x))
    cheek = np.clip((0.10 + 0.10 * gill + 0.16 * st["flare"] - np.abs(up - 0.70)) * 24, 0, 1) * face * (1 - mouth) * st["post"]
    rgb += c["scale"] * ((brow * (0.4 + 0.6 * (np.abs(x) < 0.55)) + cheek * (0.55 + 0.4 * st["flare"])) * fade * come)[:, None]

    # Its body follows through the tank: ribs that run from the back wall towards us
    st["through"] += beats * (0.35 + 0.5 * st["push"])
    rib = (deep * 3.0 + st["through"]) % 1.0
    ribs = np.clip((0.17 - np.abs(rib - 0.5)) * 14, 0, 1) * ~face * np.clip(1.15 - 1.05 * deep, 0, 1)
    rgb += c["scale"] * (ribs * fade * come * (0.40 + 0.40 * ear.rumble))[:, None]
    dots = (np.abs((up * 9 + x * 5 + 3 * lane) % 1.0 - 0.5) < 0.13) * ribs
    rgb *= s.light

    look = np.clip(1.15 - 0.55 * st["yawn"], 0.4, 1)                # squints when it yawns
    eye = st["eye"] * np.clip((y - (1.27 - 0.62 * look)) * 20, 0, 1) * come
    light = eye * (0.50 + 0.50 * max(h.level, st["glow"])) + lips * 0.8 * come + dots * (0.25 + 0.6 * st["glow"])
    rgb += c["chalk"] * (light * alive * (1 - 0.6 * hold) * s.hero_light)[:, None]
