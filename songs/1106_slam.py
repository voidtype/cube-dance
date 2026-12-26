"""A steel door, a tidy desk and one terrible draught. In the quiet the door that fills the front stands
ajar on its hinge post, sodium light leaning through the gap, with paper stacked square in the bottom corners.
Every kick slams it: the slab shuts across the front and its outline is knocked clean through the cube.
Snares throw the paper up in hard white oblongs. It changes hinges every eight bars and is torn off
them for one stretch of the first drop. On the second it never goes back, and tumbles through the frame."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, box, inside, skin, turned

API = 1
SONG = {"title": "Slam", "artist": "Pendulum", "bpm": 174.0, "seconds": 344}
SWATCHES = {"iron": "#4d6a86", "paper": "#f4f7ff", "sodium": "#ff7a08", "rust": "#7a1c04"}
H = 1.35


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz.T.astype(np.float32)
    flat = np.abs(cube.xyz).argmin(axis=1)
    along = cube.xyz[np.arange(cube.n), flat] / (2 * H) + 0.5
    # paper blows up the posts, and out from the middle of every rail
    way = np.where(flat == 1, 1.0, np.where(along > 0.5, 1.0, -1.0))
    front = z > 0.9
    # eight places for the hero's sheet, hopping about the front frame
    spots = np.array([[-1, -.45], [1, .45], [-.45, 1], [.45, -1], [1, -.45], [-1, .45], [.45, 1], [-.45, -1]]) * 1.15
    sheets = []
    for a, b in spots:
        wide, tall = (0.42, 0.62) if abs(a) > abs(b) else (0.62, 0.42)
        sheets.append((np.abs(x - a) < wide) & (np.abs(y - b) < tall) & front)
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "at": g, "x": x, "y": y, "z": z,
            "u": (along * 6 * way).astype(np.float32), "table": cube.rng.random((12, 64)).astype(np.float32),
            "pace": (0.8 + 0.5 * cube.rng.random(12))[g.edge].astype(np.float32), "front": front,
            "sheets": sheets, "ajar": 0.35, "hit": 9.0, "blow": 0.0, "gust": 0.0, "hop": 0, "side": 0,
            "tumble": np.zeros(3), "near": np.where(front, 1.0, 0.45).astype(np.float32), "lift": 0.0, "power": 0.0, "burst": 0.0}


def door(s, side, ajar):
    """The slab swung about one of four hinges, and how far round from shut each light is."""
    x, y, z = s["x"], s["y"], s["z"]
    a = (x, -x, y, -y)[side] + H              # metres from the hinge, across the front
    d = H - z                                 # metres behind the front
    c, n = np.cos(ajar), np.sin(ajar)
    along, off = a * c + d * n, d * c - a * n
    slab = (off > -0.5) & (off < 0.40) & (along > -0.2)
    gap = (off <= -0.02) & (a > 1.9) & (off > -1.2)
    return slab, gap & ~slab


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    if f.discontinuity:
        st.update(ajar=0.35, hit=9.0, gust=0.0, burst=0.0)
    alive = min(1.0, 3 * f.energy)
    st["power"] += (max(s.drive, s.storm) - st["power"]) * (1 - np.exp(-dt / 0.25))
    power = st["power"]
    loose = (s.drops >= 2 or s.scene % 4 == 2) and power > 0.45
    y, z, front = st["y"], st["z"], st["front"]

    # --- the hits
    st["hit"] += beats
    if ear.kick and st["hit"] > 0.45:
        st["hit"] = 0.0
        if s.scene % 4 == 1 or s.scene % 4 == 3:
            st["side"] += 1
    if ear.snap:
        st["gust"] = 1.0
    if s.drop:
        st["burst"], st["hit"] = 1.0, 0.0
    st["gust"] *= np.exp(-beats / 0.5)
    st["burst"] *= np.exp(-beats / 5)
    side = {0: 0, 1: st["side"] % 2, 2: 0, 3: st["side"] % 4}[s.scene % 4] if power > 0.4 else 0

    # --- the door: shut by a kick, eased open again by the draught
    if power > 0.4:
        goal = 0.0 if st["hit"] < 0.42 else 0.30 + 0.55 * ear.rumble
        quick = 0.05 if goal == 0 else 0.35
    else:
        goal, quick = 0.22 + 0.14 * np.sin(f.t * 0.7) + 0.35 * h.level, 1.2
    st["ajar"] += (goal - st["ajar"]) * (1 - np.exp(-beats / quick))
    if loose:
        st["tumble"] += np.array([0.42, 0.27, 0.16]) * beats * (0.55 + 1.3 * ear.thump)
        yaw, pitch, roll = st["tumble"]
        p = turned(f.cube.xyz, yaw, pitch, roll)
        far = box(p, 1.75, 1.75, 0.34)
        slab, gap = inside(far, 0.02), skin(far - 0.08, 0.10)
        gap = gap * (1 - slab)
    else:
        slab, gap = door(st, side, st["ajar"])
    knock = np.exp(-st["hit"] / 0.35)
    loud = 0.16 + 0.84 * power + 0.75 * (1 - power) * f.energy  # a breakdown is dim and swells with the sound
    steel = (0.17 + 0.03 * power + 0.70 * knock * power) * alive * loud
    rgb += c["iron"] * (slab * steel)[:, None]
    rgb += c["sodium"] * (gap * alive * loud * (0.40 + 0.25 * ear.rumble + 0.25 * power))[:, None]

    # the outline, knocked through from front to back
    if power > 0.3 and st["hit"] < 1.1:
        gone = np.clip(1 - np.abs(z - (1.3 - 3.0 * st["hit"])) / 0.24, 0, 1) > 0.25
        rgb += c["paper"] * (gone * power * alive * (0.75 - 0.45 * min(1, st["hit"])))[:, None]

    # --- paper: a squared stack in each bottom corner, or all of it in the air
    tidy = 1 - np.clip(power * 1.8 - 0.3, 0, 1)
    if tidy > 0.01:
        st["lift"] += (h.level - st["lift"]) * (1 - np.exp(-beats / 0.5))
        high = -0.35
        leaves = (y < high) & ((y * 7.4) % 1.0 < 0.66) & f.cube.posts | (y < -0.9) & ((y * 7.4) % 1.0 < 0.66) & f.cube.corners
        top = np.abs(y - (high + 0.18 + 1.1 * st["lift"])) < 0.09
        rgb += c["paper"] * ((leaves * 0.38 + top * f.cube.posts * (0.35 + 0.5 * st["lift"])) * tidy * alive * loud
                             * np.where(front, 1.0, 0.45))[:, None]
    st["blow"] += beats * (0.35 + 2.6 * st["gust"] + 2.5 * st["burst"]) * (0.2 + 0.8 * power)
    if power > 0.15:
        u = st["u"] - st["blow"] * st["pace"]
        cell = np.floor(u)
        pick = st["table"][st["at"].edge, cell.astype(int) % 64]
        many = (0.15 + 0.15 * st["gust"] + 0.30 * st["burst"] + 0.05 * (s.scene % 4)) * power
        sheet = (pick < many * st["near"]) & (u - cell < 0.74)
        rgb[sheet] = c["paper"] * (alive * power * (0.62 + 0.38 * st["gust"]))
    rgb *= s.light

    # --- the hero: one big sheet at a time, slapped on to the front frame
    if h.note:
        st["hop"] += 1
    glow = np.clip(h.level * 1.3 - 0.2, 0, 1) * np.exp(-h.since / (1.6 * s.span)) * alive * s.hero_light
    if glow > 0.02:
        on = st["sheets"][st["hop"] % 8]
        rgb[on] = rgb[on] * (1 - glow) + (c["paper"] if power < 0.4 else c["sodium"]) * glow
    np.clip(rgb, 0, 1, out=rgb)
