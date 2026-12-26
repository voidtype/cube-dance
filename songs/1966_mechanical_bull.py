"""A mechanical bull in a roadside bar. One thick saddle-brown slab with brass-stitched edges bucks on a
hidden post in the middle of the cube, so the front posts show it tipping nose down, tail up: a kick
throws it up, a snare twists it. A brass rider clings on top of one front post with an arm thrown back that
waves with the singer. Red crash mat on the floor rail, turquoise neon ropes along the top. The chorus
turns the dial to full: on every snare the slab whips through half a turn and rakes the whole front, the
rider flies along the ropes to the other side, the corner he hits lights up, and he climbs straight back
on. Later the bull grows horns, two slabs crossed and scissoring, then spins without stopping.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "You Shook Me All Night Long", "artist": "AC/DC", "bpm": 128.29, "seconds": 210}
SWATCHES = {"saddle": "#b83a06", "hide": "#5a1602", "brass": "#ffc23a", "mat": "#ff0a1e", "rope": "#00d8c0"}


def setup(cube):
    at = Place(cube)
    front, back = at.z > 0.75, at.z < -0.75
    return {"hero": Hero("voice", 400, 1500), "score": Score(), "at": at, "xyz": np.asarray(cube.xyz, np.float32),
            "front": front, "face": np.where(front, 1.0, np.where(back, 0.16, 0.5)).astype(np.float32),
            "roof": (at.y > 0.78) & front, "floor": (at.y < -0.78) & ~back, "side": np.abs(at.x) > 0.78,
            "roll": 0.0, "tip": 0.0, "pitch": 0.0, "nose": 0.0, "high": 0.0, "spin": 0.0, "goal": 0.0, "yaw": 0.0, "turn": 0.0,
            "way": 1.0, "n": 0, "rider": 1.0, "from": 1.0, "fly": 9.0, "land": 0.0, "wild": 0.0, "thump": 0.0,
            "stab": 0.0, "arm": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    g, h = st["at"], st["hero"]
    s = st["score"].follow(f, h)
    ear, b = s.ear, dt / s.span
    if f.discontinuity:
        st.update(goal=0.0, spin=0.0, fly=9.0, wild=0.0)
    alive, drive = min(1.0, 3.5 * f.energy), s.drive
    x, y, face, front = g.x, g.y, st["face"], st["front"]

    def ease(name, to, beats):
        st[name] += (to - st[name]) * (1 - np.exp(-b / beats))

    out = s.since < 24 or s.storm > 0.6
    scene = int(s.scene) % 4 if out else -1
    near = float(np.clip(1 - s.togo / 8, 0, 1)) if s.togo < 90 else 0.0
    ease("wild", float(out), 0.1 if s.since < 3 else 2.0)
    wild = st["wild"]
    st["fly"] += b

    # --- the machine -------------------------------------------------------------------
    power = (0.35 + 0.65 * drive) * (1 - 0.6 * near * (1 - wild))
    st["thump"] = 1.0 if ear.beat else st["thump"] * np.exp(-b / 0.4)
    throw = False
    if ear.beat:
        st["n"] += 1
        st["tip"] = (0.40 if st["n"] % 2 else -0.40) * power
        st["nose"] = -st["nose"] if abs(st["nose"]) > 0.1 else 0.35
        if st["n"] % 16 == 0:
            st["way"] = -st["way"]
        throw = out and st["n"] % 2 == 0 or not out and drive > 0.5 and st["n"] % 16 == 0
    if s.drop:
        throw, st["n"] = True, 0
    if throw:
        if out and scene != 2:
            st["goal"] += np.pi * st["way"]
        if st["fly"] > 1.2:
            st["from"], st["rider"], st["fly"] = st["rider"], -st["rider"], 0.0
    if ear.snap and drive > 0.4:
        st["turn"] = 0.45 * (1 if st["n"] % 4 < 2 else -1)
    if scene == 2:
        st["goal"] += b * np.pi / 2 * st["way"]
    ease("spin", st["goal"], 0.22)
    ease("roll", st["tip"], 0.13)
    ease("pitch", st["nose"] * power, 0.15)
    ease("yaw", st["turn"], 0.15)
    ease("high", 0.0 if st["thump"] < 0.55 else 0.42 * power, 0.10 if st["thump"] > 0.55 else 0.3)
    lean = st["roll"] + st["spin"]
    centre = (0.0, -0.18 * (1 - wild) + st["high"] * (1 - 0.5 * wild), 0.0)
    half = 0.36 + 0.24 * wild - 0.10 * near * (1 - wild)

    def hide(roll, thick):
        p = turned(st["xyz"], yaw=st["yaw"], pitch=st["pitch"], roll=roll, at=centre)
        off = np.abs(p[:, 1])
        return np.clip((thick - off) * 30, 0, 1), np.clip(1.4 - np.abs(off - thick + 0.05) * 22, 0, 1)

    body, stitch = hide(lean, half)
    if scene == 1:                                       # horns: a second slab, crossing the first
        more, seam = hide(-lean + 0.9, half * 0.6)
        body, stitch = np.maximum(body, more), np.maximum(stitch * (1 - more), seam * (1 - body))
    k = alive * face
    warm = 0.55 + 0.30 * st["thump"] * drive + 0.65 * wild
    rgb += c["saddle"] * (body * k * warm)[:, None]
    rgb += c["brass"] * (stitch * k * (0.40 + 0.35 * wild + 0.25 * ear.crack))[:, None]
    # its shadow side: the posts between slab and mat keep a low leather glow
    rgb += c["hide"] * ((1 - body) * (y < centre[1]) * st["side"] * k * (0.40 + 0.2 * ear.rumble))[:, None]

    # --- the ring -------------------------------------------------------------------------
    clear = 1 - body
    mat = st["floor"] * clear * face
    squash = np.clip((0.35 + 0.65 * st["thump"] * power + 0.4 * ear.rumble * drive - np.abs(x)) * 10, 0, 1)
    rgb += c["mat"] * (mat * squash * alive * (0.40 + 0.35 * st["thump"] * drive))[:, None]
    # Two ropes pluck with the guitars: each half of the top rail in turn, knotted into three
    ease("stab", 1.0 if ear.snap else 0.0, 0.03 if ear.snap else 0.6)
    knots = np.abs((x * 1.5 + 0.25 * st["n"]) % 1.0 - 0.5) < 0.36
    turn = np.where(x * (1 if st["n"] % 2 else -1) > 0, 1.0, 0.45)
    rgb += c["rope"] * (st["roof"] * clear * knots * turn * alive * (0.30 + 0.55 * st["stab"] * drive))[:, None]
    rgb *= s.light

    # --- the rider -------------------------------------------------------------------------------
    shine = alive * s.hero_light * (0.75 + 0.35 * h.level * h.shine)
    ride = float(np.clip(0.10 + centre[1] + np.tan(np.clip(st["roll"], -0.6, 0.6)) * st["rider"] + half, -0.7, 0.72))
    go = st["fly"]
    if go < 1.0:                                          # through the air, along the ropes
        spot = st["from"] + (st["rider"] - st["from"]) * go
        man = np.clip((0.26 - np.abs(x - spot)) * 20, 0, 1) * (y > 0.70) * front
        behind = (spot - x) * np.sign(st["rider"] - st["from"])
        streak = np.exp(-np.maximum(behind, 0) / 0.4) * (behind > 0) * (y > 0.78) * front
        rgb += c["brass"] * (streak * shine * 0.6)[:, None]
        st["land"] = 1.0
    else:                                                  # into the corner, then down and back on
        st["land"] *= np.exp(-b / 0.5)
        down = min(1.0, (go - 1.0) / 0.6)
        seat = 0.95 + (ride - 0.95) * down
        mine = (np.sign(x) == st["rider"]) & st["side"] & front
        man = np.clip((0.19 - np.abs(y - seat)) * 24, 0, 1) * mine
        # one arm thrown back: a thin line above him, waving
        ease("arm", 0.22 + 0.30 * h.level * h.shine + 0.18 * st["thump"] * drive, 0.12)
        arm = np.clip((y - seat - 0.20) * 24, 0, 1) * np.clip((seat + 0.20 + st["arm"] - y) * 24, 0, 1) * mine
        rgb *= 1 - 0.85 * np.maximum(man, arm)[:, None]
        rgb += c["brass"] * (arm * shine * 0.6 * down)[:, None]
        hit = (np.sign(x) == st["rider"]) & g.corner & (y > 0) & front
        rgb += c["rope"] * (hit * st["land"] * alive * 0.9)[:, None]
    rgb *= 1 - 0.9 * man[:, None]
    rgb += (c["brass"] * 0.7 + 0.4) * (man * shine * 1.2)[:, None]
