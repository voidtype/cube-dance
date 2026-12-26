"""A petrified boy. Rough grey blocks stand on the front corner of the cube, and warm clay climbs
from his feet a block at a time while the voice sings, then sinks back each time it's cut off.
When the beat is on he's a giant astride the front: both posts are his legs, the top rail his
shoulders, and he rocks stiffly from foot to foot. The drop fills him to the head and he takes four
heavy steps. After that he keeps setting and breaking loose, and in the second drop the joints
between the stones split open with cold light.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Ezra", "artist": "Flume", "bpm": 179.98, "seconds": 217}
SWATCHES = {"stone": "#8c9cb4", "clay": "#e2491a", "ochre": "#ff9a3c", "breath": "#ffe2b8", "split": "#2fe0c8"}
PER = 6.5  # blocks per half edge
LOUD = 0.10  # softer than this and he is small


def setup(cube):
    p = Place(cube)
    pos = np.stack((p.x, p.y, p.z), 1)
    axis = np.abs(pos).argmin(axis=1)
    along = pos[np.arange(p.n), axis] + 1.0
    walk = along * PER + cube.rng.random(12)[p.edge]
    brick = p.edge * 16 + np.clip(walk.astype(int), 0, 15)
    count = np.maximum(np.bincount(brick, minlength=192), 1)
    mid = [np.bincount(brick, v, minlength=192) / count for v in (p.x, p.up, p.z)]
    bx, up, bz = mid
    front = bz > 0.7
    post = np.bincount(brick, np.abs(p.x) > 0.7, minlength=192) / count > 0.9
    post &= np.abs(bz) > 0.7
    joint = walk % 1.0 < 0.17
    return {"score": Score(), "hero": Hero("voice", 380, 1100), "brick": brick, "joint": joint,
            "bx": bx, "up": up, "bz": bz, "front": front, "post": post,
            "shade": cube.rng.random(192), "rng": cube.rng,
            "clay": 0.1, "lean": 0.0, "foot": 1.0, "step": 9.0, "grow": 0.0, "heat": np.zeros(192),
            "fresh": np.zeros(192), "chip": np.zeros(192), "snare": 0.0, "loud": 0.0, "falls": 0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["heat"][:] = st["fresh"][:] = st["chip"][:] = 0
        st.update(clay=0.1, lean=0.0, step=9.0, grow=0.0)
    ease = lambda n: 1 - np.exp(-beats / n)
    alive = min(1.0, 3 * f.energy)
    bx, up, bz, shade = st["bx"], st["up"], st["bz"], st["shade"]
    busy = max(s.drive, s.storm)
    # In a hushed intro he's still a boy: only real weight makes a giant of him
    wave = f.audio.wave
    if wave is not None and len(wave) > 32:
        loud = float(np.sqrt(np.square(np.asarray(wave).mean(axis=1)).mean()))
        st["loud"] += (loud - st["loud"]) * ease(3.0)
    else:
        st["loud"] = 0.3
    size = np.clip((st["loud"] - LOUD) / 0.04, 0, 1) if s.since > 16 else 1.0
    st["grow"] += (busy * size - st["grow"]) * ease(1.0)
    if s.drop:
        st["falls"] += 1
    grow = st["grow"]
    scene = s.scene % 4 if busy > 0.5 else 0

    # The clay: the voice lifts it, a cut lets it fall, a snare knocks some off
    top = 0.50 + 0.28 * s.drive + 0.30 * s.storm
    if s.since < 8:
        st["clay"] = 1.12
    else:
        st["clay"] += beats * (0.34 * h.level if h.on else -0.24)
        if h.note:
            st["clay"] += 0.09
    if ear.snap:
        st["snare"] = 1.0
        if s.since > 8:
            st["clay"] -= 0.10
        if scene == 2:
            st["chip"][st["rng"].random(192) < 0.35] = 1.0
    st["snare"] *= np.exp(-beats / 0.8)
    st["chip"] *= np.exp(-beats / 0.9)
    st["clay"] = float(np.clip(st["clay"], 0.06 + 0.22 * grow, top if s.since >= 8 else 1.12))

    # Stiff steps, one every two beats: a foot goes up, then lands
    st["step"] += beats
    if s.drop or ear.beat and ear.beats % 2 == 0 and grow > 0.4:
        st["foot"] *= -1.0
        st["step"] = 0.0
    foot, step = st["foot"], st["step"]
    st["lean"] += (foot * grow * (0.20 + 0.16 * s.storm) - st["lean"]) * ease(0.22)
    line = st["clay"] + st["lean"] * bx * np.where(st["front"], 1.0, 0.8)

    # Who is he? One post on his own, a giant across the front with the beat
    right = st["front"] & st["post"] & (bx > 0)
    body = np.where(right, 1.0, st["front"] * grow)
    walk = st["post"] & ~st["front"]
    # His weight is on one side of the cube: leg, half the floor, half the shoulders
    weight = bx * foot > -0.12
    body = np.maximum(body, 0.8 * (~st["front"] & (np.abs(bx) > 0.7) & weight) * s.storm)
    lifted = (bx * foot < 0) & (up < 0.30) & (step < 1.1) & (grow > 0.4) & st["post"]

    full = (up < line) & (body > 0.05) & ~lifted
    rail = st["front"] & ~st["post"]
    if grow > 0.4 and s.since > 1.5:
        if scene == 0:    # rocks from one side to the other
            full &= weight | (st["post"] & (up < 0.42))
        elif scene == 1:  # strides: the arm swings against the leg
            full &= np.where(up > 0.8, bx * foot < 0.12, weight)
        elif scene == 2:  # breaks up: every snare knocks blocks out of all of him
            full &= True
        else:             # stamps: two legs like pistons, nothing between them
            full &= ~rail | (np.abs(bx) > 0.75)
    full = full & (st["chip"] < 0.45)
    new = full & (st["heat"] < 0.25)
    st["fresh"][new] = 1.0
    st["fresh"] *= np.exp(-beats / 0.7)
    st["heat"] += (full - st["heat"]) * np.where(full, ease(0.10), ease(0.45))
    heat = st["heat"] * body

    # Everything is drawn a block at a time
    stone = (0.16 + 0.34 * (shade > 0.4) * shade) * body * (1 - st["heat"]) * (shade > 0.22)
    stone = stone * (0.8 + 0.7 * st["snare"] * (up > 0.75) * grow)
    art = c["stone"] * stone[:, None]
    warm = np.clip(1.2 - 1.5 * np.abs(up - line), 0, 1) * (0.4 + 0.6 * shade)
    art = art + (c["clay"] * (1 - 0.6 * warm)[:, None] + c["ochre"] * (0.6 * warm)[:, None]) * (heat * (0.42 + 0.45 * shade))[:, None]
    art += c["ochre"] * (st["fresh"] * heat * 0.6)[:, None]
    # The stamp: his foot lands and a shock runs out along the floor
    floor = up < 0.16
    out = np.hypot(bx - 0.95 * foot, bz - 0.95)
    shock = floor * np.clip(1 - np.abs(out - 1.15 * step) / 0.34, 0, 1) * np.exp(-step / 1.6)
    art += c["breath"] * (shock * grow * (0.75 + 0.5 * s.storm))[:, None]
    kick = ear.thump * grow * (up < 0.36) * st["front"] * (bx * foot > 0.6)
    art += c["ochre"] * (0.8 * kick)[:, None]
    art *= s.light * (0.3 + 0.7 * alive)

    # The voice glows along the edge the clay has reached
    edge = np.clip(1.4 - np.abs(up - np.minimum(line, 0.97)) / 0.075, 0, 1) * (body > 0.6) * ~lifted
    art += c["breath"] * (edge * (0.12 + 1.0 * h.shine * h.level) * alive * s.hero_light)[:, None]
    rgb += (art[st["brick"]] * (~st["joint"])[:, None]).astype(np.float32)

    # Second time round the joints split open
    if st["falls"] % 2 == 0 and st["falls"] and s.storm > 0.05:
        crack = (st["front"] | walk) * (0.35 + 0.9 * st["snare"]) * s.storm * s.light
        rgb += (c["split"] * crack[:, None])[st["brick"]] * st["joint"][:, None]
