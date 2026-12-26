"""The toy box after lights out. Eight tin soldiers, small brass dots, stand to attention in the
corners and never leave them. A torch creeps round the box: as it nears a post the soldier's shadow
climbs it, boots, coat, a gap for the neck, then the head. When the drop comes the shadows walk off
without their soldiers: a rank of huge violet figures marches round the box, half a side on
every beat, one boot and then the other, hats along the top rail, and full height only as they
cross a post. The bass makes them loom. In the breakdown the torch swings like a pendulum. The second
drop has two torches (the first gets there late), so there are two ranks, violet and rose, marching
through each other.
"""
import numpy as np
from cube_dance.program import Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Toys - Original Mix", "artist": "Eastcolors", "bpm": 175, "seconds": 331}
SWATCHES = {"brass": "#ffae22", "torch": "#ffe0a0", "violet": "#6a14ff", "rose": "#ff1f62"}
PADS = {"about turn": Pad("fire", "violet"), "torch": Pad("hold", "torch")}


def setup(cube):
    at = Place(cube)
    x, z = at.x, at.z
    # How far round the box, 0 to 4, one for each side, whole numbers at the posts
    side = np.where(np.abs(x) >= np.abs(z), np.where(x > 0, 0.5 + z / 2, 2.5 - z / 2),
                    np.where(z > 0, 1.5 - x / 2, 3.5 + x / 2)).astype(np.float32) % 4
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": at, "side": side,
            "up": at.up.astype(np.float32), "tin": np.clip((0.21 - at.gaps.min(axis=1) * 2.6) * 25, 0, 1).astype(np.float32),
            "rank": 0.0, "goal": 0.0, "way": 1, "step": 0, "lamp": 0.0, "loom": 0.0, "salute": 0.0, "scene": -1}


def off(side, where, every=4.0):
    """Signed distance round the box to the nearest of the figures spaced this far apart."""
    return (side - where + every / 2) % every - every / 2


def figure(up, gap, wide, tall, foot):
    """One shadow: a boot on the floor, a coat, a neck of darkness and a head, with hard sides."""
    y = up / max(tall, 0.05)
    trunk = (y > 0.13) & (y < 0.62)
    head = (y > 0.72) & (y < 1.02)
    boot = (y <= 0.13) & (gap * foot > 0)
    width = np.where(head, 0.72 * wide, wide)
    return np.clip((width - np.abs(gap)) * 45, 0, 1) * (trunk | head | boot)


def render(f, rgb):
    st, c = f.state, f.colour
    h, up, side = st["hero"], st["up"], st["side"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st.update(rank=0.0, goal=0.0, way=1, scene=-1, loom=0.0)
    if s.drop:
        st["rank"] = st["goal"] = float(round(st["lamp"]))  # they step off from the posts
        st["way"] = 1
    st["loom"] += (h.level - st["loom"]) * (1 - np.exp(-f.dt / (0.03 if h.level > st["loom"] else 0.14)))
    st["salute"] = 1.0 if h.note or ear.beat else st["salute"] * np.exp(-beats / 0.5)
    loom, storm = st["loom"], s.storm
    march = storm > 0.35 and s.since < 900
    scene = s.scene % 4
    if scene != st["scene"] or f.pad["about turn"].pressed:
        if march and st["scene"] >= 0 and (scene in (1, 3) or f.pad["about turn"].pressed):
            st["way"] *= -1
        st["scene"] = scene
    if ear.beat:
        st["step"] += 1
        st["goal"] += (0.25 if scene == 1 and march else 0.5) * st["way"] * way
    st["rank"] += (st["goal"] - st["rank"]) * (1 - np.exp(-beats / 0.13))
    foot = 1 if st["step"] % 2 else -1
    two = s.drops >= 2 or s.scene >= 3

    # The torch: creeping in the verse, a pendulum in the breakdown, hurrying as a drop comes
    still = s.calm > 8 and not march
    st["lamp"] += way * beats * (0.125 + 0.4 * ear.lift**2 * still + 0.12 * march)
    lamp = st["lamp"]
    if still and ear.lift < 0.02:
        lamp = 1.5 + 1.25 * np.sin(st["lamp"] * 1.6)

    if march:
        every = (0.5 if scene == 1 else 1.0) * (2 if two else 1)
        gap = off(side, st["rank"], every)
        wide = (0.08 if scene == 1 else 0.11) + 0.07 * loom + 0.10 * np.exp(-s.since / 3)
        one = figure(up, gap, wide, 1.0, foot)
        if scene == 2:  # the shadows climb: whole posts of them go up the wall a step at a time
            climb = (up * 1.0 - st["rank"] * st["way"] * 0.5) % 1.0
            one = figure(climb, off(side, 0.0, 1.0), 0.16, 1.0, foot) * (0.35 + 0.65 * loom)
        amount = storm * (0.8 + 0.5 * loom)
        rgb += (one * amount)[:, None] * c["violet"]
        if two:  # the other torch throws the other colour, and it goes the other way
            back = figure(up, off(side, 0.5 - st["rank"], every), wide, 1.0, -foot)
            rgb += (back * amount)[:, None] * c["rose"]
        # A sliver of torchlight behind each figure's heels
        if scene != 2:
            rim = np.abs(gap * st["way"] + wide + 0.045) < 0.022
            rim &= (up < 0.12) | (up > 0.93)
            rgb += (rim * storm * (0.25 + 0.75 * ear.crack))[:, None] * c["torch"]
    else:
        near = off(side, lamp)
        # Every soldier has a shadow on his own post, taller the nearer the torch
        gap = off(side, 0.0, 1.0)
        posts = off(np.arange(4.0), lamp)
        reach = np.clip(1.25 - np.abs(posts) * (0.75 if still else 1.05), 0, 1)
        tall = np.minimum(1.0, reach * (0.85 + 0.35 * loom))
        which = np.rint(side).astype(int) % 4
        lit = np.zeros_like(up)
        for i in np.flatnonzero(tall > 0.12):
            mine = which == i
            lit[mine] = figure(up[mine], gap[mine], 0.16, tall[i], 1 if posts[i] > 0 else -1) * min(1, 2 * reach[i])
        rgb += (lit * alive * (0.5 + 0.6 * loom))[:, None] * (c["rose"] if two and still else c["violet"])
        # The torch itself, a hard spot sliding along the floor and more faintly under the lid
        spot = np.clip((0.17 - np.abs(near)) * 30, 0, 1) * ((up < 0.1) + 0.35 * (up > 0.93))
        rgb += (spot * alive * (0.75 + 0.35 * ear.thump))[:, None] * c["torch"]
    if f.pad["torch"].held:
        rgb += ((np.abs(off(side, st["lamp"])) < 0.3) * 0.8)[:, None] * c["torch"]
    rgb *= s.light

    # The soldiers. They only ever brighten: nothing makes them move.
    glow = (0.35 + 0.65 * st["salute"]) * (0.35 + 0.65 * alive) * s.hero_light
    rgb *= (1 - st["tin"])[:, None]
    rgb += (st["tin"] * glow)[:, None] * c["brass"]
