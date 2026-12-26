"""House arrest. An ankle tag with a limit: a dull green picket fence round the floor and one restless white
dot pacing it. At each corner the dot leans on the line, climbing a little further up the post with every beat,
until the corner blips amber and it drops back.

The drop is the dot stepping over. It bolts up the posts and across the top, and the fence leaps after it in
red, always one level late: it slams shut round the top square just as the dot dives down the other side. Every
eight bars the whole chase falls on its side, so the fence snaps across the cube instead of up it. At the second
drop the tag comes off. It's left blinking in a corner, the fence splits into two jaws that keep closing on
where the dot used to be, and the dot runs free with a long tail of footprints.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Home Zone", "artist": "Digitalism", "bpm": 127.98, "seconds": 128}
SWATCHES = {"fence": "#2f7a3a", "alarm": "#ff1408", "blip": "#ff9a00", "dot": "#f4fbff"}
KNOBS = {"fence": Knob(1.0, 0.2, 1.5), "footprints": Knob(1.0, 0, 1.6)}
PADS = {"blip": Pad("fire", "blip")}

PACE = (1, 5, 4, 5, 1, 0, 1, 5)            # floor corners it walks between: mostly the front, never far
RUN = ((5, 4), (7, 2), (3, 4), (1, 2), (0, 4), (2, 2), (6, 4), (4, 2))  # a corner, and beats to the next one
LEVELS = 5


def setup(cube):
    xyz = cube.xyz.astype(np.float32)
    return {
        "hero": Hero("stab", 380, 1500), "score": Score(), "at": Place(cube),
        # The chase standing up, then lying on its side, then on its back
        "ways": [xyz, xyz[:, [2, 0, 1]].copy(), xyz[:, [1, 2, 0]].copy()],
        "corner": np.asarray(cube.corner_xyz, np.float32),
        "beats": 0.0, "steps": [], "last": -1, "fence": [0.0, 0.0], "goal": 0.0, "hop": 0.0, "blip": 0.0,
        "where": 1, "way": 0, "late": [], "snap": 0.0,
    }


def snap(x):
    """A step: quick away, then a wait."""
    return 1 - (1 - min(1.0, max(0.0, x) * 1.8)) ** 3


def chase(corner, beats):
    """Where the dot is on its run, moving in half-beat dashes."""
    lap = beats % 24
    for i, (a, long) in enumerate(RUN):
        if lap < long:
            half = int(lap * 2)
            far = (half + snap(lap * 2 - half)) / (long * 2)
            return corner[a] + (corner[RUN[(i + 1) % 8][0]] - corner[a]) * far
        lap -= long
    return corner[5]


def block(p, at, half):
    """A hard-sided cube of light."""
    d = np.maximum(np.maximum(np.abs(p[:, 0] - at[0]), np.abs(p[:, 1] - at[1])), np.abs(p[:, 2] - at[2]))
    return np.clip((half - d) * 25 + 0.5, 0, 1)


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        st["steps"].clear(), st["late"].clear()
    if s.drop:
        st["beats"], st["last"], st["blip"] = 0.0, -1, 1.0
        st["steps"].clear(), st["late"].clear()
        st["fence"] = [0.0, 0.0]
    st["beats"] += step * (-1 if f.reverse else 0 if f.freeze else 1) * (0.45 + 0.55 * min(1.0, 3 * f.energy))
    if ear.beat:  # keep in step with the beat that's heard
        near = round(st["beats"])
        st["beats"] += (near - st["beats"]) * 0.5
    t = max(0.0, st["beats"])
    st["hop"] = 1.0 if h.note else st["hop"] * np.exp(-step / 0.3)
    st["blip"] = 1.0 if f.pad["blip"].pressed else st["blip"] * np.exp(-step / 0.55)
    st["snap"] *= np.exp(-step / 0.5)
    corner, alive = st["corner"], min(1.0, 0.25 + 3 * f.energy)
    loose = s.drops > 0 and s.calm < 5
    fence = f.knob["fence"]

    if not loose:
        # --- indoors: walk an edge in four steps, then lean on the post at the end of it
        p = st["ways"][0]
        leg, beat = int(t // 8), t % 8
        a, b = corner[PACE[leg % 8]], corner[PACE[(leg + 1) % 8]]
        if beat < 4:
            at = a + (b - a) * (int(beat) + snap(beat % 1)) / 4
            lean = 0.0
        else:
            push = int(beat - 4) + snap(beat % 1)
            lean = push / 4 if beat < 7 else 0.75 * (1 - snap(beat - 7))
            at = b + np.array([0, 1.0 * lean, 0], np.float32)
            if beat >= 7 and st["last"] != leg:
                st["last"], st["blip"], st["where"] = leg, 1.0, PACE[(leg + 1) % 8]
        far = np.abs(p - at).max(axis=1)
        floor = p[:, 1] < -1.2
        picket = (np.floor((p[:, 0] + p[:, 2] + 6) / 0.21).astype(int) % 2 == 0)
        # The line is there all the time, and wakes up where the dot comes close
        glow = (0.34 + 0.75 * np.clip(1.1 - far, 0, 1) ** 2) * floor * picket
        # Pickets stand up out of the corners on the beat, one more each eight bars
        high = -1.3 + 0.32 * (1 + min(2, s.opened // 32)) * (0.35 + 0.65 * ear.thump)
        glow = np.maximum(glow, 0.42 * g.post * (p[:, 1] < high) * s.drive)
        rgb += c["fence"] * (glow * fence * alive * 1.4)[:, None]
        # Over the limit: that corner trips, and the warning runs out along the fence from it
        gone = 1 - st["blip"]
        d = np.abs(p - corner[st["where"]]).sum(axis=1)
        ring = (np.abs(d - 3.2 * gone) < 0.22) * floor
        trip = np.maximum(block(p, corner[st["where"]], 0.34), ring)
        rgb += c["blip"] * (trip * st["blip"] ** 1.3 * 1.2)[:, None]
        size, tail = 0.21 + 0.05 * st["hop"], 3
    else:
        # --- out: the same run, standing up or lying on its side
        way = s.scene % 3 if s.drops < 2 else (s.scene + 1) % 3
        if way != st["way"]:
            st["way"] = way
            st["steps"].clear()
        p = st["ways"][way]
        at = chase(corner, t)
        level = round((float(at[1]) + 1.3) / 2.6 * (LEVELS - 1))
        st["late"].append((t, level))
        while len(st["late"]) > 2 and st["late"][1][0] <= t - 1.5:
            st["late"].pop(0)
        goal = st["late"][0][1] / (LEVELS - 1) * 2.6 - 1.3
        if abs(goal - st["goal"]) > 0.1:
            st["goal"], st["snap"] = goal, 1.0
        st["fence"][0] += (goal - st["fence"][0]) * (1 - np.exp(-step / 0.09))
        top = st["fence"][0]
        up = p[:, 1]
        dash = np.floor((p.sum(axis=1) + 6) / 0.21).astype(int) % 2 == 0
        hit = 0.45 + 0.55 * max(st["snap"], ear.thump * 0.8)
        # Its bars come up behind it, the wire on top is the bright part
        body = (up < top) * dash * (0.26 + 0.30 * ear.thump)
        wire = np.abs(up - top) < 0.11
        if s.drops >= 2:  # two jaws, shutting on nobody
            other = 1.3 - (1.3 + top) * 0.5
            top2 = top + (other - top) * (0.25 + 0.75 * (1 - ear.thump))
            wire = wire | (np.abs(up - max(top2, top + 0.3)) < 0.11)
            body = body * 0.5
        rgb += c["alarm"] * (np.maximum(body, wire * hit) * fence * 1.15)[:, None]
        if s.drops >= 2:  # the tag it left behind
            beat = float(ear.beats % 2 == 0) * ear.thump
            rgb += c["blip"] * (block(st["ways"][0], corner[5], 0.33) * (0.15 + 0.9 * beat))[:, None]
        if s.since < 4:  # stepping over: the line it broke burns amber
            gap = np.abs(p[:, 0] - 1.3) + np.abs(p[:, 2] - 1.3)
            rgb += c["blip"] * ((up < -1.2) * (np.abs(gap - 1.6 * s.since) < 0.35) * np.exp(-s.since / 2) * 1.3)[:, None]
        size, tail = 0.24 + 0.06 * st["hop"], 5 if s.drops < 2 else 14
    rgb *= s.light

    # --- the dot, and the steps it took
    mark = int(t * 2)
    steps = st["steps"]
    if not steps or steps[-1][0] != mark:
        steps.append((mark, at.copy()))
        del steps[:-tail - 1]
    prints = np.zeros(g.n, np.float32)
    for k, (_, was) in enumerate(reversed(steps[:-1])):
        prints = np.maximum(prints, block(p, was, 0.07) * (0.7 * (1 - k / tail)))
    rgb += c["dot"] * (prints * (f.knob["footprints"] * s.hero_light))[:, None]
    me = block(p, at, size * f.size) * s.hero_light
    rgb *= (1 - me)[:, None]
    rgb += c["dot"] * (me * (0.75 + 0.45 * st["hop"]) * alive)[:, None]
