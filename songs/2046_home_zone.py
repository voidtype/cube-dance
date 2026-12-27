"""House arrest. An ankle tag with a limit: a dull green picket fence round the floor and one restless white
dot pacing it. At each corner the dot leans on the line, climbing a little further up the post with every beat,
until the corner blips amber and it drops back. Pickets climb two posts behind it, and in time close over the top
like a gate.

The drop is the dot stepping over. It sprints up a corner and right round the top, and the fence leaps up all four
posts after it in red, always one level late: later it slams shut round the top square just as the dot dives down the other side. Every
eight bars the whole chase falls on its side, so the fence snaps across the cube instead of up it. At the second
drop it comes home: a white and yellow burst runs down the posts from the top corner while the red races back up
them, and the tag comes off. It's left blinking in a corner, the fence splits into two jaws that keep closing on
where the dot used to be, and the dot runs free with a long tail of footprints.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Home Zone", "artist": "Digitalism", "bpm": 127.98, "seconds": 128}
SWATCHES = {"fence": "#2f7a3a", "alarm": "#ff1408", "blip": "#ff9a00", "yellow": "#ffd21a", "dot": "#f4fbff"}
KNOBS = {"fence": Knob(1.0, 0.2, 1.5), "footprints": Knob(1.0, 0, 1.6)}
PADS = {"blip": Pad("fire", "blip")}

PACE = (1, 5, 4, 5, 1, 0, 1, 5)            # floor corners it walks between: mostly the front, never far
RUN = ((5, 4), (7, 2), (3, 4), (1, 2), (0, 4), (2, 2), (6, 4), (4, 2))  # a corner, and beats to the next one
LEVELS = 5
OUT = (7, 3, 2, 6, 7)                      # round the top, once it's up there
HOME = (5, 1, 0, 4, 5)                     # and round the floor, once it's down again


def setup(cube):
    xyz = cube.xyz.astype(np.float32)
    # Round the top square from the corner it comes up at, and the way from there to every light
    turn = np.arctan2(xyz[:, 0], xyz[:, 2]) / (2 * np.pi)
    gate = []
    for a, b in ((1, 3), (5, 7), (3, 7)):    # only the pickets of it
        idx, along = cube.route(a, b)
        on = (along * 10) % 1.0 < 0.55
        gate.append((idx[on], along[on].astype(np.float32)))
    dash = np.floor((xyz.sum(axis=1) + 6) / 0.21).astype(int) % 2 == 0
    return {
        "round": ((0.125 - turn) % 1.0 * 4).astype(np.float32), "rail": xyz[:, 1] > 0.98,
        "from": (np.abs(xyz - np.sign(cube.corner_xyz[7]) * 1.3).sum(axis=1) / 2.6).astype(np.float32),
        "gate": gate, "dash": dash, "floor": xyz[:, 1] < -1.2,
        "picket": np.floor((xyz[:, 0] + xyz[:, 2] + 6) / 0.21).astype(int) % 2 == 0, "race": 0.0, "nth": 0,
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


def times_out(track, heard):
    """Which drop this is. The deck knows it even if the song was joined halfway, otherwise it's what was heard."""
    if track is None or track.elapsed is None or not track.phrases:
        return heard
    kinds = [""] + [q.kind for q in track.phrases]
    return max(heard, sum(q.kind == "chorus" and was != "chorus" and q.time < track.elapsed + 0.5
                          for q, was in zip(track.phrases, kinds)))


def dash_round(corner, start, ring, beats):
    """The first four beats of a drop: a post in one beat, then an edge every three quarters."""
    if beats < 1:
        return corner[start] + (corner[ring[0]] - corner[start]) * (1 - (1 - max(0.0, beats)) ** 3)
    leg = min(3.999, (beats - 1) / 0.75)
    i = int(leg)
    return corner[ring[i]] + (corner[ring[i + 1]] - corner[ring[i]]) * (leg - i)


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
    st["race"] += step * 1.5
    if s.drop:
        st["nth"] = times_out(f.track, s.drops)
    nth = st["nth"]
    hush = 1.0 if s.togo > 4 or f.freeze else 0.25  # hold its breath for the bar before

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
        far = np.maximum(np.maximum(np.abs(p[:, 0] - at[0]), np.abs(p[:, 1] - at[1])), np.abs(p[:, 2] - at[2]))
        floor, picket = st["floor"], st["picket"]
        # The line is there all the time, and wakes up where the dot comes close
        glow = (0.72 + 0.75 * np.clip(1.1 - far, 0, 1) ** 2) * floor * picket
        # Pickets stand up out of the corners on the beat, one more each eight bars
        high = -1.3 + 0.32 * (1 + min(2, s.opened // 32)) * (0.35 + 0.65 * ear.thump)
        glow = np.maximum(glow, 0.80 * g.post * (p[:, 1] < high) * s.drive)
        # Two posts of it go on up, a picket at a time, and then it shuts over the top like a gate
        tall = min(1.0, 0.45 + s.opened / 90) - 0.10 * (1 - ear.thump)
        for idx, along in st["gate"][:2]:
            glow[idx] = np.maximum(glow[idx], 0.85 * (along < tall))
        if s.opened > 40:
            idx, along = st["gate"][2]
            near = np.minimum(along, 1 - along) < min(0.5, (s.opened - 40) / 40)
            glow[idx] = np.maximum(glow[idx], 0.85 * near)
        rgb += c["fence"] * (glow * fence * alive * 1.6)[:, None]
        # Over the limit: that corner trips, and the warning runs out along the fence from it
        gone = 1 - st["blip"]
        d = sum(np.abs(p[:, k] - corner[st["where"]][k]) for k in range(3))
        ring = (np.abs(d - 3.2 * gone) < 0.22) * floor
        trip = np.maximum(block(p, corner[st["where"]], 0.34), ring)
        rgb += c["blip"] * (trip * st["blip"] ** 1.3 * 1.2)[:, None]
        size, tail = 0.21 + 0.05 * st["hop"], 3
    elif s.since < 4 and s.drops:
        # --- the drop itself. Every post at once
        p, since, first = st["ways"][0], s.since, nth % 2 == 1
        st["way"], st["late"], st["fence"][0], st["goal"] = 0, [], 1.3, 1.3
        up, rail, around = p[:, 1], st["rail"], st["round"]
        lit = 0.80 + 0.35 * ear.thump
        if first:                       # it sprints up and round the top, the red comes up after it, one level late
            at = dash_round(corner, 5, OUT, since)
            top = -1.3 + 2.7 * np.clip((since + 0.12) / 0.5, 0, 1)
            dash = (up * 2.0 - st["race"] * 1.5) % 1.0 < 0.62
            red = g.post * (up < top) * np.where(up > top - 0.5, 1.0, dash) * lit
            passed = (since - 1) / 0.75 - 0.35
            red = np.maximum(red, rail * (around < passed) * (0.7 + 0.3 * ear.thump))
            floor = (up < -1.2) * np.exp(-since / 1.2)
            rgb += c["alarm"] * (np.minimum(1.1, red) * fence)[:, None] + c["blip"] * floor[:, None]
        else:                           # it comes home: down from the top corner, with the red racing the other way
            at = dash_round(corner, 7, HOME, since)
            far, front = st["from"], 0.35 + 1.15 * since
            burst = (far < front) * np.clip(1 - (front - far) / 1.1, 0, 1)
            burst *= (g.post | rail) * np.exp(-since / 5)
            back = (far * 3.0 + st["race"] * 1.5) % 1.0 < 0.55
            red = (g.post | rail) * back * lit * (burst < 0.25)
            rgb += c["alarm"] * (red * fence)[:, None]
            white = burst > 0.62
            rgb += (np.where(white[:, None], c["dot"], c["yellow"]) * burst[:, None])
        size, tail = 0.30, 8
    else:
        # --- out: the same run, standing up or lying on its side
        way = s.scene % 3 if nth < 2 else (s.scene + 1) % 3
        if way != st["way"]:
            st["way"] = way
            st["steps"].clear()
        p = st["ways"][way]
        at = chase(corner, t if nth % 2 or s.since > 900 else max(0.0, t - 4))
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
        dash = st["dash"]
        hit = 0.45 + 0.55 * max(st["snap"], ear.thump * 0.8)
        # Its bars come up behind it, the wire on top is the bright part
        body = (up < top) * dash * (0.38 + 0.34 * ear.thump)
        wire = np.abs(up - top) < 0.11
        if nth >= 2:  # two jaws, shutting on nobody
            other = 1.3 - (1.3 + top) * 0.5
            top2 = top + (other - top) * (0.25 + 0.75 * (1 - ear.thump))
            wire = wire | (np.abs(up - max(top2, top + 0.3)) < 0.11)
            body = body * 0.5
        red = np.maximum(body, wire * hit)
        if way == 0:  # along the top there's always some of it running
            run = (st["round"] * 2.5 + st["race"] * (0.4 if nth < 2 else -0.4)) % 1.0
            red = np.maximum(red, st["rail"] * (run < 0.34) * (0.40 + 0.35 * ear.thump))
        rgb += c["alarm"] * (red * fence * 1.15)[:, None]
        if nth >= 2:  # the tag it left behind
            beat = float(ear.beats % 2 == 0) * ear.thump
            rgb += c["blip"] * (block(st["ways"][0], corner[5], 0.33) * (0.15 + 0.9 * beat))[:, None]
        size, tail = 0.24 + 0.06 * st["hop"], 5 if nth < 2 else 14
    rgb *= s.light * hush

    # --- the dot, and the steps it took
    mark = int(t * 2)
    steps = st["steps"]
    if not steps or steps[-1][0] != mark:
        foot = block(p, at, 0.07)
        on = np.flatnonzero(foot)
        steps.append((mark, on, foot[on]))
        del steps[:-tail - 1]
    prints = np.zeros(g.n, np.float32)
    for k, (_, on, foot) in enumerate(reversed(steps[:-1])):
        prints[on] = np.maximum(prints[on], foot * (0.7 * max(0.0, 1 - k / tail)))
    rgb += c["dot"] * (prints * (f.knob["footprints"] * s.hero_light))[:, None]
    me = block(p, at, size * f.size) * s.hero_light
    rgb *= (1 - me)[:, None]
    rgb += c["dot"] * (me * (0.75 + 0.45 * st["hop"]) * alive)[:, None]
