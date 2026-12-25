"""A tape that keeps running back to its first frame. One corner is the start of the picture.

Every note is recorded there as a hard bar of light that travels away along the frame. At the
end of each take the tape rewinds: colours turn cold, the whole picture is sucked back along
its own edges into that corner, newest and oldest together, and begins again reaching further.
The intro therefore starts as a stub on three edges and earns the cube a take at a time, led by
one whole edge a bar that steps outward and runs home again.
The breakdown is one very long rewind: a ball around that corner shrinks a tick on every beat, and
what is left of the picture, one turning sheet, survives only inside it. The drop begins again in
three hard steps, the corner's own edges in white, the ring of six in gold, the far three in red,
and the fourth beat yanks it all home in cold green. Then grooves play three beats forward and one
back, like a hand on a record, and every eight bars it begins again from another corner. The second
drop has two starting points in opposite corners: their pictures collide in the ring, pass through
each other, and later two sheets turn against one another and burn gold where they cross.
"""
from itertools import permutations

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, slab, turned

API = 1
SONG = {"title": "Begin Again", "artist": "Mat Zo", "bpm": 124, "seconds": 452}
SWATCHES = {"play": "#ff4a12", "gold": "#ffb01f", "bone": "#fff1d2", "back": "#00d8b0", "deep": "#1238ff"}
KNOBS = {"notes": Knob(1.0, 0, 1.5), "grooves": Knob(1.0, 0.1, 1.2), "backspin": Knob(1.0, 0, 1.8)}
PADS = {"rewind": Pad("hold", "back"), "again": Pad("fire", "bone")}
HOMES = (5, 3, 0, 6)  # where a take starts, one after another through the drop


def setup(cube):
    p = cube.xyz01.astype(np.float32)
    away, ways, gaps = [], [], []
    for corner in cube.corner_xyz:
        d = np.where(corner > 0, 1 - p, p)
        away.append(d.sum(axis=1))  # edges walked from this corner, 0 to 3
        gaps.append(np.linalg.norm(cube.xyz - corner, axis=1).astype(np.float32))
        ways.append([np.flatnonzero((d[:, a] >= d[:, b] - 0.09) & (d[:, b] >= d[:, c] - 0.09)) for a, b, c in permutations(range(3))])
    return {"hero": Hero("lead", 300, 900), "score": Score(), "xyz": cube.xyz,
            "away": away, "ways": ways, "gaps": gaps, "marks": [], "count": 0, "home": HOMES[0],
            "tape": 0.0, "arm": 0.0, "reach": 1.0, "zoom": 0.0, "cold": 0.0, "take": -1, "thump": 0.0, "burst": 9.0, "punch": 1.0, "held": 0.0, "within": 0.0}


def bar(d, head, tail):
    """A hard-ended bar from tail to head, in edges."""
    lo, hi = min(head, tail), max(head, tail)
    return np.clip((d - lo) / 0.03, 0, 1) * np.clip((hi - d) / 0.03, 0, 1)


def add(rgb, light, tone):
    """Most lights are off, so only touch the ones that aren't."""
    on = np.flatnonzero(light)
    rgb[on] += np.outer(light[on], tone)


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["marks"].clear()
        st.update(zoom=0.0, cold=0.0, take=-1, burst=9.0)
    ease = lambda slow: 1 - np.exp(-beats / slow)
    alive = min(1.0, 4 * f.energy)
    storm, calm = s.storm > 0.5, s.calm > 6 and s.since > 4
    st["thump"] = 1.0 if ear.beat else st["thump"] * np.exp(-beats / 0.35)
    st["burst"] += beats
    if s.drop or f.pad["again"].pressed:
        st.update(burst=0.0, punch=1.0)

    # --- the tape: which take, how far it reaches, which way it runs
    n = ear.beats - s._began
    take, inside = n // 32, n % 32
    second = s.drops >= 2
    new = take != st["take"] or s.drop
    if new:
        st["take"] = take
        if storm:
            st["home"] = HOMES[(take + second) % 4]
            st["marks"].clear()
            st["zoom"] = 0.35 if s.drop else 0.0
            if not s.drop and inside == 0:
                st.update(burst=0.0, punch=0.75)  # every eight bars it begins again
    rewinding = f.pad["rewind"].held or s.togo < 3.5 and s.since > 8 or inside >= 30 and n > 8 and not calm
    held = f.pad["rewind"].held
    st["held"] = st["held"] + beats if held else 0.0
    pull = storm and inside % 4 == 3
    back = rewinding or pull or calm
    st["cold"] += (back - st["cold"]) * ease(0.12)
    if calm:
        goal = 0.25 + 2.35 * min(1.0, s.togo / 24)
    else:
        goal = min(3.1, 2.2 + 0.45 * take) if storm and s.drops < 2 else 3.1 if storm else min(3.0, 1.0 + 0.4 * max(0, take))
    st["reach"] += (goal - st["reach"]) * ease(1.5)
    st["zoom"] += ((0.0 if rewinding else 1.0) - st["zoom"]) * ease(0.55 if rewinding else 0.45)
    rate = -0.12 if calm else -1.5 * k["backspin"] if rewinding or pull else 0.75 if storm else 0.3
    if f.freeze:
        rate = 0.0
    st["tape"] += rate * beats
    st["arm"] += rate * beats * 0.9
    reach = st["reach"] * st["zoom"]
    home = st["home"]
    d = st["away"][home]
    far = 3 - d
    warm, cold = 1 - st["cold"], st["cold"]
    ink = c["play"] * warm + c["deep"] * cold
    edge = c["gold"] * warm + c["back"] * cold

    # --- beginning again: three hard steps out, one long pull home
    t = st["burst"]
    if held:  # by hand, at any moment: solid lengths of tape hauled home, one every two beats
        head = 3.6 * (1 - st["held"] / 2 % 1.0)
        add(rgb, bar(d, head, head - 0.8), c["back"])
        if second and storm:
            add(rgb, bar(far, head, head - 0.8) * 0.8, c["deep"])
    elif t < 4:
        lo, hi = ((0, 1.3), (1, 2), (1.6, 3.1))[int(t)] if t < 3 else (2 - 3 * (t - 3), 3 - 3 * (t - 3))
        tone = (c["bone"], c["gold"], c["play"], c["back"])[int(t)]
        size = st["punch"] * (1 - 0.35 * (t % 1.0))
        if second:  # the same from the opposite corner, and they collide in the ring
            one, two = ((d < 1.0, far < 1.0), (np.abs(d - 1.5) < 0.5,) * 2, (far < 1.0, d < 1.0),
                        (np.abs(d - 1.5) < 0.9 * (4 - t),) * 2)[int(t)]
            if t < 1 or 2 <= t < 3:
                add(rgb, one * size, c["bone"] if t < 1 else c["play"])
                add(rgb, two * size, c["gold"] if t < 1 else c["back"])
            else:
                add(rgb, one * size, c["bone"] if t < 2 else c["back"])
        else:
            add(rgb, ((d >= lo) & (d < hi)) * size, tone)
    # --- the drop: grooves pressed outward, dragged back
    elif s.storm > 0.42:  # never in the intro, which keeps to its notes
        hit = np.exp((4 - t) / 3) * st["punch"]  # the first grooves are pressed deeper
        room = 1 - 0.45 * h.shine * (1 - hit)
        power = min(1.0, (s.storm - 0.4) / 0.5) * k["grooves"] * room * (0.75 + 0.25 * st["thump"])
        near = np.minimum(d, far) if second else d
        limit = min(reach, 1.52) if second else reach
        turn = (near * (1.0 if second else 0.667) - st["tape"] * 0.667) % 1.0
        groove = (turn < 0.33 + 0.2 * hit) * (near < limit)
        lip = (turn > 0.25 + 0.2 * hit) * groove
        if s.scene % 2 == 1:
            # the stylus: a thick sheet through the start corner, so grooves only sound under it
            p = turned(st["xyz"], yaw=st["arm"], roll=1.1)
            face = slab(p, 0.6)
            sheet = face < 0
            if second:  # another sheet turns against it
                other = slab(turned(st["xyz"], yaw=-st["arm"], roll=-0.9), 0.35)
                both = (np.maximum(face + 0.25, other) < 0) * power
                add(rgb, both, c["gold"])
                add(rgb, ((other < 0) & (face >= 0) & (turn > 0.5)) * power * 0.8, c["back"] * warm + c["play"] * cold)
                sheet = sheet & (both == 0)
            groove, lip = groove * sheet, lip * sheet
            add(rgb, (np.abs(face) < 0.035) * (near < limit) * power * 0.8, edge)
        add(rgb, groove * power * 0.8, ink)
        add(rgb, lip * power, edge)
    # the front of the picture as it opens or is pulled in
    if 0.02 < st["zoom"] < 0.94 and t >= 4:
        front = bar(d, reach, max(0, reach - 0.16))
        if second and storm:
            front = np.maximum(front, bar(3 - d, reach, max(0, reach - 0.16)))
        add(rgb, front * alive, edge)
    if calm:  # the picture going home, a tick on every beat
        tick = np.floor(s.calm) + min(1.0, 4 * (s.calm % 1.0))
        gap = st["gaps"][home]
        size = min(4.5 * (1 - tick / 64 % 1.0), 4.5 * s.togo / 32)
        rim = np.abs(gap - size) < 0.07
        if s.calm > 64:  # and later an older one inside it
            rim |= np.abs(gap - 4.5 * ((0.5 - tick / 64) % 1.0)) < 0.05
        sheet = (slab(turned(st["xyz"], yaw=st["arm"], roll=1.1), 0.2) < 0) & (gap < size)
        add(rgb, (sheet & ~rim) * 0.5 * alive, c["back"] * 0.4 + c["deep"] * 0.6)
        add(rgb, (rim & ~sheet) * alive, c["deep"])
        add(rgb, (rim & sheet) * alive, c["gold"])
    elif not storm:  # the kick only shakes the first frame
        size = 0.10 + 0.22 * st["thump"] * s.drive
        add(rgb, (d < size) * 0.7 * alive, ink)
        add(rgb, (np.abs(d - reach + 0.03) < 0.03) * 0.8 * alive, ink)  # how far this take has got
    st["within"] = 0.0 if ear.beat else min(0.99, st["within"] + beats)
    if not storm and not held:
        # the leader: one whole edge a bar, drawn outward from the first frame, and every fourth
        # bar run home cold. A second runs two bars behind it, round the other side, so one of them
        # is always near. In the breakdown both only run home.
        steps = 3 if calm else min(3, 1 + max(0, take))
        way = int(n // 16) % 6
        for w, late in ((way, 0), (5 - way, 2))[:1 if take < 1 and not calm else 2]:
            bars = ((n % 16 + st["within"]) / 4 + late) % 4
            if calm or bars >= 3:
                head = (steps + 1) * (1 - (bars / 4 if calm else bars - 3))
                tail, tone = head - 1, c["back"]
            else:
                tail = int(bars) % steps
                head, tone = tail + min(1.0, 0.25 + 3 * (bars % 1.0)), ink
            path = st["ways"][home][w]
            lit = bar(d[path], head, tail) * alive * (0.6 if calm else 0.6 + 0.3 * st["thump"] * s.drive)
            rgb[path] = np.maximum(rgb[path], np.outer(lit, tone))
    rgb *= s.light

    # --- the notes on the tape
    if h.note:
        st["count"] += 1
        way = (st["count"] * 5 + int(h.pitch * 6)) % 6
        start = np.clip(h.pitch, 0, 1) * max(0.0, st["reach"] - 0.75)
        st["marks"].append([way, start, 0.0, 0.0, second and storm and st["count"] % 2])
        del st["marks"][:-(9 if storm else 5 if calm else min(7, 3 + max(0, take) // 2))]
    glow = s.hero_light * k["notes"]
    for i, m in enumerate(st["marks"]):
        newest = i == len(st["marks"]) - 1
        m[2] += beats
        m[3] += (-0.10 if calm else rate if not rewinding else 0.0) * beats
        place = (m[1] + m[3]) * st["zoom"]
        length = (0.75 if storm or calm else 0.5) if newest else 0.30
        fade = np.exp(-max(0.0, m[2] - 1) / (9.0 if calm else 5.0))
        if place > 3 or place + length < 0 or fade < 0.04:
            continue
        there = home ^ 7 if m[4] else home
        path = st["ways"][there][m[0]]
        lit = bar(st["away"][there][path], place, place + length)
        if not storm and not calm:
            lit *= st["away"][there][path] < reach  # nothing is recorded past the end of this take
        path, lit = path[lit > 0], lit[lit > 0]
        if newest:
            power = max(h.shine, 0.35) * (0.65 + 0.35 * h.level)
            tone = c["bone"] * max(0.0, 1 - m[2] / 3) + edge * min(1.0, m[2] / 3)
        else:
            power, tone = 0.34 * fade, edge
        lit *= glow * power
        rgb[path] = rgb[path] * (1 - 0.9 * np.minimum(lit, 1))[:, None] + np.outer(lit, tone)
    # the first frame: the point everything returns to, the last light left before a drop
    dot = d < 0.09 + 0.10 * h.level
    add(rgb, dot * max(0.25, h.level) * alive * s.hero_light, c["bone"])
    np.clip(rgb, 0, 1, out=rgb)
