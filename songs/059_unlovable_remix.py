"""Something pink is hiding in a thorn hedge, and it wants out. It's the bass: each growl pushes three
solid pink arms out of one corner of the cube, and on the last beat of the bar woven green stems with
pale thorns race in along the edges, bite the arms back and shut the corner. It tries another corner.

Four ideas. HIDING: pink is solid, stems are a broken weave, so you can always tell which is winning.
STRANGLE: stems only ever move towards the pink. ESCAPE: the pink makes a run for it along the edges
with a stem on its heels. THE ONE: late in the song the pink stops hiding and the thorns are what's left.
The intro is one stem drawing itself round a black cube, a notch a kick, sprouting spurs. In a breakdown
only the bud breathes in its corner. On the drop the pink bursts from its corner to the far one, edge by
edge, holds on there, and the hedge follows and shuts it in. Later drops open from two corners and nothing
follows.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, inside

API = 1
SONG = {"title": "Unlovable Remix", "artist": "Habstrakt/Unlovable", "bpm": 126, "seconds": 199}
SWATCHES = {"pink": "#ff1470", "blush": "#ff8fb4", "stem": "#10a030", "thorn": "#d8ff9a"}
KNOBS = {"pink": Knob(1.0, 0.3, 1.5), "hedge": Knob(1.0, 0.2, 1.5)}
PADS = {"burst": Pad("fire", "pink"), "strangle": Pad("hold", "stem")}
LOOP = (0, 1, 3, 2, 6, 7, 5, 4)             # corners, each one edge from the next
SPURS = ((0, 2), (3, 7), (6, 4), (5, 1))    # the edges the loop misses
HIDES = (5, 2, 4, 3, 7, 0, 6, 1)            # where the pink tries, never next to the last place


def setup(cube):
    at, p = Place(cube), cube.xyz
    # Along the frame, the way to a corner is the sum of the three axes. 1 is one edge.
    way = np.abs(p[:, None] - cube.corner_xyz[None]).sum(axis=2) / np.abs(cube.corner_xyz[0, 0] * 2)
    way = np.maximum(way - 0.04, 0).astype(np.float32)
    axis = np.abs(p).argmin(axis=1)
    rows = np.arange(cube.n)
    u = p[rows, axis] / 2.6 + 0.5
    off = np.abs(p) - np.median(np.abs(p).max(axis=1))
    a, b = off[rows, (axis + 1) % 3], off[rows, (axis + 2) % 3]
    turn = np.arctan2(b, a) / (2 * np.pi)
    weave = ((turn + 3 * u + 0.13 * at.edge) % 1.0 < 0.58).astype(np.float32)
    thorn = ((u * 5 + 0.37 * at.edge) % 1.0 < 0.13).astype(np.float32)
    trail = np.full(cube.n, 99.0, np.float32)
    for i, start in enumerate(LOOP):
        idx, along = cube.route(start, LOOP[(i + 1) % 8])
        trail[idx] = np.minimum(trail[idx], i + along)
    for start, end in SPURS:                # a spur starts when the stem has gone by
        idx, along = cube.route(start, end)
        trail[idx] = np.minimum(trail[idx], LOOP.index(start) + 1 + along * 1.5)
    return {"hero": Hero("bass", 60, 320), "score": Score(), "way": way, "weave": weave, "thorn": thorn,
            "trail": trail, "grown": 0.0, "goal": 0.0, "reach": 0.0, "push": 0.0, "shut": 0.0, "try": 0,
            "beats": 0, "last": 0, "burst": 99.0, "kick": 0.0, "run": [0, 1], "ran": 0.0, "turn": 0.0,
            "glow": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, step, way = s.ear, dt / s.span, st["way"]
    if f.discontinuity:
        st.update(grown=0.0, goal=0.0, reach=0.0, push=0.0, shut=0.0, burst=99.0, run=[0, 1], ran=0.0)
    alive = min(1.0, 3 * f.energy)
    drive = s.drive
    early = s.drops == 0                    # until the pink has burst out once, the stem has the cube
    storm = s.storm * (not early or s.opened > 72)
    free = s.drops >= 2 or (s.drops >= 1 and s.scene >= 6)
    scene = (4, 5, 2)[s.scene % 3] if free else (0, 1, 2, 3, 2, 1)[s.scene % 6]

    st["burst"] += step
    if s.drop or f.pad["burst"].pressed:
        st.update(burst=0.0, beats=0, shut=0.0, reach=0.9)
    if ear.beat:
        st["kick"] = 1.0
        if not s.drop:
            st["beats"] += 1
        if drive > 0.4:
            st["goal"] += 0.25
        if st["beats"] % 4 == 0:            # a new bar, a new corner
            st["try"] += 1
            st["reach"] = 0.15
    st["kick"] *= np.exp(-step / 0.35)
    beat = st["beats"] % 4
    shutting = (beat == 3 and storm > 0.3 and not free) or f.pad["strangle"].held
    st["shut"] += (shutting - st["shut"]) * (1 - np.exp(-step / 0.18))
    if h.note:
        st["push"] = 1.0
    st["push"] *= np.exp(-step / 0.3)
    want = (0.22 + 0.17 * min(beat, 2) + 0.35 * h.level + 0.15 * st["push"]) * (1 - st["shut"])
    st["reach"] += (want - st["reach"]) * (1 - np.exp(-step / (0.07 if want > st["reach"] else 0.3)))
    st["glow"] += (h.level - st["glow"]) * (1 - np.exp(-step / 0.15))
    reach, shut = st["reach"], st["shut"]
    heat = 0.6 + 0.4 * st["glow"] + 0.25 * st["push"]
    home = HIDES[st["try"] % 8]
    green, pale, pink, tip = (np.zeros(f.cube.n, np.float32) for _ in range(4))

    def rod(m, a, b):
        return np.clip((m - a) * 40, 0, 1) * np.clip((b - m) * 40, 0, 1)

    def flower(corner, r, light=1.0):
        m = way[:, corner]
        pink[:] = np.maximum(pink, np.clip((r - m) * 40, 0, 1) * light)
        tip[:] = np.maximum(tip, rod(m, r - 0.07, r) * light * min(1.0, r * 5))

    def strangle(corner, r, length, light=1.0):
        m = way[:, corner]
        band = rod(m, r + 0.03, r + 0.03 + length)
        green[:] = np.maximum(green, band * light)
        pale[:] = np.maximum(pale, rod(m, r + 0.03, r + 0.10) * light)   # the teeth at the front

    # --- before and after: one stem that draws itself, a notch a kick ------------------
    st["grown"] += (st["goal"] - st["grown"]) * (1 - np.exp(-step / 0.12))
    bare = (1 - storm) * max(drive, 0.75 * early) * alive
    st["goal"] += step * 0.2 * (drive <= 0.4) * alive
    if bare > 0.02:
        head, t = st["grown"] % 13, st["trail"]    # it feeds on its own tail: about four edges of it
        on, front = (t < head) & (t > head - 3.5), rod(t, head - 0.12, head)
        green[:] = np.maximum(green, on * bare * (0.45 + 0.4 * st["kick"]))
        pale[:] = np.maximum(pale, front * bare)
        if s.opened > 28:                   # a first glimpse, at the end of every other bar
            seen = np.clip(st["push"] + 0.3 * h.level, 0, 1) * (st["beats"] % 8 >= 6)
            flower(home, 0.28 * seen, bare)
            green *= way[:, home] > 0.34 * (seen > 0.05)

    # --- the bud alone ---------------------------------------------------------------
    rest = (1 - drive) * alive * min(1.0, s.calm / 3)
    if rest > 0.02 and early:               # it only peeps out, and the thorns snap over it
        peep = s.calm % 8
        if peep > 5:
            flower(7, 0.42 * np.sin(np.pi * min(1.0, (peep - 5) / 2.5)), rest)
            green *= way[:, 7] > 0.5
            strangle(7, 0.45 - 0.42 * max(0.0, peep - 6.5) / 1.5, 0.3, rest)
    elif rest > 0.02:
        breath = 0.30 + 0.10 * np.sin(s.calm * np.pi / 4) + 0.12 * h.level
        flower(7, breath, rest * 0.8)
        strangle(7, 3.0 - min(2.55, s.calm / 14), 0.35, rest * 0.7)

    # --- the fight -------------------------------------------------------------------
    burst = st["burst"]
    if burst < 7 and free:
        # This time it comes from two far corners at once, and nothing drives it back
        m = np.minimum(way[:, 7], way[:, 0])
        front = 0.45 + 0.27 * burst
        pink[:] = np.maximum(pink, rod(m, front - 0.5, front))
        tip[:] = np.maximum(tip, rod(m, front - 0.1, front))
        green[:] = np.maximum(green, rod(m, front + 0.05, front + 0.3))
    elif burst < 7:
        # Out to the far corner, where it holds on, until the hedge follows it there and shuts it
        m = way[:, 7]
        front = 0.8 + 0.75 * burst
        left = 1.0 - 0.36 * max(0.0, burst - 4.2)
        pink[:] = np.maximum(pink, rod(m, min(front - 0.95, 2.0), front) * (way[:, 0] < left if burst > 3 else 1))
        tip[:] = np.maximum(tip, rod(m, front - 0.12, front))
        if burst > 3:
            strangle(0, max(left, 2.6 - 1.3 * (burst - 3)), 1.0)
        else:                               # torn thorns left behind it
            green[:] = np.maximum(green, 0.7 * (m < front - 1.0) * st["thorn"])
    elif storm > 0.03:
        if scene == 0:                      # one corner tries, the stems shut it
            flower(home, reach, storm)
            strangle(home, reach + 0.35 * (1 - shut), 0.55 + 0.5 * shut, storm)
        elif scene == 1:                    # it moves about behind the hedge, seen through the gaps
            st["turn"] += step * np.pi / 8
            a = st["turn"]
            d = ball(f.cube.xyz - 1.15 * np.array([np.cos(a), 0.9 * np.sin(1.5 * a), np.sin(a)], np.float32),
                     0.62 + 0.65 * reach)
            near = inside(d - 0.45, 0.02)
            seen = inside(d) * (1 - st["weave"] * (0.5 + 0.5 * shut))
            pink[:] = np.maximum(pink, seen * storm)
            green[:] = np.maximum(green, near * storm * 0.8 * (seen < 0.3))
        elif scene == 2:                    # it runs, and a stem runs after it
            st["ran"] += step * (0.7 + 0.6 * h.level)
            while st["ran"] >= 1:
                st["ran"] -= 1
                here, was = st["run"][-1], st["run"][-2]
                turns = [here ^ b for b in (4, 2, 1) if here ^ b != was]
                st["run"] = (st["run"] + [turns[int(f.cube.rng.integers(2))]])[-6:]
            path = st["run"]
            for back, (a, b) in enumerate(zip(path[-2::-1], path[:0:-1])):
                idx, along = f.cube.route(a, b)
                gone = st["ran"] + back - along      # edges since its nose went by
                long = 0.45 + 0.75 * reach
                np.maximum.at(pink, idx, rod(gone, 0, long + 0.8 * free) * storm)
                np.maximum.at(tip, idx, rod(gone, 0, 0.09) * storm)
                np.maximum.at(green, idx, rod(gone, long + 0.08, 3.4) * storm * (not free))
                np.maximum.at(pale, idx, rod(gone, long + 0.08, long + 0.18) * storm * (not free))
        elif scene == 3:                    # two corners at once, one opens as the other's shut
            other = home ^ 7
            swap = beat % 2
            flower(home, reach * (1.15 if swap == 0 else 0.3), storm)
            flower(other, reach * (1.15 if swap else 0.3), storm)
            strangle(home, 0.12 if swap else reach * 1.15 + 0.1, 0.45, storm)
            strangle(other, reach * 1.15 + 0.1 if swap else 0.12, 0.45, storm)
        else:                               # nothing holds it now
            m = way[:, home]
            ring = rod(m, 1.0, 2.0)         # the six edges between two far corners, a crown
            if scene == 4:
                pink[:] = np.maximum(pink, ring * storm * (st["trail"] * 2 % 1 < 0.35 + 0.6 * reach))
                strangle(home, -0.03, 0.75 - 0.6 * reach, storm)
            else:                           # it opens to the far side, and the hedge backs away
                flower(home, 0.3 + 1.1 * reach, storm)
                strangle(home, 0.5 + 1.3 * reach, 0.35, storm)

    # Solid pink, broken green. Where they meet, pink is in front.
    clear = 1 - np.clip(pink, 0, 1)
    stem = green * st["weave"] * (0.8 + 0.5 * st["kick"]) * (1 - 0.3 * st["glow"])
    spike = np.maximum(green * st["thorn"] * (0.35 + 0.5 * st["kick"] + 0.4 * shut), pale)
    rgb += c["stem"] * (stem * clear * f.knob["hedge"] * s.light)[:, None]
    rgb += c["thorn"] * (spike * clear * 0.8 * f.knob["hedge"] * s.light)[:, None]
    bright = f.knob["pink"] * s.hero_light * alive
    rgb += c["pink"] * (pink * heat * bright)[:, None]
    rgb += c["blush"] * (tip * (0.35 + 0.5 * st["push"]) * bright)[:, None]
    f.light("burst", c["pink"], 0.2 + 0.8 * st["glow"])
