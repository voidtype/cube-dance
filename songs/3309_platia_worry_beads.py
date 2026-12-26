"""Worry beads in a Greek village square. A string of fat amber beads hangs over the front top beam from an old
man's finger. On each kick he lets two go: they slide over the rail, drop down the right post and click onto
the pile, and every second bar a nervous flick throws the whole string back over to the left. Notes make single
beads glint. Down both sides the other old men have strings too, a row of beads along each beam that moves up one
place on every beat, more of them as the song fills out. Olive leaves stir overhead, and a chalk line of noon light lies on the ground far behind.

In a breakdown the string just hangs across the top and swings. The drop is the string breaking: beads roll
out along the beam, hail down the posts, bounce on the beat and run across the stone floor. After four bars
they thread themselves, one a beat, into a necklace that ticks round the front. Later breaks throw white
beads in with the amber, and that necklace ticks the other way.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "01 FOVOS - Platia", "artist": "", "bpm": 126, "seconds": 192}
SWATCHES = {"amber": "#ff5a00", "honey": "#ffa21c", "chalk": "#fff4e0", "olive": "#7c8a12", "string": "#6a2a08"}
BEADS, GAP, FAT = 12, 0.083, 0.029  # lengths are in beams
NECK = 24


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    # The front as one path: up the left post 0-1, over the top 1-2, down the right post 2-3, back along the floor 3-4
    beam = (np.abs(y) > 0.72) | (np.abs(x) < 0.66)  # the inner strips of a beam sit nearer the middle
    over, under = beam & (y > 0), beam & (y < 0)
    path = np.where(over, 1.5 + x / 2, np.where(under, 3.5 - x / 2, np.where(x < 0, (y + 1) / 2, 2.5 - y / 2)))
    front = np.flatnonzero(z > 0.7)
    posts = [np.flatnonzero((x * sx > 0.66) & (z * sz > 0.7)) for sx, sz in ((-1, 1), (1, 1), (-1, -1), (1, -1))]
    tops = [np.flatnonzero(over & (z * sz > 0.7)) for sz in (1, 1, -1, -1)]
    floors = [np.flatnonzero(under & (z * sz > 0.7)) for sz in (1, 1, -1, -1)]
    # The thread is a single strip along each front beam, the noon light a single strip behind
    thread, noon = [], []
    for sel, out in ((np.abs(y) < 0.72, thread), (y > 0.72, thread)):
        for side in (-1, 1):
            best = None
            for part in cube.runs:
                if part.stop - part.start > 40 and z[part].mean() > 0.7 and sel[part].mean() > 0.9:
                    if out is thread and np.ptp(y[part]) > 0.8 and x[part].mean() * side < 0:
                        continue
                    score = z[part].mean() + 0.3 * at.radius[part].mean()
                    if best is None or score > best[0]:
                        best = (score, part)
            if best:
                out.append(np.arange(best[1].start, best[1].stop))
    for part in cube.runs:
        if part.stop - part.start > 40 and z[part].mean() < -0.6 and y[part].mean() < -0.6 and np.ptp(x[part]) > 0.8:
            noon.append(np.arange(part.start, part.stop))
    sides = np.flatnonzero((np.abs(x) > 0.7) & (np.abs(z) <= 0.7) & (np.abs(y) > 0.7))  # the other men's strings
    leaves = np.flatnonzero((y > 0.72) & (z < 0.7) & ~at.post)
    clump = np.floor((x[leaves] + 1) * 4) * 7.3 + np.floor((z[leaves] + 1) * 4) * 3.1
    return {
        "hero": Hero("lead", 300, 900), "score": Score(), "y": y, "x": x, "front": front, "path": path[front].astype(np.float32),
        "posts": posts, "tops": tops, "floors": floors, "thread": np.unique(np.concatenate(thread)) if thread else front[:0],
        "noon": max(noon, key=lambda i: float(y[i].mean() + z[i].mean())) if noon else front[:0], "leaves": leaves, "clump": clump.astype(np.float32),
        "sides": sides, "row": ((z[sides] + 1) * 2.2).astype(np.float32), "way": np.where(y[sides] > 0, 1.0, -1.0).astype(np.float32),
        "inn": np.clip(0.7 - z[sides], 0, 1.4).astype(np.float32) / 1.4, "slid": 0.0, "slide": 0, "many": 0.0,
        "at": 0.95 - GAP * np.arange(BEADS), "goal": 0.95 - GAP * np.arange(BEADS), "speed": np.zeros(BEADS),
        "flash": np.zeros(BEADS), "tick": 0, "hail": [], "time": 0.0, "thump": 0.0, "whip": 9.0, "turn": 0.0, "goal_turn": 0.0,
        "knock": np.zeros(4), "count": 0, "calm": 0.0, "glint": np.zeros(NECK), "raining": False,
    }


def paint(rgb, idx, gap, fat, amber, core, power):
    """A glass bead: a hard edge, amber round a bright middle."""
    hit = np.flatnonzero(gap < fat)
    if len(hit):
        mid = (gap[hit] < 0.38 * fat)[:, None]
        rgb[idx[hit]] = np.maximum(rgb[idx[hit]], np.where(mid, core, amber) * power)


def render(f, rgb):
    s, c = f.state, f.colour
    h = s["hero"]
    sc = s["score"].follow(f, h)
    ear = sc.ear
    lefts, rights = 0.95 - GAP * np.arange(BEADS), 2.93 - GAP * np.arange(BEADS)
    if f.discontinuity:
        s["hail"].clear()
        s.update(at=lefts.copy(), goal=lefts.copy(), speed=np.zeros(BEADS), flash=np.zeros(BEADS), tick=0, raining=False)
    step = f.dt / sc.span
    alive = min(1.0, 4 * f.energy)
    s["time"] += step
    s["whip"] = min(9.0, s["whip"] + step)
    s["thump"] = 1.0 if ear.beat else float(s["thump"] * np.exp(-step / 0.4))
    fade = float(np.exp(-step / 0.35))
    s["flash"] *= fade
    s["glint"] *= fade
    s["knock"] *= fade
    broken = sc.drops > 0 and sc.storm > 0.5
    late = sc.since % 32 if sc.since < 900 else 0.0
    rain = broken and late < 16
    neck = broken and not rain
    resting = not broken and sc.drive < 0.45
    s["calm"] += (resting - s["calm"]) * (1 - float(np.exp(-step / 1.5)))
    calm = float(s["calm"])
    front, path = s["front"], s["path"]

    # --- the square: leaves above, noon behind
    leaves = s["leaves"]
    if len(leaves):
        sway = np.sin(s["clump"] + 0.35 * s["time"]) + 0.6 * np.sin(1.7 * s["clump"] - 0.21 * s["time"])
        rgb[leaves] += c["olive"] * ((sway > 0.75) * (0.32 * alive * (1 - 0.7 * sc.storm)))[:, None]
    rgb[s["noon"]] += c["chalk"] * (alive * (0.45 + 0.35 * calm) * (1 - 0.6 * sc.storm))
    # The other men's strings: one place on with every beat, coming in from the front as the square fills up
    s["slide"] += bool(ear.beat)
    s["slid"] += (s["slide"] - s["slid"]) * (1 - float(np.exp(-step / 0.10)))
    full = max(sc.drive, 0.35) * (1.0 if sc.drops or sc.opened >= 32 else 0.4 + 0.6 * sc.opened / 32)
    s["many"] += (full - s["many"]) * (1 - float(np.exp(-step / 2.0)))
    off = np.abs((s["row"] - 0.25 * s["way"] * s["slid"]) % 0.5 - 0.25)
    bead = (off < 0.125 + 0.03 * s["thump"]) * (s["inn"] < s["many"] * 1.05)
    glass = np.where((off < 0.05)[:, None], c["honey"], c["amber"])
    rgb[s["sides"]] += glass * (bead * (alive * (0.42 + 0.25 * s["thump"] * sc.drive + 0.15 * sc.storm)))[:, None]
    if not rain:
        rgb[s["thread"]] += c["string"] * (0.55 * alive)
    rgb *= sc.light

    amber, core = c["amber"], c["honey"]
    white = c["chalk"]
    power = alive * sc.hero_light
    # --- the string over the rail
    if not broken:
        if resting:  # it hangs across the top and swings
            goal = 1.5 + 0.19 * (np.arange(BEADS)[::-1] - (BEADS - 1) / 2) + 0.22 * np.sin(np.pi * s["time"] / 8)
            s["at"] += (goal - s["at"]) * (1 - np.exp(-step / 0.8))
            s["speed"][:] = 0.0
            s["tick"], s["goal"] = 0, lefts.copy()
        else:
            if ear.beat:
                k = s["tick"] % 8
                if k < 6:
                    s["goal"][2 * k:2 * k + 2] = rights[2 * k:2 * k + 2]
                elif k == 7:
                    s["goal"], s["whip"] = lefts.copy(), 0.0
                s["tick"] += 1
            way = np.sign(s["goal"] - s["at"])
            s["speed"] = np.where(way != 0, s["speed"] + step * 4.5 * way, 0.0)
            s["speed"] = np.where(s["speed"] * way < 0, 0.0, s["speed"])
            to = s["at"] + s["speed"] * step
            there = (way != 0) & ((s["goal"] - to) * way <= 0)
            s["at"] = np.where(there, s["goal"], to)
            s["speed"][there] = 0.0
            s["flash"][there] = 1.0  # click
        if h.note:
            s["flash"][int(np.clip(h.pitch, 0, 0.999) * BEADS)] = 1.0
        act = 2 if sc.drops or calm > 0.3 else min(2, sc.opened // 16)
        for i in range(BEADS):
            if act == 0 and i % 3 or act == 1 and i % 3 == 2:
                continue  # a short string to begin with
            hot = float(s["flash"][i])
            gap = np.abs(path - float(s["at"][i]))
            paint(rgb, front, gap, FAT * (1 + 0.45 * hot) * (1 + 0.35 * calm), amber + (white - amber) * hot, white if hot > 0.2 else core,
                  power * (0.75 + 0.25 * s["thump"] + 0.3 * hot))
        if s["whip"] < 0.7:  # the flick cracks along the rail
            gap = np.abs(path - (2.0 - 1.6 * s["whip"]))
            rgb[front] += white * ((gap < 0.05) * (path > 1) * (path < 2) * (power * 0.8))[:, None]

    # --- the string breaks
    if sc.drop:
        s["hail"] = [[-0.9 + 0.32 * j, j % 2, j % 3 == 2] for j in range(8)] + [[-0.8 + 0.5 * j, 2 + j % 2, False] for j in range(4)]
        s["knock"][:] = 1.0
        s["count"] = 0
    if rain and ear.beat and not sc.drop:
        s["count"] += 1
        s["hail"] += [[-1.0, 0, s["count"] % 3 == 0], [-1.0, 1, s["count"] % 3 == 1], [-0.75, s["count"] % 2, False]]
        s["hail"].append([-1.0, 2 + s["count"] % 2, False])
    second = sc.drops > 1
    for bead in s["hail"]:
        was, bead[0] = bead[0], bead[0] + step
        t, post = bead[0], bead[1]
        side = -1.0 if post % 2 == 0 else 1.0
        fat = 0.095
        if t < 0:  # out along the beam
            idx, gap = s["tops"][post], None
            gap = np.abs(s["x"][idx] - side * (1 + t))
        elif t < 2.6:  # down the post: it lands on the beat, bounces a beat, then half a beat
            fall = 1 - t * t if t < 1 else 0.36 * (1 - (2 * t - 3) ** 2) if t < 2 else 0.10 * max(0.0, 1 - (4 * t - 9) ** 2)
            idx = s["posts"][post]
            gap = np.abs(s["y"][idx] - (1.88 * fall - 0.9))
            if was < 1 <= t:
                s["knock"][post] = 1.0
        else:  # and away across the floor
            idx = s["floors"][post]
            gap = np.abs(s["x"][idx] - side * (1 - 0.8 * (t - 2.6)))
        pale = second and bead[2]
        dim = alive * min(1.0, max(0.0, (5.0 - t) * 2)) * (1.0 if post < 2 else 0.6)
        paint(rgb, idx, gap, fat, white if pale else amber, white if pale or t < 1 else core, dim * 1.1)
    s["hail"] = [b for b in s["hail"] if b[0] < 5.0][-32:]
    if broken:
        if h.note:  # the notes glint on the stone where the beads land
            s["glint"][int(np.clip(h.pitch, 0, 0.999) * NECK)] = 1.0
        for post in range(4 if rain else 0):
            hit = float(s["knock"][post])
            if hit > 0.05:
                idx = s["floors"][post]
                side = -1.0 if post % 2 == 0 else 1.0
                near = np.abs(s["x"][idx] - side) < 0.28 + 0.75 * (1 - hit)
                rgb[idx] += white * (near * (0.75 * hit * hit * alive))[:, None]

    # --- the necklace threads itself, a bead a beat, and ticks round the front
    if neck:
        if ear.beat:
            s["goal_turn"] += (-1 if second else 1) * 4 / NECK
        s["turn"] += (s["goal_turn"] - s["turn"]) * (1 - float(np.exp(-step / 0.12)))
        have = min(NECK, 10 + int(late - 16))
        slot = ((path - s["turn"]) % 4) * (NECK / 4)
        which = slot.astype(int) % NECK
        gap = np.abs(slot - np.floor(slot) - 0.5) * (4 / NECK)
        hot = s["glint"][which].astype(np.float32)
        there = (which < have) & (gap < 0.046 + 0.02 * hot)
        mid = (gap < 0.018) | (hot > 0.3)
        pale = second & (which % 3 == 0)
        tone = np.where((mid | pale)[:, None], np.where((pale | (hot > 0.3))[:, None], white, core), amber)
        rgb[front] = np.where(there[:, None], tone * (alive * (0.8 + 0.3 * s["thump"])), rgb[front])
