"""How metal bends, one row at a time. The frame is a perfect crystal of long gunmetal dots, lit in ranks that
march along it with the kick, and one half-row that doesn't belong is wedged into one half of it, glowing raw copper.
Every shove of the bass makes that fault swap places with its neighbours, so it ripples across, and when it leaves
the far side that half of the cube has moved over by one.

Intro: once the drums are in, every bass note tears a copper fault down the full length of a front post or rail.
Quiet parts: one fault glides through, slowly, with the dots bending round it and the two halves just out of line.
Drop: a whole swarm of faults goes through at once and the upper cube slides off the lower and hangs there,
stepped, with the posts it left behind gone dark. Each bass hit shears it again, the kick swells every
dot, and the snare strikes one slab raw copper from end to end, then the other. Every eight bars the slip
plane turns: a cut deck of three slabs, two halves passing like lifts, and so on. The second drop starts
from the sideways cut and slides further.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Shift (with IMANU)", "artist": "Noisia", "bpm": 172.0, "seconds": 259}
SWATCHES = {"gunmetal": "#3f76b0", "copper": "#ff5210", "raw": "#ff8438", "steel": "#cfe4f5"}

HALF = 1.35
A = 2.7 / 12  # the lattice: twelve dots to an edge
# which way the cut faces, which way it slides, where it is cut, and which way each slab goes
PLANES = [(1, 0, (0.0,), (-1, 1)),
          (1, 2, (-0.45, 0.45), (1, -1, 1)),
          (0, 1, (0.0,), (1, -1)),
          (2, 0, (-0.45, 0.45), (-1, 1, -1))]


class Weight:
    """Whether the song is heavy right now. ``hit`` is True on the beat it gets heavy."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.loud = self.slow = self.peak = 0.0
        self.big = self.hit = False
        self.low, self.since, self.ready = 0.0, 99.0, 0.0

    def hear(self, f, s):
        w, dt, beats = f.audio.wave, f.dt, f.dt / s.span
        now = float(np.sqrt(np.square(np.asarray(w).mean(axis=1)).mean())) if w is not None and len(w) > 31 else 0.2 * f.energy
        self.loud += (now - self.loud) * (1 - np.exp(-dt / 0.5))
        self.slow += (self.loud - self.slow) * (1 - np.exp(-dt / 11))
        self.peak = max(self.loud * 0.97, self.peak * np.exp(-dt / 400), 1e-3)
        self.since += beats
        up = self.loud > 1.35 * self.slow and self.loud > 0.75 * self.peak and s.opened > 40
        song = f.track  # mixed in part way through: loud and past the opening is enough
        late = bool(song and song.duration and (song.elapsed or 0) > 0.25 * song.duration)
        up = up or late and s.opened > 12 and s.ear.drive > 0.8 and self.loud > 0.8 * self.peak
        self.ready = 2.0 if up else self.ready - beats
        self.hit = s.drop or (self.ready > 0 and self.since > 40 and s.ear.beat)
        if self.hit:
            self.big, self.since, self.low = True, 0.0, 0.0
        self.low = self.low + beats if self.loud < 0.58 * self.peak else 0.0
        if self.low > 3 and self.since > 16:
            self.big = False
        return self


def setup(cube):
    p = cube.xyz.astype(np.float32)
    along, q = np.zeros(cube.n, int), np.zeros(cube.n, np.float32)
    for run in cube.runs:
        size = np.ptp(p[run], axis=0)
        along[run] = size.argmax()
        q[run] = p[run, size.argmax()]
    solid = np.ones(cube.n, np.float32)
    solid[cube.diagonals] = 0.0  # the crossed lacing stays dark, so the corners look like dots as well
    return {"hero": Hero("bass"), "score": Score(), "weight": Weight(), "p": p, "xyz": tuple(p.T), "along": along, "q": q, "plain": solid,
            "faults": [], "slip": np.zeros(3), "to": np.zeros(3), "plane": 0, "hits": 0, "heat": 0.0,
            "swarm": 9.0, "swarms": 0, "flash": 0.0, "strike": 0.0, "tears": [], "tear": 0, "struck": 0, "scene": -1, "off": 0, "quiet": 0.0}


def ear_snap(s):
    """A snare, but not on top of the drop itself."""
    return s.ear.snap and s.since > 1


def tears(st, h, s, off, beats, x, y, z):
    """Each bass note rips one front beam from end to end in copper. How bright that makes every light."""
    if h.note and max(s.drive, s.ear.drive) > 0.3 and not off and (not st["tears"] or st["tears"][-1][0] > 0.45):
        st["tears"] = st["tears"][-2:] + [[0.0, st["tear"] % 4]]
        st["tear"] += 1
    out = np.zeros_like(x)
    for one in st["tears"]:
        one[0] += beats
        upright, side = ((True, -1), (False, 1), (True, 1), (False, -1))[one[1]]
        beam = (z > 0.98) & ((x if upright else y) * side > 0.98)
        run = (y if upright else x) * (side if one[1] % 2 else -side) / (2 * HALF) + 0.5  # 0-1 along it
        behind = 1.25 * one[0] / 0.6 - run
        out = np.maximum(out, beam * (behind > 0) * np.float32(np.clip((1.5 - one[0]) * 2, 0, 1)))
    st["tears"] = [one for one in st["tears"] if one[0] < 1.5]
    return out


def turn(st, plane):
    st["plane"], st["faults"] = plane % 4, []
    st["slip"][:] = st["to"][:] = 0


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    w = st["weight"]
    if f.discontinuity:
        w.reset()
        turn(st, 0)
        st.update(tears=[], swarm=9.0, swarms=0, scene=-1, heat=0.0, flash=0.0)
    w.hear(f, s)
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    big = w.big
    loose = not big or not s.drops  # until the first real drop, and in the quiet parts
    st["quiet"] += ((s.drive < 0.5 and not big) - st["quiet"]) * (1 - np.exp(-beats / 2))
    quiet = st["quiet"] = float(st["quiet"])

    # --- which way it is cut ---
    scene = int(w.since // 32) if big else 100 + s.opened // 64
    if w.hit:
        turn(st, 0 if st["swarms"] % 2 == 0 else 2)
        st["off"], st["swarm"], st["swarms"], st["scene"] = st["plane"], 0.0, st["swarms"] + 1, 0
    elif scene != st["scene"]:
        turn(st, st["off"] + scene if big else (0, 1)[scene % 2] if scene >= 100 else 0)
        st["scene"], st["flash"] = scene, 1.0
    st["swarm"] += beats
    N, D, cuts, ways = PLANES[st["plane"]]
    n, d = st["p"][:, N], st["p"][:, D]
    slab = (n > cuts[0]).astype(int)
    if len(cuts) > 1:
        slab += n > cuts[1]
    count = len(cuts) + 1
    ways = np.array(ways, float)

    # --- the bass shoves ---
    st["heat"] = float(st["heat"] * np.exp(-beats / 0.45))
    st["flash"] = float(st["flash"] * np.exp(-beats / 0.6))
    busy = max(float(big), float(np.clip((s.drive - 0.5) / 0.3, 0, 1)) * min(1.0, 1.2 * w.loud / w.peak) * min(1.0, s.opened / 96)) * (1 - quiet)
    st["strike"] = float(st["strike"] * np.exp(-beats / 0.5))
    if ear_snap(s) and busy > 0.3:
        st["strike"], st["struck"] = 1.0, st["struck"] + 1
    faults = st["faults"]
    if h.note and alive > 0.15:
        st["hits"] += 1
        st["heat"] = 1.0
        for one in faults:
            one[1] += A * (3 if big else 2)
        room = 3 if big else 1 + (s.opened > 64)
        if len(faults) < room and (not faults or faults[-1][1] > -0.7):
            # in at the side of the top slab, or of each slab in turn once it's heavy
            faults.append([-HALF - 0.1, -HALF + 0.12, st["hits"] % count if big else count - 1])
        if big:
            far = (0.55, 0.95, 0.42, 0.75)[st["hits"] % 4] * (1.0 if st["swarms"] < 2 else 1.15)
            flip = -1 if int(w.since // 8) % 2 else 1
            st["to"][:count] = ways * far * flip
    if not faults and quiet > 0.4 and alive > 0.1:
        faults.append([-HALF - 0.1, -HALF, count - 1])
    for one in faults:
        one[1] += beats * (0.10 + 0.16 * quiet)
        one[0] = float(one[0] + (one[1] - one[0]) * (1 - np.exp(-beats / 0.12)))
    for one in [x for x in faults if x[0] > HALF + 0.08]:
        faults.remove(one)
        if not big and quiet < 0.5:  # it has gone right through, so that slab is one step over
            st["to"][one[2]] = (st["to"][one[2]] + 0.21) % 0.8
    if quiet > 0.5:
        st["to"][:count] = ways * 0.42 * A  # nearly square, but the halves don't quite meet
    if w.hit:
        st["to"][:count] = ways * 0.95
    slow = 0.75 if st["swarm"] < 3 else 0.10
    st["slip"] += (st["to"] - st["slip"]) * (1 - np.exp(-beats / slow))

    # --- the crystal ---
    slip = st["slip"][slab].astype(np.float32)
    bend = np.zeros_like(d)
    glow = np.zeros_like(d)
    cores = np.zeros_like(d)
    for at, _, k in faults:
        mine = slab == k
        way = 1.0 if ways[k] > 0 or not big else -1.0
        gone = at - way * d  # how long ago it went by, in metres
        bend += mine * way * A * np.clip(0.5 + gone / 0.5, 0, 1)
        core = np.clip(2.2 - np.abs(gone) / 0.06, 0, 1)
        wake = np.where(gone > 0, np.exp(-np.abs(gone) / 0.35), 0)
        glow += mine * (core + 0.75 * wake * st["heat"])
        cores += mine * core
    if faults:
        rgb += c["raw"] * (cores * (0.75 + 0.45 * st["heat"]) * alive * s.hero_light)[:, None]
    move = (slip + bend) * (st["along"] == D)
    cell = np.abs((st["q"] - move) / A % 1.0 - 0.5)
    wide = 0.185 + 0.15 * s.ear.thump * s.drive if not loose else 0.25 + 0.05 * s.ear.thump * s.drive
    dot = np.clip((wide - cell) * 14 + 0.5, 0, 1) * st["plain"]
    if loose:  # three dots on, three dots off, and each kick marches them on by one
        rank = np.floor((st["q"] - move) / A).astype(np.int64)
        dot = dot * ((rank + s.ear.beats + 3 * slab) % 6 < 3)
    # a slab only exists where it has slid to, so it leaves dark posts behind it
    room = np.clip((HALF + 0.03 - np.abs(d - slip)) / 0.03, 0, 1)
    seam = np.minimum(np.abs(n - cuts[0]), np.abs(n - cuts[-1]))
    metal = ((0.78 if big else 0.82) + 0.14 * s.ear.thump * s.drive) * alive
    rgb += c["gunmetal"] * (dot * room * metal * s.light)[:, None]
    shear = np.exp(-seam / (0.35 + 0.7 * big)) * st["heat"] * (0.45 + 0.85 * big)
    hot = dot * room * np.minimum(1.1, glow * 1.3 + shear)
    # the snare strikes a whole slab: its dots run together into copper bars
    bars = np.clip((0.40 - cell) * 14 + 0.5, 0, 1) * room * (slab == st["struck"] % count) * st["strike"] * busy
    hot = np.maximum(hot, bars * 1.05) * alive * s.hero_light
    rgb *= (1 - np.clip(hot, 0, 1))[:, None]
    rgb += c["copper"] * hot[:, None]

    torn = tears(st, h, s, not loose, beats, *st["xyz"])
    if st["tears"]:
        rgb *= (1 - np.clip(torn, 0, 1))[:, None]
        rgb += c["copper"] * (torn * alive * s.hero_light)[:, None]

    # --- the swarm, and the stepped edge it leaves ---
    if st["swarm"] < 5:
        t = st["swarm"]
        row = (np.where(ways[slab] > 0, d, -d) - 2.2 * t) / (2 * A) % 1.0
        body = (row < 0.30) * room * np.clip(5 - t, 0, 1)
        rgb += (c["copper"] * 1.0 + c["raw"] * 0.35 * np.exp(-t)) * (body * (slab > 0 if count == 2 else 1.0))[:, None]
    if big:
        trail = np.clip(2.0 - np.abs(np.abs(d - slip) - HALF + 0.03) / 0.03, 0, 1) * (np.abs(slip) > 0.2) * (np.abs(d) < 1.0)
        rgb += c["steel"] * (trail * (0.6 + 0.6 * st["heat"]) * alive * s.light)[:, None]
    line = np.clip(2.0 - seam / 0.028, 0, 1)
    rgb += c["steel"] * (line * (0.25 + 0.75 * max(st["heat"] * big, st["flash"], s.ear.thump * s.drive * 0.6)) * alive * s.light * (1 - 0.7 * quiet))[:, None]
