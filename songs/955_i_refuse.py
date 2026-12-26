"""A knot that will not be undone. A tight grey knot sits in one top corner facing the crowd, a rope runs
from it round the frame, and white fingers grab the rope, haul, and slip off. Every pull makes the knot
smaller and redder. At the drop the pullers' ends break instead: white scraps fly off and the knot burns red
alone. Under the full drums every kick is a heave, every snare is the knot's answer, a hard red jolt that
throws the fingers back down the rope. Later all four front corners are knotted and strain against each
other, and the last knot swells until it owns the frame.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "1026901_I_Refuse_Original_Mix", "artist": "", "bpm": 173.97, "seconds": 355}
SWATCHES = {"rope": "#7c86a8", "finger": "#ffffff", "red": "#ff0a06", "hot": "#ff5a1c"}


class Weight:
    """Notices when the full weight of the tune arrives, even with no deck to say so."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.fast = self.slow = self.mid = self.top = self.heavy = self.age = 0.0
        self.since, self.jumps, self.landed, self.land = 99.0, 0, False, False

    def follow(self, f, s):
        if f.discontinuity:
            self.reset()
        dt, wave, loud = f.dt, f.audio.wave, f.audio.bass * 0.3
        if wave is not None and len(wave) >= 32:
            total = np.cumsum(np.asarray(wave).mean(axis=1, dtype=np.float64))
            n = len(total) // 16
            loud = float(np.sqrt(np.mean(np.square((total[n:] - total[:-n]) / n))))
        self.age += dt
        self.since += dt / s.span
        for name, slow in (("fast", 0.2), ("slow", min(5.0, 0.3 + self.age)), ("mid", 1.5)):
            now = getattr(self, name)
            setattr(self, name, now + (loud - now) * (1 - np.exp(-dt / slow)))
        self.top = max(self.mid, self.top * np.exp(-dt / 300), 1e-3)
        hit = (self.fast > 1.5 * self.slow and self.fast > (0.75 if self.jumps else 1.25) * self.top and self.since > 24 and self.age > 6
               and (s.ear.kick or s.ear.beat))
        self.land = bool(hit or s.drop and self.since > 16)
        if self.land:
            self.jumps += hit
            self.landed, self.since = True, 0.0
            if hit:
                self.slow = self.fast
        self.landed = self.landed or s.opened > 280  # mixed in late: play on at full
        goal = s.drive * (1.0 if self.jumps else 0.75 if self.landed else 0.4)
        goal = max(goal, 0.8) if self.since < 8 else goal
        self.heavy = goal if self.land else self.heavy + (goal - self.heavy) * (1 - np.exp(-dt / 0.6))
        return self


def put(rgb, colour, amount):
    on = np.flatnonzero(amount)
    rgb[on] += np.multiply.outer(amount[on].astype(np.float32), colour)


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    spots = []
    for sx, sy in ((1, 1), (-1, -1), (-1, 1), (1, -1)):  # the front corners
        u, v, d = np.abs(x - sx), np.abs(y - sy), 1 - z
        spots.append((np.maximum(np.maximum(u, v), d), u + v + 0.9 * d))  # how far as a cube, and along the rope
    weave = (np.abs((2.0 * (x + y + z)) % 1 - 0.5) < 0.27) ^ (np.abs((2.0 * (x - y + z)) % 1 - 0.5) < 0.27)
    return {"hero": Hero("drums"), "score": Score(fade=False), "weight": Weight(), "at": g, "spots": spots, "weave": weave,
            "deep": np.where(z > 0.8, 1.0, np.where(z < -0.8, 0.4, 0.6)), "size": 1.0, "heat": 0.0, "haul": 0.0,
            "jolts": [], "pull": 0.0, "grip": np.zeros(3), "slide": 0.0, "turn": 0, "strain": 0.0}


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    s = st["score"].follow(f, st["hero"])
    w = st["weight"].follow(f, s)
    ear, step, big = s.ear, f.dt / s.span, float(np.clip(w.heavy, 0, 1))
    deep, weave = st["deep"], st["weave"]
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["size"], st["heat"], st["jolts"], st["turn"] = 1.0, 0.0, [], 0
    full = big > 0.45
    scene = int(w.since // 32) % 4 if w.landed and w.since < 900 else 1
    spot = (scene if scene != 2 else 0) if full else 0
    if w.jumps > 1 and full:
        spot = (spot + 2) % 4
    cheb, along = st["spots"][spot]

    beat = ear.beat or ear.kick and ear.thump > 0.99 and st["haul"] < 0.3
    if beat:
        st["haul"] = 1.0
        st["turn"] += 1
        st["grip"][st["turn"] % 3] = 1.0
        if not full:  # every pull only makes it tighter
            st["size"] = max(0.42, st["size"] * 0.988)
            st["heat"] = min(1.0, st["heat"] + 0.012)
    if ear.snap and (full or ear.beats % 4 == 0) or beat and w.since < 8:
        st["jolts"] = st["jolts"][-2:] + [0.0]
    if w.land:
        st["size"], st["heat"], st["jolts"] = 0.5, 1.0, [0.0]
    if full:
        st["heat"] = 1.0
        st["size"] += ((0.75 + (0.8 * min(1, (w.since % 32) / 28) if scene == 3 else 0.0)) - st["size"]) * (1 - np.exp(-step / 2))
    elif w.landed and s.calm > 4 and st["heat"] >= 1.0 and s.calm < 6:
        st["size"], st["heat"] = 1.0, 0.0  # tied afresh for the breakdown
    st["haul"] *= np.exp(-step / 0.4)
    st["grip"] *= np.exp(-step / 1.1)
    st["slide"] += step * (0.10 + 0.9 * st["haul"]) * (0.35 + 0.65 * big)
    st["strain"] = ear.rumble * np.sin(2 * np.pi * 3.0 * st["slide"])

    red = c["rope"] + (c["red"] - c["rope"]) * st["heat"]
    size = st["size"] + (0.35 * st["haul"] + 0.12 * ear.rumble) * big
    broken = w.since < 8  # the ends have just snapped

    # --- the rope: two strands, dragged by each haul
    if not broken:
        lay = np.abs((along * 1.5 - 1.2 * st["slide"] + 0.08 * st["strain"]) % 1 - 0.5) < 0.20 + 0.06 * big
        rope = lay & (along < (4.3 if full else 2.0)) & (g.z > -0.8)
        put(rgb, c["rope"], rope * ((0.24 + 0.30 * big) * alive * deep))

    # --- white fingers
    if full and not broken and scene != 2:
        # hands in a row each side of the knot. A heave drags them out, a jolt throws them.
        hand = (along - 0.55 - 1.5 * st["slide"]) % 1.33
        held = (hand < 0.42) & (g.z > -0.8) & (along > size + 0.15)
        put(rgb, c["finger"], held * ((0.6 + 0.6 * st["haul"]) * big * deep))
    elif not full:
        cx, cy = (1, 1)
        for i, edge in enumerate((g.edge == 10, g.edge == 0, g.edge == 3)):
            grip = st["grip"][i]
            place = st["size"] + 0.12 + 1.25 * (1 - grip) ** 2  # grabs at the knot, slides off
            put(rgb, c["finger"], edge * (np.abs(along - place - 0.22) < 0.22) * ((0.15 + 0.75 * grip) * alive))
        # the far corner of the rope is held too, so the whole front is in the fight
        put(rgb, c["finger"], (np.abs(along - 3.0 - 0.5 * st["haul"]) < 0.2) * (g.z > 0.8) * (0.4 * alive))

    # --- the knot
    if full and scene == 2:  # four knots straining against each other, one pair on each beat
        for i, (near, way) in enumerate(st["spots"]):
            mine = st["haul"] if (i // 2 + ear.beats) % 2 == 0 else 0.0
            block = near < 0.36 + 0.5 * mine
            put(rgb, c["red"], block * (np.where(weave, 1.0, 0.25) * (0.5 + 0.7 * mine) * big))
            put(rgb, c["finger"], (np.abs(way - 0.45 - 1.5 * (1 - mine)) < 0.12) * mine * 1.0 * deep)
    else:
        block = cheb < size
        rgb *= (1 - 0.95 * block)[:, None]
        power = (0.55 + 0.6 * st["haul"] * big + 0.25 * st["heat"]) * max(alive, 0.2)
        put(rgb, red, block * np.where(weave, 1.0, 0.45) * power)
        put(rgb, c["hot"], (cheb < 0.45 * size) * (st["heat"] * (0.25 + 0.6 * st["haul"]) * alive))

    # --- its answer: a hard red jolt down the rope that throws everything off it
    for i, age in enumerate(st["jolts"]):
        age += step
        st["jolts"][i] = age
        reach = size + 3.6 * age
        front = (along < reach) & (along > reach - (0.5 + 0.5 * big))
        hard = np.exp(-age / 0.9) * (0.35 + 0.75 * big) * alive
        rgb *= (1 - 0.9 * front * min(1.0, hard))[:, None]
        put(rgb, red if not full else c["red"], front * hard * deep)
    st["jolts"] = [v for v in st["jolts"] if v < 1.6]

    # --- the ends break: white scraps thrown off, tumbling out along the frame
    if broken:
        t = w.since
        scrap = np.abs((along * 1.2 - 1.9 * t) % 1 - 0.5) < 0.27 * np.exp(-t / 5)
        put(rgb, c["finger"], scrap * (along > size + 0.9 * t ** 0.7) * (1.15 * np.exp(-t / 3.5) * deep))
