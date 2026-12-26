"""404, edge not found. The frame is a page of blue links and one edge at the front simply isn't there; a white block
cursor steps along the front looking for it, stops at the gap, blinks and turns back. Beats reload the page, snares let
a torn scrap of the missing edge flicker in. The drop finds it: every blue line snaps shut, four red copies hit at once
for a beat, and the lost edge stands alone in error red, then copies itself like a hung window, spells itself (four
posts, a nought, four posts) and crashes into red blocks."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "404", "artist": "Knife Party", "bpm": 128, "seconds": 298}
SWATCHES = {"link": "#1240ff", "loading": "#30b8ff", "cursor": "#f4f8ff", "error": "#ff0814", "hot": "#ff7a60"}

EDGES = [(a, a | b) for b in (2, 4, 1) for a in range(8) if not a & b]  # the four posts first, then the rails
LOST = tuple(EDGES.index(e) for e in ((5, 7), (3, 7), (1, 3), (1, 5)))  # always at the front, where the crowd is
FRONT = [i for i, (a, b) in enumerate(EDGES) if a & 1 and b & 1]
TILES = 7


class Weight:
    """Finds the big moments by ear alone: ``landed`` on the frame the full weight arrives after a lighter
    stretch, ``on`` while it stays, ``since`` in beats, ``count`` how many so far."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.now = self.second = self.lately = 0.0
        self.most, self.since, self.heard, self.count = 1e-3, 999.0, 0.0, 0
        self.thin = 0.0  # beats in a row without the weight
        self.on = self.landed = False

    def follow(self, f, beats, chorus=False):
        if f.discontinuity:
            self.clear()
        wave, dt = f.audio.wave, f.dt
        loud = float(np.square(np.asarray(wave)).mean()) if wave is not None and len(wave) > 31 else (0.3 * f.energy) ** 2
        for name, slow in (("now", 0.10), ("second", 1.2), ("lately", 5.0)):
            old = getattr(self, name)
            setattr(self, name, old + (loud - old) * (1 - np.exp(-dt / slow)))
        self.most = max(self.most * np.exp(-dt / 300), self.second)
        self.since, self.heard = min(999.0, self.since + beats), self.heard + beats
        now, second, lately, most = (np.sqrt(v) for v in (self.now, self.second, self.lately, self.most))
        self.landed = bool(chorus or not self.on and self.heard > 40 and self.since > 24 and now > 0.95 * most
                           and second > 0.70 * most and lately < 0.84 * most and now > 0.03)
        self.thin = self.thin + beats if second < 0.62 * most and not self.landed else 0.0
        if self.landed:
            self.on, self.since, self.count = True, 0.0, self.count + 1
        elif self.on and self.since > 12 and self.thin >= 4:  # a short gap in the music isn't the end
            self.on = False
        return self


def setup(cube):
    n = cube.n
    # One number per light for its edge and how far along it is. Corner pieces belong to three edges, so keep routes too.
    edges = []
    for a, b in EDGES:
        index, far = cube.route(a, b)
        axis = (4, 2, 1).index(a ^ b)
        u, v = (np.abs(cube.xyz[index, k]) for k in range(3) if k != axis)
        edges.append((np.array(index), far.astype(np.float32), ((u > 1.24) & (v > 1.24)).astype(np.float32)))
    # Front links load first and die last
    back = [i for i in range(12) if i not in FRONT]
    rank = np.zeros(12, int)
    rank[list(cube.rng.permutation(FRONT)) + list(cube.rng.permutation(back))] = np.arange(12)
    return {"hero": Hero("stab", 180, 1600), "score": Score(), "weight": Weight(), "edges": edges, "rng": cube.rng,
            "rank": rank, "fill": np.zeros(12), "node": 1, "goal": 3, "step": 0.0, "stuck": 0.0, "blink": 0.0,
            "lost": 0, "hit": 0.0, "snap": 0.0, "beat": 0, "swell": 0.0, "blocks": np.zeros((12, TILES)),
            "red": np.zeros(n, np.float32), "blue": np.zeros(n, np.float32), "core": np.zeros(n, np.float32)}


def edge_of(a, b):
    return EDGES.index((min(a, b), max(a, b)))


def walk(st, steps, gap):
    """Whole steps only, like a cursor, round the front. At the missing edge it waits, then turns back."""
    if st["stuck"] > 0:
        st["stuck"] -= steps
        return
    st["step"] += steps
    if st["step"] < TILES:
        return
    came, st["node"], st["step"] = st["node"], st["goal"], 0.0
    ways = [st["node"] ^ b for b in (2, 4)]
    if gap in [edge_of(st["node"], w) for w in ways]:
        st["stuck"] = 9.0
    ways = [w for w in ways if w != came and edge_of(st["node"], w) != gap] or [came]
    st["goal"] = ways[0]


def spread(into, edge, value):
    """Corner pieces are shared, so the brightest edge wins."""
    into[edge[0]] = np.maximum(into[edge[0]], value)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    big = st["weight"].follow(f, beats, s.drop)
    if f.discontinuity:
        st["fill"][:] = 0
    edges, rank = st["edges"], st["rank"]
    st["blink"] = (st["blink"] + beats) % 1.0
    if s.ear.beat:
        st["beat"] += 1
        st["hit"] = 1.0
    else:
        st["hit"] *= np.exp(-beats / 0.45)
    st["snap"] = 1.0 if s.ear.snap else st["snap"] * np.exp(-beats / 0.35)
    st["swell"] += (min(1.0, 3 * f.energy) * max(h.level, s.ear.rumble) - st["swell"]) * (1 - np.exp(-f.dt / 0.05))
    if big.landed:
        st["beat"], st["lost"], st["hit"] = 0, (big.count - 1) % 4, 1.0
    if big.landed or s.ear.beat:
        odds = np.full((12, 1), 0.28)
        odds[FRONT] = 0.55
        st["blocks"] = (st["rng"].random((12, TILES)) < odds) * 1.0
    storm, hit, swell = big.on, st["hit"], st["swell"]
    phrase = int(big.since // 8)
    gap = LOST[(st["lost"] + (phrase // 4 if storm else 0)) % 4]
    red, blue, core = st["red"], st["blue"], st["core"]
    for x in (red, blue, core):
        x[:] = 0

    if storm:
        st["fill"] *= np.exp(-beats / 0.10)  # every link snaps shut
    else:
        # --- the page: links load one by one, die one by one in the quiet, then try again
        slow = max(0.0, s.calm - 8) % 80
        dead = int(np.clip(min(slow, 80 - slow) / 4, 0, 7)) if big.heard > 48 else 0
        shown = min(12, 2 + s.ear.beats // 4) if big.heard < 64 else 12
        want = rank < min(shown, 12 - dead)
        st["fill"] += np.clip(want - st["fill"], -3 * beats, beats * (0.10 + 0.5 * h.level))
    weight = float(np.sqrt(big.now / big.most)) if big.now > 0 else 0.0
    busy = s.drive * np.clip(weight, 0, 1)
    since = f.audio.beat if f.audio.bpm else 1.0
    for i, full in enumerate(st["fill"]):
        if i == gap or full < 0.02:
            continue
        _, far, hair = edges[i]
        value = 0.06 + hair * (0.42 + 0.22 * busy * hit)
        if busy > 0.4:  # each beat reloads the page: a bright bar runs along every link
            value = value + 0.38 * busy * (np.abs(far - since) < 0.11)
        value = np.where(far < full, value, 0)
        if full < 0.97:
            value = np.where((far < full) & (far > full - 0.12), 1.0, value)
        spread(blue, edges[i], value)

    # --- the error
    if storm:
        act = (phrase // 2 + (big.count - 1)) % 3 if big.since >= 16 else 0
        punch = 0.55 + 0.45 * hit
        around = big.since % 8
        a, b = EDGES[gap]
        same = [EDGES.index((a ^ m, b ^ m)) for m in ((0, 4, 1, 5) if a ^ b == 2 else (0, 2, 1, 3))]
        crash = big.since < 1  # the landing: all four copies at full for one beat, before the edge stands alone
        if crash:
            punch, shown = 1.0, [(i, 1.0) for i in same]
        elif act == 0:  # a hung window: the lost edge alone, then a copy every half beat until four hang there
            alone = 1.5 if big.since < 8 else 0.25
            shown = [(i, 1.0) for i in same[:1 + int(np.clip((around - alone) * 2, 0, 3))]]
        elif act == 1:  # four posts, a nought, four posts, and the edge nobody could find
            shown = [[(i, 1.0) for i in range(4)], [(i, 1.0) for i in FRONT], [(i, 1.0) for i in range(4)],
                     [(gap, 1.0)]][st["beat"] % 4]
        else:           # the crash: blocks of the page thrown about on every beat
            shown = []
            for i in range(12):
                tile = np.minimum((edges[i][1] * TILES).astype(int), TILES - 1)
                spread(red, edges[i], st["blocks"][i][tile] * punch)
            shown.append((gap, 1.0))
        for i, much in shown:
            _, far, hair = edges[i]
            mid = np.abs(far - 0.5)
            spread(red, edges[i], much * np.maximum(punch, 0.6 * hair))
            if crash:
                spread(core, edges[i], (mid < 0.3) * 0.9)  # white-hot in the middle, red at both ends
            else:
                spread(core, edges[i], much * (mid < 0.12 + 0.38 * max(swell, hit)) * (0.45 + 0.45 * hit))
    else:               # a glimpse of what isn't there, on the snares: one short broken piece, never the whole edge
        if busy > 0.4 and st["snap"] > 0.15 and st["stuck"] <= 0:
            _, far, hair = edges[gap]
            piece = far - (0.18 + 0.11 * (st["beat"] * 2 % 4))
            torn = (piece > 0) & (piece < 0.28) & (np.abs(piece - 0.16) > 0.03)
            spread(red, edges[gap], torn * 0.55 * st["snap"] * (0.35 + 0.65 * hair))
    rgb += blue[:, None] * c["link"] + red[:, None] * c["error"] + core[:, None] * c["hot"] * 0.8
    np.minimum(rgb, 1.0, out=rgb)
    rgb *= s.light

    # --- the cursor, always whole steps
    if storm:
        if big.since > 2 and st["snap"] > 0.3:  # on the snares it stamps the front edges, somewhere new each beat
            slot = (st["beat"] * 3) % TILES
            for i in FRONT:
                index, far, _ = edges[i]
                rgb[index[np.abs(far - (slot + 0.5) / TILES) < 0.075]] = c["cursor"] * s.hero_light
        return
    walk(st, beats * (2.0 + 2.0 * (busy > 0.5)) + (1.0 if h.note else 0.0), gap)
    waiting = st["stuck"] > 0
    a, b = st["node"], st["goal"]
    index, far, _ = edges[edge_of(a, b)]
    far = far if a < b else 1 - far
    slot = 0 if waiting else min(TILES - 1, int(st["step"]))
    on = not waiting or st["blink"] < 0.55
    rgb[index[np.abs(far - (slot + 0.5) / TILES) < 0.09]] = c["cursor"] * (1.0 if on else 0.16) * s.hero_light
    if waiting and not on:
        index, far, _ = edges[gap]
        near = far if EDGES[gap][0] == a else 1 - far
        rgb[index[near < 0.2]] = c["error"] * 0.8 * s.hero_light
