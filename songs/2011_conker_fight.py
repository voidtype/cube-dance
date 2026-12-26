"""A conker fight. Two glossy brown conkers hang at the bottom of the frame on white laces that run down the posts.
One is drawn slowly back up its post, waits, whistles down and clips the other on the beat, then it's the other's turn,
and every hit leaves one more cream crack across the top of the cube. The drop is the clean strike: a conker bursts,
its shards fly up the posts and its empty lace whirls round the top rail. Then the winner is swung right round the
frame on a long lace, and then they fight again at double time. In a breakdown two new ones hatch from green husks."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "14425600_Crash_(Extended Mix)", "artist": "", "bpm": 130.0, "seconds": 415}
SWATCHES = {"conker": "#8A2606", "gloss": "#FFC890", "lace": "#D6E6FF", "crack": "#FFE9B8", "husk": "#6EC818",
            "shard": "#FF7A1C"}

REST = 0.135          # how far each conker hangs from the middle of the bottom rail, in edges
BALL = 0.125


class Turn:
    """Hears the track step up to full weight. This song has no map on the deck, so the ear has to do it."""

    def __init__(self, step=1.4):
        self.step = step
        self.clear()

    def clear(self):
        self.fast = self.slow = self.wide = self.full = 1e-3
        self.since, self.drops, self.heard = 999.0, 0, 0.0
        self.drop = self.heavy = False
        self.storm = 0.0

    def follow(self, f, s):
        beats = f.dt / s.span
        if f.discontinuity:
            self.clear()
        wave = f.audio.wave
        loud = f.audio.bass * 0.3 if wave is None or len(wave) < 16 else \
            float(np.sqrt(np.mean(np.square(np.asarray(wave).mean(axis=1)))))
        self.fast += (loud - self.fast) * (1 - np.exp(-beats / 0.8))
        self.wide += (loud - self.wide) * (1 - np.exp(-beats / 3))
        self.slow += (loud - self.slow) * (1 - np.exp(-beats / np.clip(self.heard, 1, 13)))
        self.full = max(self.wide, self.full * np.exp(-beats / 4000))
        self.heard = self.heard + beats if loud > 0.004 else 0.0
        self.since = min(999.0, self.since + beats)
        up = self.heard > 24 and self.fast > self.step * self.slow and self.fast > 0.86 * self.full and s.ear.rumble > 0.45
        self.drop = bool(self.since > 40 and f.audio.beat < 0.5 and up)
        if self.drop:
            self.since, self.heavy = 0.0, True
            self.drops += 1
        elif self.since > 12:
            self.heavy = self.drops > 0 and self.wide > (0.60 if self.heavy else 0.78) * self.full
        self.storm += (self.heavy - self.storm) * (1 - np.exp(-beats / (0.3 if self.heavy else 3)))
        return self


def setup(cube):
    at = Place(cube)
    # The way round a face, 0 to 4: along the bottom, up the right, back over the top, down the left. The front and
    # back faces go together, and the rails between them light as one bar when something passes a corner.
    x, y = (np.clip(cube.xyz[:, 0] / 1.3, -1, 1) + 1) / 2, (np.clip(cube.xyz[:, 1] / 1.3, -1, 1) + 1) / 2
    sides = np.stack((y, 1 - x, 1 - y, x))
    way = np.choose(sides.argmin(axis=0), (x, 1 + y, 3 - x, 4 - y)).astype(np.float32)
    # Cracks: jagged bits of single strips, highest first
    rng, cracks = cube.rng, []
    for part in [r for r in cube.runs if cube.xyz[r, 1].mean() > 0.75]:
        idx = np.arange(cube.n)[part]
        size = min(len(idx), int(rng.integers(16, 34)))
        a = int(rng.integers(0, len(idx) - size + 1))
        cracks.append(idx[a:a + size])
    # The lace is one thin line: the outermost strip of each post and of each rail across the bottom
    thin, best = np.zeros(cube.n, bool), {}
    away = np.abs(cube.xyz)
    for part in cube.runs:
        long = np.ptp(cube.xyz[part], axis=0).argmax()
        if cube.corners[part.start] or long == 2:
            continue
        far = float(away[part].mean(axis=0).sum() - away[part, long].mean())
        key = int(at.edge[part][len(at.edge[part]) // 2])
        if far > best.get(key, (0, None))[0]:
            best[key] = (far, part)
    for _, part in best.values():
        thin[part] = True
    order = rng.permutation(len(cracks))
    return {"hero": Hero("stab", 300, 1800), "score": Score(), "turn": Turn(1.5), "at": at, "way": way, "thin": thin,
            "cracks": [cracks[i] for i in order], "count": 0, "new": 0.0, "clock": 0.0, "hit": 9.0, "who": 0,
            "top": at.up > 0.9, "burst": 99.0, "swing": 0.0, "whirl": 0.0, "last": 0, "twang": 0.0, "husk": 0.0}


def gap(way, v):
    """Distance the short way round, in edges."""
    d = np.abs(way - v % 4)
    return np.minimum(d, 4 - d)


def swing(part):
    """Where the striker is in its go, 0 at rest to 1 at the top: drawn back, held, let go, home on the last beat."""
    if part < 0.62:
        q = part / 0.62
        return q * q * (3 - 2 * q)
    if part < 0.80:
        return 1.0
    return float(np.cos((part - 0.80) / 0.20 * np.pi / 2))


def conker(rgb, st, c, v, light, glint, side):
    """A brown ball with a hard edge, and a highlight that sits off centre."""
    d = gap(st["way"], v)
    w = np.clip((BALL - d) / 0.012, 0, 1)
    on = np.flatnonzero(w)
    shine = np.clip(1 - gap(st["way"][on], v + 0.045 * side) / 0.035, 0, 1)
    rgb[on] = (c["conker"] * (1.0 - 0.5 * d[on] / BALL)[:, None] + c["gloss"] * (shine * (0.55 + 0.6 * glint))[:, None]) \
        * (w[on] * light)[:, None]


def render(f, rgb):
    st, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = st["score"].follow(f, h)
    tn = st["turn"].follow(f, s)
    ear, beats, way = s.ear, f.dt / s.span, st["way"]
    if f.discontinuity:
        st["count"], st["burst"] = 0, 99.0
    scene = int(tn.since // 32) % 3 if tn.storm > 0.3 and tn.drops else -1
    fast = scene == 2
    st["clock"] += beats * (2 if fast else 1)
    if ear.beat:
        st["clock"] += 0.35 * (round(st["clock"]) - st["clock"])
    if tn.drop:
        st["clock"], st["burst"], st["count"], st["hit"], st["last"] = 0.0, 0.0, 0, 0.0, 0
    go = int(st["clock"] // 8)
    if go != st["last"]:                 # the strike
        st["last"], st["hit"] = go, 0.0
        if f.energy > 0.05:
            st["count"], st["new"] = st["count"] % len(st["cracks"]) + 1, 1.0
            if fast:
                st["burst"] = 0.0
    if tn.drop:
        st["husk"] = 0.0
    st["hit"] += beats
    bare = tn.drops > 0 and tn.storm < 0.15 and tn.since > 24 and s.drive < 0.3
    st["husk"] += (bare - st["husk"]) * (1 - np.exp(-beats / 4))
    st["burst"] += beats
    st["new"] *= np.exp(-beats / 1.5)
    st["twang"] = max(st["twang"] * np.exp(-beats / 0.5), 1.0 if h.note else 0.0)

    # --- cracks, one for each hit, over the top of the cube -----------------------------------------
    if scene != 0 and scene != 1:
        for k in range(st["count"]):
            fresh = st["new"] if k == st["count"] - 1 else 0.0
            idx = st["cracks"][k]
            if fresh > 0.02:             # it runs along the strip as it opens
                idx = idx[:max(2, int(len(idx) * min(1.0, 1.6 - fresh * 1.4 + 0.2)))]
            rgb[idx] += c["crack"] * (0.40 + 0.7 * fresh + 0.14 * ear.crack)

    # --- the burst: shards torn off up both posts, slowing as they go ---------------------------------
    b = st["burst"]
    if b < 9 or scene == 0:
        since = b if scene != 0 else b % 8
        reach = 2.15 * (1 - np.exp(-since / 1.6))
        d = gap(way, 0.5)
        chip = (d * 3.2 - reach * 3.2 + g.lane * 3) % 1.0 < 0.50 * (1 - since / 9) + 0.06
        ring = (d < reach + 0.05) & (d > reach * 0.35 - 0.05) & chip
        heat = np.clip(1 - since / 8, 0, 1)
        on = np.flatnonzero(ring)
        mix = (g.lane[on] < 0.35)[:, None]
        rgb[on] += np.where(mix, c["crack"], c["shard"]) * (0.25 + 0.85 * heat)

    # --- the empty lace whirls round the top rail -------------------------------------------------------
    if scene == 0:
        st["whirl"] += beats * 0.5
        for way_round in ((1,) if tn.drops % 2 else (1, -1)):
            tail = ((st["whirl"] - way_round * g.around) % 1.0)
            wave = 0.965 + 0.035 * np.sin(tail * 30 - st["whirl"] * 9)
            whip = st["top"] * (tail < 0.36) * (0.35 + 0.65 * (1 - tail / 0.36)) + (tail < 0.055) * (g.up > 0.42) * g.post
            rgb += c["lace"] * (whip * wave * 0.95)[:, None]
    rgb *= s.light

    # --- the conkers and their laces, last ----------------------------------------------------------------
    light = (0.75 + 0.3 * ear.thump) * s.hero_light
    if scene == 1:                         # the winner's lap: swung right round, a lap every eight beats, then four
        st["swing"] += beats * (0.5 if tn.since % 32 < 16 else 1.0) * (1 if tn.drops % 2 else -1)
        turn = 1 if tn.drops % 2 else -1
        for half in (0, 2) if tn.drops > 1 else (0,):
            behind = (turn * (st["swing"] + half - way)) % 4
            rgb += c["lace"] * (st["thin"] * (behind < 1.3) * (0.18 + 0.75 * (1 - behind / 1.3) ** 2)
                                * (0.75 + 0.25 * np.sin(way * 40 - 9 * st["swing"])))[:, None]
            conker(rgb, st, c, st["swing"] + half, light * 1.15, 1.0, turn)
        return
    part = st["clock"] / 8 % 1.0
    back = swing(part) if f.energy > 0.02 and st["husk"] < 0.5 else 0.0
    knock = 0.16 * np.exp(-st["hit"] / 1.2) * np.cos(st["hit"] * np.pi / 1.0)
    for side in (-1, 1):
        lone = scene == 0 and side == (1 if tn.drops % 2 else -1)
        if lone:                           # this one is in pieces
            continue
        mine = go % 2 == (side > 0)
        out = REST + (1.45 * back if mine else 0.05 * abs(knock)) + (abs(knock) if not mine else 0)
        v = 0.5 + side * out
        # the lace: from the top corner down the post to the ball
        top = 0.5 + side * 2.5
        run = (way - 0.5) * side % 4       # 0 in the middle of the bottom, 1.5 at the top corner
        lace = st["thin"] & (run > out + BALL) & (run < 1.5) & (np.abs(way - top % 4) > 0.02)
        hum = 0.45 + 0.75 * st["twang"] * (0.5 + 0.5 * np.sin(run * 26 - st["clock"] * 2 * TAU))
        rgb[lace] = c["lace"] * (hum[lace] * 0.8 * s.hero_light)[:, None]
        conker(rgb, st, c, v, light + 0.5 * np.exp(-st["hit"] / 0.5), max(st["twang"], back * mine), side)
        if st["husk"] > 0.02:               # a new one, in its green husk
            d = gap(way, v)
            spike = (((way + g.z * 0.5) * 21 + g.lane * 2) % 1.0 < 0.42) & (d > BALL * 1.15 + 0.28 * (1 - st["husk"])) & (d < 0.42)
            rgb[spike] = c["husk"] * (st["husk"] * (0.5 + 0.5 * h.level) * s.hero_light)
    if st["hit"] < 0.6 and scene != 0:     # the clack
        rgb += c["crack"] * (np.clip((0.05 + 0.3 * st["hit"] - gap(way, 0.5)) / 0.02, 0, 1) * (1 - st["hit"] / 0.6))[:, None]
