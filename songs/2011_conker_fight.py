"""A conker fight. Two glossy brown conkers hang at the bottom of the frame on white laces that run down the posts.
One is drawn slowly back up its post, waits, whistles down and clips the other on the beat, then it's the other's turn,
and every hit leaves one more cream crack across the top of the cube. When the weight goes, so does everything but
one white string, drawn back along a post from the corner it is about to hit. The drop is the smash there: the post
goes white and amber shards burst out of it across all four posts, and every kick throws another lot. The first
smash comes from a bottom corner, the second from a top one the other way, the third from two corners at once.
Under the shards an empty lace whirls round the top, then the winner is swung right round the frame, then they fight
at double time. In a breakdown two new ones hatch from green husks."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "14425600_Crash_(Extended Mix)", "artist": "", "bpm": 130.0, "seconds": 415}
SWATCHES = {"conker": "#8A2606", "gloss": "#FFC890", "lace": "#D6E6FF", "crack": "#FFE9B8", "husk": "#6EC818",
            "shard": "#FF7A1C"}

REST = 0.135          # how far each conker hangs from the middle of the bottom rail, in edges
BALL = 0.125


# Where each smash happens: the corners hit, and the far end of the post the string is drawn back along
SMASHES = (((5, 7),), ((3, 1),), ((7, 5), (0, 2)))


class Turn:
    """Hears the low end go missing and the hit that brings it back. This song has no map on the deck, so the ear
    has to do it."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.full = self.bright = 1e-3
        self.low = self.high = self.mean = self.heard = self.bare = self.was = 0.0
        self.since, self.drops = 999.0, 0
        self.drop = self.heavy = self.long = False
        self.storm = self.dark = 0.0

    def follow(self, f, s):
        beats = f.dt / s.span
        if f.discontinuity:
            self.clear()
        wave = f.audio.wave
        if wave is None or len(wave) < 32:
            low, high = f.audio.bass * 0.3, f.audio.treble * 0.05
        else:                              # a short average keeps the low end, what's left over is the rest
            mono = np.asarray(wave, np.float32).mean(axis=1)
            deep = mono
            for _ in range(2):
                total = np.cumsum(deep)
                deep = (total[12:] - total[:-12]) / 12
            low, high = float(np.sqrt(np.square(deep).mean())), float(np.sqrt(np.square(mono[12:-12] - deep).mean()))
        ease = 1 - np.exp(-beats)
        self.low += (low - self.low) * ease
        self.high += (high - self.high) * (1 - np.exp(-beats / 2))
        self.mean += (low - self.mean) * (1 - np.exp(-beats / 3))
        self.heard = self.heard + beats if self.low > 0.004 else 0.0
        self.since = min(999.0, self.since + beats)
        self.long = self.was > 7.9 or self.long and self.was > 4
        hit = low > (0.70 if self.drops else 0.78 if self.long else 1.12) * self.full
        self.drop = bool(hit and self.was > 4 and self.heard > 16 and self.since > 24)
        self.full = max(self.full * np.exp(-beats / 4000), low if self.heard > 1 else 0.0)
        self.bright = max(self.bright, self.high)
        thin = self.low < 0.17 * self.full and self.heard > 6
        if self.drop:
            self.since, self.heavy = 0.0, True
            self.was = self.bare = self.dark = 0.0
            self.storm = 1.0
            self.drops += 1
        elif thin:
            self.bare += beats
            self.was = min(8.0, max(self.was, self.bare))
        else:
            self.bare, self.was = 0.0, max(0.0, self.was - beats)
        if self.since > 12:
            self.heavy = self.drops > 0 and self.mean > (0.30 if self.heavy else 0.42) * self.full
        self.storm += (self.heavy - self.storm) * (1 - np.exp(-beats / (0.3 if self.heavy else 3)))
        # How far everything has gone out. A fill just before the drop doesn't bring it back.
        goal = float(np.clip((0.15 - self.low / self.full) / 0.08, 0, 1)) if self.bare > 3 else 0.0
        if self.was > 4 and not thin:
            goal = self.dark
        self.dark += (goal - self.dark) * (1 - np.exp(-beats / (1.0 if goal > self.dark else 0.6)))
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
    # The posts seen from every corner a smash starts at: edges to travel, and which post it hits
    posts = np.flatnonzero(at.post)
    smash = []
    for hits in SMASHES:
        trips = [np.abs(cube.xyz[posts] - np.sign(cube.corner_xyz[a]) * 1.3).sum(axis=1) / 2.6 for a, _ in hits]
        strings = []
        for a, b in hits:
            idx, along = cube.route(a, b)
            strings.append((idx[thin[idx]], along[thin[idx]], idx, along))
        smash.append({"trip": np.min(trips, axis=0).astype(np.float32), "own": np.min(trips, axis=0) < 0.99,
                      "string": strings})
    order = rng.permutation(len(cracks))
    return {"hero": Hero("stab", 300, 1800), "score": Score(), "turn": Turn(), "at": at, "way": way, "thin": thin,
            "posts": posts, "smash": smash, "volleys": [], "fly": 0.0, "drawn": 0.0,
            "cracks": [cracks[i] for i in order], "count": 0, "new": 0.0, "clock": 0.0, "hit": 9.0, "who": 0,
            "top": at.up > 0.9, "swing": 0.0, "whirl": 0.0, "last": 0, "twang": 0.0, "husk": 0.0}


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
        st["count"], st["drawn"] = 0, 0.0
        st["volleys"].clear()
    scene = int(tn.since // 32) % 3 if tn.storm > 0.3 and tn.drops else -1
    fast = scene == 2
    st["clock"] += beats * (2 if fast else 1)
    if ear.beat:
        st["clock"] += 0.35 * (round(st["clock"]) - st["clock"])
    if tn.drop:
        st["clock"], st["count"], st["hit"], st["last"] = 0.0, 0, 0.0, 0
    go = int(st["clock"] // 8)
    if go != st["last"]:                 # the strike
        st["last"], st["hit"] = go, 0.0
        if f.energy > 0.05:
            st["count"], st["new"] = st["count"] % len(st["cracks"]) + 1, 1.0
    if tn.drop:
        st["husk"] = 0.0
    st["hit"] += beats
    bare = tn.drops > 0 and tn.storm < 0.15 and tn.bare > 6 and tn.high < 0.36 * tn.bright
    st["husk"] += (bare - st["husk"]) * (1 - np.exp(-beats / 4))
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

    # --- the smash: shards burst from one corner across all four posts, and every kick throws more ------
    volleys, storming = st["volleys"], tn.storm > 0.3 and tn.drops > 0
    st["fly"] += beats * (1.6 if fast else 1.1)
    if tn.drop:
        volleys.clear()
        volleys.append(0.0)
    elif storming and ear.beat and tn.since > 0.6:
        volleys.append(0.0)
        del volleys[:-3]
    for k in range(len(volleys)):
        volleys[k] += beats
    if storming and volleys:
        hit = st["smash"][min(tn.drops, 3) - 1]
        trip, lane = hit["trip"], g.lane[st["posts"]]
        glow = np.zeros(len(trip), np.float32)
        for age in volleys:
            behind = age * 2.4 + 0.25 - trip     # edges since the front went by
            glow = np.maximum(glow, (behind > 0) * np.exp(-np.maximum(behind, 0) / 1.5) * np.exp(-age / 3))
        first = np.exp(-tn.since / 1.5)
        if first > 0.02:                       # the first lot is everywhere at once
            glow = np.maximum(glow, (trip < 0.6 + 7 * tn.since) * first)
        chip = (trip * 3.0 - st["fly"] + lane * 5) % 1.0 < 0.40 + 0.25 * first + (0.08 if tn.drops > 2 else 0)
        light = (chip * (0.30 + 0.75 * glow) * tn.storm * (0.8 if scene > 0 else 1.0)).astype(np.float32)
        shards = np.where((lane < 0.3)[:, None], c["crack"], c["shard"]) * light[:, None]
        white = np.exp(-tn.since / 0.8) if tn.since < 6 else 0.0
        if white:                              # the post that was hit
            shards = np.maximum(shards, hit["own"][:, None] * np.float32(white))
        rgb[st["posts"]] += shards
        if tn.drops > 2 and tn.since < 8:      # the biggest one runs on along the top as well
            run = g.around * 8 % 1.0 < 0.55
            rgb += c["shard"] * (st["top"] & run)[:, None] * np.float32(np.exp(-tn.since / 3))

    # --- the empty lace whirls round the top rail -------------------------------------------------------
    if scene == 0:
        st["whirl"] += beats * 0.5
        for way_round in ((1,) if tn.drops % 2 else (1, -1)):
            tail = ((st["whirl"] - way_round * g.around) % 1.0)
            wave = 0.965 + 0.035 * np.sin(tail * 30 - st["whirl"] * 9)
            whip = st["top"] * (tail < 0.36) * (0.35 + 0.65 * (1 - tail / 0.36)) + (tail < 0.055) * (g.up > 0.42) * g.post
            rgb += c["lace"] * (whip * wave * 0.95)[:, None]
    rgb *= s.light * (1 - tn.dark) ** 2

    # --- the string for the next smash, drawn back along its post in the dark -----------------------------
    if tn.dark > 0.02 and f.energy > 0.02:
        st["drawn"] = min(1.0, st["drawn"] + beats / 9)
        shake = 0.8 + 0.2 * np.sin(st["fly"] * 24) * st["drawn"]
        for idx, along, whole, way_up in st["smash"][min(tn.drops, 2)]["string"]:
            end = 0.15 + 0.80 * st["drawn"]
            on = along < end
            rgb[idx[on]] += c["lace"] * np.float32(tn.dark * shake)
            rgb[whole[np.abs(way_up - end) < 0.05]] = c["conker"] * np.float32(1.2 * tn.dark)
    elif tn.dark < 0.02:
        st["drawn"] = 0.0

    # --- the conkers and their laces, last ----------------------------------------------------------------
    alone = (1 - tn.dark) ** 2
    light = (0.75 + 0.3 * ear.thump) * s.hero_light * alone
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
        if alone < 0.02:                   # out: only the string is left
            continue
        rgb[lace] = np.maximum(rgb[lace], c["lace"] * (hum[lace] * 0.8 * s.hero_light * alone)[:, None])
        conker(rgb, st, c, v, light + 0.5 * np.exp(-st["hit"] / 0.5) * alone, max(st["twang"], back * mine), side)
        if st["husk"] > 0.02:               # a new one, in its green husk
            d = gap(way, v)
            spike = (((way + g.z * 0.5) * 21 + g.lane * 2) % 1.0 < 0.42) & (d > BALL * 1.15 + 0.28 * (1 - st["husk"])) & (d < 0.42)
            rgb[spike] = c["husk"] * (st["husk"] * (0.5 + 0.5 * h.level) * s.hero_light)
    if st["hit"] < 0.6 and scene != 0 and tn.dark < 0.3:     # the clack
        rgb += c["crack"] * (np.clip((0.05 + 0.3 * st["hit"] - gap(way, 0.5)) / 0.02, 0, 1) * (1 - st["hit"] / 0.6))[:, None]
