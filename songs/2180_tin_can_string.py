"""Two tin cans and a string. A taut cream line runs along the top of the front between two pewter cans.
Whatever is sung goes into one can as a lilac ripple, runs down the line, and comes out of the other a little
pinker and later, as an answer. The kick plucks the string: it breaks into halves, thirds, quarters that swap ends.
As the groove settles somebody hooks on a line along the floor, then one down each post.

When the weight lands, strings shoot out of the front cans to every corner and the song answers itself from
all sides. Then the string becomes a skipping rope, going over and under the whole cube, once every two beats;
then all four front cans talk at once and the ripples meet halfway. In the quiet it's one line and one voice.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "8602173_Sing_It_Back_Boris_Dlugosch_Reprise", "artist": "", "bpm": 122.99, "seconds": 494}
SWATCHES = {"string": "#ffd88a", "can": "#8fa9c4", "sung": "#9a78ff", "answer": "#ff6fc4"}


class Weight:
    """How loud it is next to the last few bars, and the beat on which it lands heavier."""

    def __init__(self):
        self.now = self.usual = self.top = 0.0
        self.age, self.since, self.count, self.big = 0.0, 999.0, 0, False

    def follow(self, f, ear, beats):
        wave, hit = f.audio.wave, False
        if wave is None or len(wave) < 32 or beats <= 0:
            return False
        loud = float(np.sqrt(np.square(np.asarray(wave).mean(axis=1)).mean()))
        self.age += beats
        self.since = min(999.0, self.since + beats)
        self.now += (loud - self.now) * (1 - float(np.exp(-beats / 0.7)))
        self.usual += (loud - self.usual) * (1 - float(np.exp(-beats / (20 if self.age > 12 else 2))))
        self.top = max(self.now, self.top * float(np.exp(-beats / 400)))
        if ear.beat and self.age > 16 and self.since > 24 and self.now > 1.42 * self.usual and self.now > 0.4 * self.top:
            hit, self.big, self.since = True, True, 0.0
            self.count += 1
        elif self.big and self.since > 16 and self.now < 0.55 * self.top:
            self.big = False
        return hit


def setup(cube):
    at = Place(cube)
    unit = np.clip(cube.xyz / 2.6 + 0.5, 0, 1)
    corner = (cube.corner_xyz > 0).astype(int)
    apart = np.abs(corner[:, None] - corner[None]).sum(axis=2)  # edges to walk between two corners
    n = cube.n
    a, b, p, h = np.zeros(n, int), np.zeros(n, int), np.zeros(n), np.zeros(n)
    spread = np.abs(cube.xyz)
    axis = spread.argmin(axis=1)
    side = (cube.xyz > 0).astype(int)
    weights = np.array([4, 2, 1])
    base = (side * weights).sum(axis=1)
    for k in range(3):
        m = axis == k
        a[m] = base[m] - side[m, k] * weights[k]
        b[m] = a[m] + weights[k]
        p[m] = unit[m, k]
        other = 1 if k != 1 else 0
        h[m] = spread[m, other]  # small on the inner side of the truss
    near = at.near
    from_ = np.empty((8, n), np.float32)
    for c in range(8):
        far = np.minimum(apart[c, a] + p, apart[c, b] + 1 - p)
        from_[c] = np.where(at.corner, apart[c, near], far)
    # when each string gets hooked on: top front, floor front, front posts, then the rest
    order = np.full(n, 9)
    for (i, j), step in {(3, 7): 0, (1, 5): 1, (1, 3): 2, (5, 7): 2}.items():
        order[(a == i) & (b == j)] = step
    order[at.corner] = np.where(cube.xyz[at.corner, 2] > 0, np.where(cube.xyz[at.corner, 1] > 0, 0, 1), 9)
    front = np.minimum(from_[3], from_[7])
    return {"from": from_, "p": p.astype(np.float32), "inner": (h < 1.15) & ~at.corner, "order": order, "reach": front,
            "corner": at.corner, "near": near, "arm": at.arm.astype(np.float32),
            "round": np.arctan2(at.z, at.y).astype(np.float32),
            "hero": Hero("voice", 300, 1400), "score": Score(fade=False), "weight": Weight(),
            "ring": np.zeros(8), "waves": [], "clock": 0.0, "pluck": 0, "said": 9.0, "turn": 0, "lines": 0.0, "bright": 0.6}


def render(f, rgb):
    st, c = f.state, f.colour
    h, w = st["hero"], st["weight"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["waves"], st["weight"] = [], Weight()
        w = st["weight"]
    hit = w.follow(f, ear, beats)
    alive = min(1.0, 6 * f.energy)
    st["clock"] += beats
    st["said"] += beats
    st["ring"] *= float(np.exp(-beats / 0.45))
    big, since = w.big, w.since
    calm = s.drive < 0.4 and not big
    if ear.beat:
        st["pluck"] += 1
    act = (int(since) // 32 + w.count - 1) % 3 if big else -1  # 0 answers, 1 skipping rope, 2 all at once
    soon = f.drop_in(6 * s.span) if not big else None
    goal = 0.0 if calm or soon is not None else 12.0 if big else min(2.0, s.opened / 24)
    st["lines"] += (goal - st["lines"]) * (1 - float(np.exp(-beats / 1.5)))
    want = 1.0 if big else 0.42 if calm or soon is not None else 0.62
    st["bright"] += (want - st["bright"]) * (1 - float(np.exp(-beats / (0.1 if big else 2))))
    bright = st["bright"]

    # --- singing into a can ------------------------------------------------------------------------
    def say(corners, far, colour, answer):
        for k in corners:
            st["ring"][k] = 1.0
            st["waves"].append([k, 0.0, far, colour, answer])

    if hit:
        say((3, 7), 3.2, "answer", False)
        st["said"] = 0.0
    elif h.note and st["said"] > (0.95 if big else 0.7):
        st["said"] = 0.0
        st["turn"] += 1
        mouth = 3 if st["turn"] % 2 else 7
        if act == 2:
            say((1, 7) if st["turn"] % 2 else (3, 5), 1.0, "sung", False)
        elif act == 1:
            say((mouth,), 1.0, "sung", True)
        else:
            say((mouth,), 2.2 if big else 1.0, "sung", True)
    speed, kept = 0.9 if calm else 1.25, []
    for wave in st["waves"][-9:]:
        wave[1] += beats * speed
        if wave[1] < wave[2] + 0.25:
            kept.append(wave)
        elif wave[4]:  # out of the far can, a little altered
            say((wave[0] ^ 4,), 1.0, "answer", False)
            kept.append(st["waves"].pop())
    st["waves"] = kept

    # --- the strings --------------------------------------------------------------------------------
    p, order = st["p"], st["order"]
    on = order <= st["lines"] + 0.05
    if since < 3:
        on = (order == 0) | (st["reach"] < 2.4 * since)  # they shoot out of the front cans
    parts = (2, 3, 4)[(st["pluck"] // 16) % 3]
    lobe = np.abs(np.sin(np.pi * parts * p)) * np.where((np.floor(p * parts) + st["pluck"]) % 2 == 0, 1.0, 0.0)
    plucked = (order < 3) & (lobe > 1.02 - 0.75 * ear.thump)
    line = st["inner"] * (0.30 + 0.16 * ear.rumble)
    if big and act != 0:
        line = line * (np.floor(p * 9 - st["clock"] / 2) % 3 > np.where(order < 3, 0, 1))
    line = np.where(plucked & ~st["corner"] & (not calm), 0.95, line)
    rgb += c["string"] * (line * on * bright * alive)[:, None]

    if act == 1:  # the skipping rope, brightest as it slaps the ground at the front
        angle = np.pi * st["clock"]
        off = np.abs((st["round"] - angle + np.pi) % (2 * np.pi) - np.pi)
        rope = np.clip((0.34 - off) * 14, 0, 1)
        trail = ((angle - st["round"]) % (2 * np.pi) < 1.0) * 0.18
        rgb *= (1 - rope)[:, None]
        rgb += c["string"] * ((rope * 1.0 + trail) * alive)[:, None]

    # --- the cans --------------------------------------------------------------------------------------
    ring = st["ring"][st["near"]]
    size = 0.20 + 0.16 * ear.thump * (not calm) + 0.24 * ring
    can = (st["arm"] < size) * (order <= max(st["lines"], 0) + 0.05)
    rgb *= (1 - 0.8 * can)[:, None]
    rgb += c["can"] * (can * alive * bright * (0.34 + 0.3 * ear.crack + 0.6 * ring))[:, None]

    # --- the ripple: three hard bars that fill the whole thickness of the line -----------------------------
    loud = alive * (0.65 + 0.45 * h.level) * (1.0 if big else 0.85)
    for k, r, far, colour, _ in st["waves"]:
        d = st["from"][k]
        back = r - d
        bars = (back > 0) & (back < 0.42) & (d <= far) & (back % 0.15 < 0.095)
        if not big:
            bars &= order <= max(st["lines"], 0) + 0.05
        rgb *= (1 - 0.9 * bars)[:, None]
        rgb += c[colour] * (bars * loud)[:, None]
