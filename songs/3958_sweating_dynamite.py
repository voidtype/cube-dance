"""Old dynamite sweating in a shed. Brick-red sticks of uneven length lie tied in the top left corner of the
front. Straw-pale beads push out of the paper, fatten, and slip a little down the frame on every kick. On the
right front post one bead stretches for a bar, lets go and is caught in a teal glove, again and again.

While the drums play a fuse burns along the floor and up to the bundle, more sticks turn up at the back, and
sweat runs down every post.

When the bass goes away there's only the red bundle. When it comes back the hand is late: a hard white ring leaps
from the floor up all four posts to the roof within a beat, and what's left is eight glowing corners, popping on
the beat, with splinters of red paper flung along the edges, front and back. Eight bars later the shed is quiet
again and the sweating goes on. Every second blast throws its splinters the other way round.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "8568136_Sweat_(Original Mix)", "artist": "", "bpm": 108, "seconds": 328}
SWATCHES = {"brick": "#c22a12", "straw": "#ffe384", "glove": "#0fb59c", "white": "#fff4e2",
            "ember": "#ff5208", "smoke": "#5a69a8"}
BEADS = 5
EDGE = 0.72                 # the front frame is outside this, in units of half a cube
WRECK = 32                  # beats of wreckage before the shed is back
FRONT = (3, 5, 7, 1)        # the front corners in the order they pop, each with the back one across from it


def path(s, side):
    """Where a bead is after going s edges from the bundle: down the left post, or along the top and down."""
    s = np.clip(s, 0, 1.95)
    first, then = np.minimum(s, 1), np.maximum(s - 1, 0)
    down = np.stack((-0.88 + 1.76 * then, 0.88 - 1.76 * first), 1)
    over = np.stack((-0.88 + 1.76 * first, 0.88 - 1.76 * then), 1)
    return np.where(side[:, None], over, down), np.where(side, s >= 1, s < 1)


class Weight:
    """Hears the bass go away and come back: ``gone`` is beats without it, ``hit`` is True as it lands."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.now = self.slow = self.gone = self.heard = 0.0
        self.top, self.since, self.hit = 0.02, 99.0, False

    def hear(self, f, beats):
        wave, dt = f.audio.wave, f.dt
        self.hit = False
        if dt <= 0:
            return self
        low = 0.3 * f.audio.bass
        if wave is not None and len(wave) >= 32:
            total = np.cumsum(np.asarray(wave).mean(axis=1, dtype=np.float64))
            n = max(1, len(total) // 16)
            low = float(np.sqrt(np.mean(np.square((total[n:] - total[:-n]) / n))))
        self.now += (low - self.now) * (1 - np.exp(-dt / (0.02 if low > self.now else 0.12)))
        was = self.slow
        self.slow += (low - self.slow) * (1 - np.exp(-dt / 2.5))
        self.since += beats
        self.heard += beats
        if self.now < 0.36 * self.top:
            self.gone += beats
        if self.since > 6.5 and self.heard > 8:
            back = self.gone > 2 and self.now > 0.60 * self.top
            woke = self.gone > 40 and self.now > 2.1 * was
            heavier = self.now > 1.25 * self.top and self.heard > 64 and self.since > 24
            self.hit = bool(self.now > 0.10 and (back or woke or heavier))
        if self.hit:
            self.since = 0.0
        if self.hit or self.now > 0.60 * self.top:
            self.gone = 0.0
        self.top = max(self.now, self.top * np.exp(-dt / 60))
        return self


def setup(cube):
    g = Place(cube)
    front = np.flatnonzero(g.z > EDGE)
    x, y = g.x[front], g.y[front]
    # The bundle: three sticks down the post and three along the beam, none the same length
    post, beam = x < -EDGE, y > EDGE
    down, over = np.clip((x + 1) / 0.28 * 3, 0, 2.99), np.clip((1 - y) / 0.28 * 3, 0, 2.99)
    long_down = np.array([1.25, 0.80, 1.02])[down.astype(int)]
    long_over = np.array([0.98, 1.30, 0.72])[over.astype(int)]
    far_down, far_over = 1 - y, x + 1
    stick = (post & (far_down < long_down)) | (beam & (far_over < long_over))
    far = np.where(post, far_down, far_over)
    twine = stick & ((np.abs(far - 0.42) < 0.035) | (np.abs(far - 0.60) < 0.035))
    paper = stick & ~(np.abs(far - 0.51) < 0.16)
    end = stick & (far > np.where(post, long_down, long_over) - 0.08)
    glove = ((y < -EDGE) & (x > 0.36) | (x > EDGE) & (y < -0.50))
    at = np.stack((g.x, g.y, g.z), 1)
    signs = np.sign(cube.corner_xyz)
    corner = np.array([np.sqrt(np.square(at - 0.9 * c).sum(1)) for c in signs], np.float32)
    routes = [cube.route(a, b) for a, b in ((3, 7), (7, 5), (5, 1), (1, 3), (7, 3), (5, 7), (1, 5), (3, 1))]
    # the back face, and the depth rails that lead round to it
    behind = [cube.route(a, b) for a, b in ((2, 6), (6, 4), (3, 2), (4, 0), (0, 2), (7, 6), (6, 2), (5, 4), (2, 0), (1, 0))]
    # More sticks, tied in the two top corners at the back: they turn up while the drums play
    depth = np.abs(g.z) < EDGE
    lane = (np.floor((g.x + g.z + 4) * 9) % 3).astype(int)
    long_far = np.array([0.46, 0.22, 0.34])[lane]
    more = (g.z < EDGE) & (g.y > -0.5) & (g.corner | (np.where(depth, g.z + 1, np.where(g.post, 1 - g.y, 1 - np.abs(g.x))) < long_far))
    more &= ~((g.y > EDGE) & (g.z < -EDGE) & (np.abs(g.x) < 0.2))
    far_more = np.where(depth, g.z + 1, np.where(g.post, 1 - g.y, 1 - np.abs(g.x)))
    crate = np.flatnonzero(more)
    crate_tie = (np.abs(far_more[crate] - 0.36) < 0.05).astype(np.float32)
    # The fuse lies along the floor from the glove, then up the left post to the bundle
    (a, ua), (b_, ub) = cube.route(5, 1), cube.route(1, 3)
    keep = ub > 0.13
    fuse, burnt = np.concatenate((a, b_[keep])), np.concatenate((ua, 1 + ub[keep])).astype(np.float32)
    posts = np.flatnonzero(g.post & ~((g.x < 0) & (g.z > 0)))  # the left front one has its own beads
    height = np.where(g.y < 0, g.y + 1, 1.1 * g.arm).astype(np.float32)
    wave = (7.5 * height + 1.9 * corner.argmin(0)).astype(np.float32)
    swirl = (4 * g.x + 3 * g.z).astype(np.float32)
    paper, twine, end, glove = (v.astype(np.float32) for v in (paper, twine, end, glove))
    return {"weight": Weight(), "behind": behind, "crate": crate, "tie": crate_tie, "fuse": fuse,
            "burnt": burnt, "posts": posts, "py": g.y[posts].astype(np.float32), "turn": g.quarter[posts], "sweat": 0.0,
            "burn": 0.0, "full": 0.0, "height": height, "wave": wave, "swirl": swirl, "hero": Hero("bass"), "score": Score(fade=False), "at": g, "front": front, "x": x, "y": y,
            "paper": paper, "twine": twine, "end": end, "glove": glove,
            "corner": corner, "near": corner.argmin(0), "gap": corner.min(0), "routes": routes,
            "s": 0.25 + 0.4 * cube.rng.random(BEADS), "side": np.arange(BEADS) % 2 == 1,
            "size": 0.3 + 0.7 * cube.rng.random(BEADS), "push": 0.0, "next": 0,
            "drip": 0.0, "caught": 9.0, "blast": 999.0, "blasts": 0, "pop": np.zeros(8),
            "chips": [], "beat": 0, "curl": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    w = st["weight"]
    if f.discontinuity:
        st.update(blast=999.0, drip=0.0, caught=9.0, blasts=0, burn=0.0)
        w.clear()
        st["chips"].clear()
    way = 0 if f.freeze else 1
    alive = min(1.0, 4 * f.energy)
    w.hear(f, 0.0 if f.freeze else beats)
    hit = ear.beat or ear.kick
    st["blast"] = min(999.0, st["blast"] + beats)
    st["caught"] += beats
    if ear.beat:
        st["beat"] += 1
    # The bass has gone: nobody breathes, and there's only the bundle
    alone = float(np.clip((w.gone - 0.8) * 3, 0, 1) * np.clip((24 - w.gone) / 4, 0, 1)) * (st["blasts"] > 0 or w.heard > 30)
    st["full"] += (ear.drive * (1 - alone) * (1.0 if st["blasts"] else 0.4) - st["full"]) * (1 - np.exp(-beats / 1.0))
    full = st["full"]
    # The hand is late: the bass is back
    if w.hit:
        st["blast"], st["beat"] = 0.0, 0
        st["blasts"] += 1
        st["drip"] = 0.0
        st["chips"].clear()
        st["pop"][:] = 1.0
    age = st["blast"]
    after = float(np.clip((WRECK + 1 - age) / 2, 0, 1)) * (1 - alone if age > 4 else 1)  # then the shed again
    shed = 1 - after
    front, x, y = st["front"], st["x"], st["y"]
    part = np.zeros((len(front), 3), np.float32)

    # --- the shed -----------------------------------------------------------------------
    st["push"] = 1.0 if hit else st["push"] * np.exp(-beats / 0.22)
    st["s"] += way * beats * (0.02 + 0.20 * st["push"]) * (0.5 + 0.5 * st["size"])
    if hit:
        st["size"] = np.minimum(1.0, st["size"] + 0.10)
    gone = st["s"] > np.where(st["side"], 1.05, 1.45)
    if gone.any():
        k = np.flatnonzero(gone)
        st["s"][k] = 0.12 + 0.5 * f.cube.rng.random(len(k))
        st["size"][k] = 0.15
    if shed > 0.01:
        act = min(2, s.opened // 32)
        breath = 0.42 + 0.12 * act + 0.45 * ear.thump
        part += c["brick"] * (st["paper"] * breath * shed)[:, None]
        part += c["straw"] * ((st["twine"] * 0.35 * (1 - alone) + st["end"] * 0.5 * ear.thump) * shed)[:, None]
        many = 3 + act if alone < 0.5 else 0
        where, upright = path(st["s"][:many], st["side"][:many])
        for i in range(min(many, BEADS)):
            fat = 0.09 + 0.05 * st["size"][i]
            # only its place along the frame counts, so it goes round the whole truss
            along, other = (y, x) if upright[i] else (x, y)
            a, b = (1, 0) if upright[i] else (0, 1)
            k = np.flatnonzero((np.abs(along - where[i, a]) < fat) & (np.abs(other - where[i, b]) < 0.2))
            part[k] = part[k] * (1 - shed) + c["straw"] * ((0.5 + 0.4 * st["push"]) * shed)
    rgb[front] += part * alive
    quiet = shed * alive * (1 - alone)
    if quiet > 0.01:
        # the fuse: a cord on the floor, a spark that eats it in four bars, and hot ash behind it
        st["burn"] = (st["burn"] + way * beats / 16 * (0.4 + 0.6 * full)) % 1.0
        at, u = 2.05 * st["burn"], st["burnt"]
        ash = np.clip(1 - (at - u) / 0.6, 0.0, 1) * (u < at)
        cord = (u >= at) * ((u * 11) % 1.0 < 0.55)
        spark = np.clip(1.5 - np.abs(u - at) / (0.07 + 0.05 * ear.crack), 0, 1)
        rgb[st["fuse"]] += (c["ember"] * (ash * (0.35 + 0.55 * full))[:, None] + c["straw"] * (cord * 0.10)[:, None]
                            + c["white"] * (spark * 1.1)[:, None]) * quiet
    if full * quiet > 0.02:
        # more bundles, and sweat that runs a step down every post on each beat
        loud = full * quiet
        rgb[st["crate"]] += (c["brick"] * ((1 - st["tie"]) * (0.40 + 0.70 * st["push"]))[:, None]
                             + c["straw"] * (st["tie"] * 0.7)[:, None]) * loud
        st["sweat"] += way * beats * (0.08 + 0.60 * st["push"])
        run = (0.5 * (1 - st["py"]) - 0.5 * st["sweat"] + 0.25 * st["turn"]) % 1.0
        bead = np.clip((0.08 - np.abs(run - 0.5)) * 25, 0, 1)
        rgb[st["posts"]] += c["straw"] * (0.75 * bead * loud)[:, None]

    # --- what's left after the blast: eight smoking corners --------------------------------
    st["pop"] *= np.exp(-beats / 0.45)
    if ear.beat and after > 0.5 and age > 0.5:
        a = FRONT[st["beat"] % 4]
        st["pop"][a] = st["pop"][a ^ 7] = 1.0
        turn = st["beat"] if st["blasts"] % 2 else -st["beat"]
        st["chips"] = st["chips"][-7:] + [[0.0, st["routes"][turn % 8]], [0.0, st["behind"][turn * 3 % 10]]]
    if after > 0.01:
        near, gap, pop = st["near"], st["gap"], st["pop"][st["near"]]
        st["curl"] += way * beats * 0.35
        core = np.clip((0.34 + 0.42 * pop - gap) * 9, 0, 1)
        rgb += c["ember"] * (core * (0.60 + 0.9 * pop) * after)[:, None]
        rgb += c["white"] * (np.clip((0.22 - gap) * 9, 0, 1) * pop**2 * 0.6 * after)[:, None]
        # smoke climbs the posts in broken puffs, and thins as it goes
        height, turn = st["height"], 6.283 * st["curl"]
        puff = np.sin(st["wave"] - turn) + 0.5 * np.sin(st["swirl"] + 0.4 * turn)
        smoke = np.clip((puff - 0.85) * 4, 0, 1) * np.clip(1.15 - height, 0, 1) * (gap > 0.2)
        rgb += c["smoke"] * (smoke * 0.95 * after * alive)[:, None]
        for chip in st["chips"]:
            chip[0] += way * beats
            idx, along = chip[1]
            head = 1.25 * (1 - np.exp(-1.3 * chip[0]))
            bar = np.clip((0.16 - np.abs(along - head)) * 40, 0, 1) * np.exp(-chip[0] / 1.6)
            rgb[idx] += c["brick"] * (bar * 2.2 * after)[:, None]
        st["chips"] = [q for q in st["chips"] if q[0] < 4]
        # later in the wreckage, a smaller ring goes out from the floor every bar
        if age > 4:
            small = age % 4
            d = st["corner"][5 if int(age / 4) % 2 else 1]
            ring = np.clip((0.11 - np.abs(d - 1.3 * small)) * 22, 0, 1) * np.clip(1 - small / 2.2, 0, 1)
            rgb += c["straw"] * (ring * after * alive)[:, None]
    # The blast: a hard white ring off the floor, up all four posts and into the roof within a beat
    if age < 5:
        rise = min(1.0, age / 0.85)
        level = -1.12 + 2.24 * rise**0.8
        under = level - g.y
        if rise < 1:
            rgb *= np.clip(0.05 + under * 4, 0, 1)[:, None]
        cool = np.exp(-max(0.0, age - 0.85) / 1.3)
        heat = np.clip(under * 5, 0, 1) * (0.45 + 0.55 * np.clip((g.y + 1.2) / 2 + 0.3 - 0.35 * max(0.0, age - 1), 0, 1))
        rgb += c["ember"] * (heat * 1.1 * cool)[:, None]
        ring = np.clip((0.34 - np.abs(under)) * 14, 0, 1) * (1.0 if rise < 1 else np.exp(-(age - 0.85) / 0.55))
        rgb += c["white"] * (ring * 1.6)[:, None]

    # --- the one bead everybody watches ----------------------------------------------------
    if shed > 0.01:
        st["drip"] = min(1.0, st["drip"] + way * beats / 4)
        if ear.beat and st["beat"] % 4 == 0 and st["drip"] > 0.6:
            st["drip"], st["caught"] = 0.0, 0.0
        q = st["drip"]
        part = np.zeros((len(front), 3), np.float32)
        post = x > EDGE
        stretch = min(1.0, q / 0.82)
        tip = 0.66 - 0.75 * stretch**2.2
        if q > 0.82:
            tip = -0.09 - 0.60 * ((q - 0.82) / 0.18) ** 2
        fat = 0.09 + 0.07 * stretch + 0.04 * h.level
        off = np.hypot((x - 0.87) * 0.8, (y - tip) / 1.35)
        bead = np.clip((fat + 0.03 - off) * 18, 0, 1)
        thread = post * (y > tip) * (y < 0.74) * (np.abs(x - 0.87) < 0.05) * (0.5 if q < 0.82 else 0.0)
        root = post * np.clip((y - 0.66) * 12, 0, 1) * 0.35
        part += c["straw"] * np.maximum(root, thread)[:, None]
        part += (c["straw"] * 0.6 + c["white"] * 0.6) * bead[:, None]
        grip = np.exp(-st["caught"] / 0.5)
        part += c["glove"] * (st["glove"] * (0.28 + 0.95 * grip) * (1 - bead))[:, None]
        part += c["white"] * (st["glove"] * grip**2 * (np.hypot(x - 0.87, y + 0.87) < 0.22) * 0.8)[:, None]
        # quieter than the glove: it's brightest when nothing else is going on
        rgb[front] *= (1 - 0.8 * np.clip(bead, 0, 1) * shed * (1 - alone))[:, None]
        rgb[front] += part * (shed * alive * (1 - alone))
