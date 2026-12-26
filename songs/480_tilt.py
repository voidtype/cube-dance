"""A pinball table that somebody keeps cheating. A chrome ball cracks off acid-orange bumpers at the cube's
corners, one hit for every stab of the bass, two pairs of cobalt flippers bat from the floor up the posts,
and each kick in the drop nudges the whole table sideways.

Before a drop the plunger is pulled back down one post. The drop is TILT: a red sheet slumps across the
frame, everything goes dead except the ball rolling away, then all eight bumpers fire at once. The scenes
after it: bumpers, flippers, score reels climbing the posts until they pay out, and multiball.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Offender", "artist": "Dimension", "bpm": 174, "seconds": 223}
SWATCHES = {"acid": "#ff7a00", "chrome": "#eaf4ff", "cobalt": "#1238ff", "tilt": "#ff0a1e"}
KNOBS = {"nudge": Knob(1.0, 0, 1.5), "ball": Knob(1.0, 0.6, 1.5)}
TURNS = (4, 2, 1)
REELS = 10  # blocks on a score reel


class Ball:
    def __init__(self, at, turn):
        self.at, self.to, self.gone = at, at ^ turn, 0.0

    def hit(self, rng, flat=False):
        """Arrive, and leave for another bumper. Which one was hit?"""
        came, self.at, self.gone = self.at, self.to, 0.0
        ways = [self.at ^ d for d in TURNS if self.at ^ d != came and not (flat and d == 2)]
        self.to = ways[int(rng.integers(len(ways)))]
        return self.at

    def place(self, corners):
        far = 1 - np.exp(-self.gone * 1.9)  # off like a shot, then slowing towards the next one
        return corners[self.at] + (corners[self.to] - corners[self.at]) * min(0.86, far)


def setup(cube):
    g = Place(cube)
    p = cube.xyz.astype(np.float32)
    corners = np.asarray(cube.corner_xyz, np.float32)
    # Every light's neighbour a few places to the side, for the nudge
    slide = np.tile(np.arange(cube.n), (25, 1))
    for run in cube.runs:
        gone = p[run.stop - 1] - p[run.start]
        if abs(gone[0]) > 0.9 * np.abs(gone).sum():
            i = np.arange(run.start, run.stop)
            for k in range(25):
                slide[k, i] = np.clip(i - (k - 12) * (1 if gone[0] > 0 else -1), run.start, run.stop - 1)
    bumpers = []
    for k in range(8):
        gap = np.sqrt(np.square(p - corners[k]).sum(axis=1))
        idx = np.flatnonzero(gap < 1.45)
        bumpers.append((idx, gap[idx], np.flatnonzero(gap < 0.40), np.flatnonzero(np.abs(gap - 0.42) < 0.035)))
    flippers = []
    for a, b in ((0, 4), (5, 1), (4, 5), (1, 0)):  # from this floor corner, along the rail to that one
        floor, along = cube.route(a, b)
        post, up = cube.route(a, a ^ 2)
        flippers.append((floor[(along > 0.10) & (along < 0.44)], post[(up > 0.10) & (up < 0.44)]))
    return {
        "hero": Hero("stab", 160, 1500), "score": Score(), "at": g, "p": p, "corners": corners, "slide": slide,
        "bumpers": bumpers, "flippers": flippers, "rng": cube.rng,
        "balls": [Ball(0, 4), Ball(7, 4), Ball(2, 1)], "fired": np.full(8, 99.0), "points": 0, "pay": 9.0,
        "bat": 9.0, "side": 0, "push": 9.0, "way": 1, "roll": 0.0,
    }


def add(rgb, tint, amount):
    on = np.flatnonzero(amount)
    rgb[on] += np.asarray(amount[on], np.float32)[:, None] * np.asarray(tint, np.float32)


def bumper(rgb, st, k, c, light, storm, thump):
    """A rubber ring round a corner. Hit, it flares and throws two hard rings out along the edges."""
    idx, gap, core, ring = st["bumpers"][k]
    old = st["fired"][k]
    rgb[ring] += c["acid"] * ((0.8 if storm else 0.38) * light)
    glow = float(np.exp(-old / (0.8 if storm else 0.5)))
    fill = max(1.1 * glow, (0.22 + 0.45 * thump) if storm else 0.0)
    if fill > 0.02:
        rgb[core] += c["acid"] * (fill * light)
    if old < 1.8:
        out = 0.45 + 0.85 * (1 - np.exp(-old / 0.4))
        fat = 1.7 if storm else 1.0
        on = idx[(np.abs(gap - out) < 0.075 * fat) | (np.abs(gap - out + 0.26) < 0.045 * fat)]
        rgb[on] += c["acid"] * (1.3 * min(1.0, 2.2 * glow) * light)


def chrome(rgb, st, where, size, c, light, tail=None):
    p = st["p"]
    d = np.square(p - where).sum(axis=1)
    if tail is not None:  # the streak behind it, along the edge it's on
        v = where - tail
        long = float(np.sqrt(np.square(v).sum())) + 1e-6
        u = (p - tail) @ (v / long).astype(np.float32)
        near = np.square(p - tail).sum(axis=1) - u * u
        back = long - u
        add(rgb, c["chrome"], (near < 0.075) * (u > 0.25) * (back > 0) * np.clip(1 - back / 0.9, 0, 1) ** 2 * 0.6 * light)
    on = d < size * size
    rgb[on] = c["chrome"] * light


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats, rng = s.ear, f.dt / s.span, st["rng"]
    if f.discontinuity:
        st["fired"][:], st["points"], st["pay"] = 99.0, 0, 9.0
    st["fired"] += beats
    for name in ("pay", "bat", "push"):
        st[name] += beats
    alive = min(1.0, 3 * f.energy)
    storm = s.storm > 0.5 and s.drops > 0
    resting = not storm and s.drive < 0.4 and s.calm > 3
    scene = (s.scene + max(0, s.drops - 1)) % 4 if storm else -1
    dead = s.since < 1.5
    balls = st["balls"][: 3 if scene == 3 else 1]
    size = 0.25 * f.knob["ball"] * (0.85 + 0.15 * f.size)

    if s.drop:
        st["way"], st["roll"] = -st["way"], 0.0
        st["fired"][:] = 9.0
    if (h.note or storm and ear.beat and h.since > 0.55 * s.span) and not dead:
        for i, ball in enumerate(balls):
            if i == 0 or st["points"] % 3 == i:
                st["fired"][ball.hit(rng, flat=resting)] = 0.0
        st["points"] += 1
        if st["points"] > REELS:
            st["points"], st["pay"] = 0, 0.0
    for ball in balls:
        ball.gone += beats * (0.35 if resting else 1.0)
    if ear.snap and st["bat"] > 0.6:
        st["bat"], st["side"] = 0.0, 1 - st["side"]
    if ear.kick and storm and st["push"] > 0.7:
        st["push"], st["way"] = 0.0, -st["way"]

    if dead:
        # TILT. The table slumps, then it's only the ball, running away along the floor.
        q = turned(st["p"], roll=st["way"] * 0.62 * max(0.0, 1 - s.since / 1.0), at=(0, 0.45 - 1.65 * min(1.0, s.since) ** 2, 0))
        if s.since < 1.0:
            add(rgb, c["tilt"], (np.abs(q[:, 1]) < 0.62 - 0.4 * s.since) * 1.0)
        u = (s.since - 0.3) / 1.2 * 2 - 1
        if s.since > 0.3:
            for z in (-1.3, 1.3):
                x = np.array([st["way"] * 1.3 * u, -1.3, z], np.float32)
                chrome(rgb, st, x, 0.30, c, 1.0, np.array([-st["way"] * 1.5, -1.3, z], np.float32))
        return
    if s.since - beats < 1.5:  # and all eight at once
        st["fired"][:] = 0.0

    # The bumpers. In the intro only those the ball has found are alive.
    for k in range(8):
        found = storm or st["fired"][k] < 5
        if found or s.drive > 0.5 and s.opened // 16 > k:
            bumper(rgb, st, k, c, alive * (0.45 if resting else 1.0 if storm else 0.8), storm, ear.thump)

    if resting:
        # The table asleep: lane lights blink round the floor one at a time
        lane = np.floor(g.around * 24)
        add(rgb, c["cobalt"], (st["p"][:, 1] < -1.15) * (lane % 6 == ear.beats % 6) * (0.8 * alive))

    if scene in (1, 3) or not storm and s.drive > 0.5 and s.opened >= 16:
        # Flippers: flat on the floor, and up against the posts on the snare
        up = st["bat"] < 0.45
        for i, (floor, post) in enumerate(st["flippers"]):
            flip = up and i % 2 == st["side"]
            rgb[post if flip else floor] += c["cobalt"] * (1.4 if flip else 0.75 if storm else 0.40) + c["chrome"] * (0.45 * flip * storm)
    if scene == 2:
        # Score reels: a block on every post for every hit, and a pay-out from the top down
        level = (g.y * 0.5 + 0.5) * REELS
        block = g.post & (level % 1 < 0.72)
        add(rgb, c["cobalt"], block * (level < st["points"]) * 1.0)
        add(rgb, c["chrome"], block * (np.floor(level) == st["points"] - 1) * (0.4 + 0.6 * ear.thump))
        if st["pay"] < 2:
            fall = REELS * (1 - st["pay"] / 2)
            add(rgb, c["acid"], block * (np.abs(level - fall) < 2.2) * 1.0)

    if s.togo < 16 and not storm:
        # The plunger, pulled down against its spring
        pull = 0.92 - 0.80 * (1 - s.togo / 16) ** 0.8
        y = g.y * 0.5 + 0.5
        mine = g.post & (g.quarter == 0)
        coils = (y / max(pull, 0.1) * 9) % 1 < 0.5
        add(rgb, c["cobalt"], mine * (y < pull) * coils * 0.8)
        add(rgb, c["tilt"], mine * (np.abs(y - pull) < 0.045) * 1.0)

    rgb *= s.light
    for ball in balls:
        chrome(rgb, st, ball.place(st["corners"]), size, c, s.hero_light * max(0.25, alive), st["corners"][ball.at])

    # The nudge: the whole picture jumps sideways and rocks back
    if storm and st["push"] < 1:
        k = int(round(12 * st["way"] * np.exp(-st["push"] / 0.22) * np.cos(st["push"] * 9) * min(1.0, f.knob["nudge"])))
        if k:
            rgb[:] = rgb[st["slide"][12 + k]]
