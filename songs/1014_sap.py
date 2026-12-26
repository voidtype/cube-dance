"""Sap. One fat amber bead creeps down the front of the frame with a dark speck caught inside it, slow and heavy,
stretching as it goes. When the beat comes somebody taps the trunk: green wood shudders up the posts with each
kick, every note of the hook squeezes a fresh bead out at the top, and the beads run down both front posts in
lurches. They set hard on the floor, the amber rises, and each snare cracks it with white-hot splits that branch
out from the front. Every eight bars it shatters and starts filling again. In a build the bass is gone and the trunk
strains: green grain races up both front posts and amber wells in from the corners of the top rail. The first heavy
kick after that is the drop: amber floods up all four posts from the floor in one beat, and on the next it cracks white.
"""
from math import exp, sin

import numpy as np

from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "au seve (Stanton Warriors Re Bash)", "artist": "Julio Bashmore ", "bpm": 130.0, "seconds": 288}
SWATCHES = {"amber": "#ff7a00", "honey": "#ffc040", "resin": "#a82800", "wood": "#2fb52a", "split": "#fff3cf"}
END = 5.4  # metres from the middle of the top edge, down a post, to the middle of the floor edge


class Tap:
    """Hears the first heavy kick after the bass has been away, on the kick itself."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.heard = 0.0
        self.peak, self.gap, self.ready, self.since, self.hit = 1e-3, 0.0, 0.0, 999.0, False

    def hear(self, f, beats):
        self.since, self.heard, self.hit = min(999.0, self.since + beats), self.heard + beats, False
        wave = f.audio.wave
        if wave is None or len(wave) < 64 or f.dt <= 0:
            return self
        total = np.cumsum(np.asarray(wave, np.float32).mean(axis=1))
        low = float(((total[12:] - total[:-12]) / 12).std())
        self.ready = 0.6 if self.gap > 2.5 else self.ready - beats  # a kick takes a frame or two to swell
        if low > 0.7 * self.peak and self.ready > 0 and self.since > 16 and self.heard > 8 and low > 0.05:
            self.hit, self.since, self.ready = True, 0.0, 0.0
        self.gap = self.gap + beats if low < 0.45 * self.peak else 0.0
        self.peak = max(low, self.peak * exp(-f.dt / 60), 1e-3)
        return self


def setup(cube):
    x, y, z = cube.xyz.astype(np.float32).T
    side = np.abs(z) < 1.02
    out = np.abs(np.where(side & (np.abs(x) > 1.0) & (np.abs(y) > 1.0), z, x))
    post = np.abs(y) < 1.02
    run = np.where(post, 2.7 - y, np.where(y > 0, out, 5.4 - out))
    rng = cube.rng
    # Cracks: crooked sheets through the block. The frame shows where they come out.
    cracks = []
    for _ in range(6):
        d = np.full(cube.n, 9.0, np.float32)
        for _ in range(4):
            n = rng.normal(size=3)
            n /= np.linalg.norm(n)
            bend = 0.10 * np.sin(7 * (cube.xyz @ rng.normal(size=3)) + rng.random() * TAU)
            d = np.minimum(d, np.abs(cube.xyz @ n + bend - rng.uniform(-0.9, 0.9)))
        cracks.append(d.astype(np.float32))
    near = np.where(z > 1.0, 1.0, np.where(side, 0.36, 0.12)).astype(np.float32)
    cracks = [d.astype(np.float32) for d in cracks]
    return {
        "hero": Hero("stab", 220, 1500), "score": Score(), "at": Place(cube), "x": x, "y": y, "z": z,
        "slot": np.clip(run / (END + 0.02) * 1023, 0, 1023).astype(np.int16), "run": run.astype(np.float32),
        "way": np.linspace(0, END + 0.02, 1024, dtype=np.float32), "left": (x < 0).astype(np.float32), "near": near, "post": (post & (np.abs(x) > 1.0)).astype(np.float32),
        "front": (z > 1.0).astype(np.float32), "cracks": cracks, "far": np.sqrt(x**2 + (y + 1.3)**2 + (z - 1.3)**2),
        "wave": (0.35 * np.sin(2.3 * x + 1.0) + 0.65 * np.sin(1.7 * z - 1.9 * x)).astype(np.float32),
        "beads": [], "next": 0, "push": 0.0, "kick": 9.0, "snare": 9.0, "crack": 0, "level": 0.0, "burst": 99.0,
        "scene": 0, "tap": Tap(), "big": 99.0, "clock": 0.0, "lone": 0.7, "rise": 0.0, "strain": 0.0, "pulse": 0.0,
    }


def add(rgb, amount, colour):
    rgb += amount[:, None] * colour


def bead(run, at, size, stretch):
    """Round and hard in front, drawn out behind, with a dark speck in its belly."""
    off = run - at
    body = np.where(off > 0, np.clip((size - off) * 14, 0, 1), np.clip(1 + off / (size + stretch), 0, 1) ** 1.3)
    speck = np.clip((np.abs(off + 0.02) - 0.055) * 30, 0, 1)
    return body * speck, np.clip(1.3 - np.abs(off - size * 0.55) * 14, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    drive = float(max(s.drive, 0.9 * s.ear.drive))  # back at once after a gap
    rumble, level, shine_ = float(ear.rumble), float(h.level), float(h.shine)
    x, y, z, run, near = st["x"], st["y"], st["z"], st["run"], st["near"]
    if f.discontinuity:
        st["beads"].clear()
        st["tap"].clear()
        st.update(kick=9.0, snare=9.0, burst=99.0, level=0.0, big=99.0, rise=0.0, strain=0.0)
    landed = st["tap"].hear(f, beats).hit
    if landed or st["tap"].since < 4:
        drive = 1.0  # the ears need a moment to believe it, the eyes don't
    alive = min(1.0, 3 * f.energy)
    busy = drive > 0.45
    st["clock"] += beats
    for k in ("kick", "snare", "burst", "big"):
        st[k] += beats
    if busy and ear.beat:
        st["kick"], st["push"] = 0.0, 1.0
    if busy and ear.snap and st["snare"] > 0.9:
        st["snare"] = 0.0
        st["crack"] = (st["crack"] + 1) % len(st["cracks"])
    early = s.opened < 120 and st["tap"].since > 900  # the opening holds back until the first big hit
    if landed:
        st["big"], st["burst"], st["level"], st["kick"] = 0.0, 99.0, 1.0, 0.0
        st["beads"].clear()
    elif s.scene != st["scene"] and busy and st["big"] > 16:
        st["burst"], st["level"] = 0.0, 0.1
    big = st["big"]
    flare = exp(-big / 5) if big < 20 else 0.0
    flood = 1.0 if big < 8 else max(0.0, 1 - (big - 8) / 5)  # the drop fills it, holds it eight beats and lets it sink
    st["scene"] = s.scene
    act = (s.scene + s.drops) % 3
    st["push"] *= exp(-beats / 0.35)

    # --- the set amber: rises from the floor while the beat runs, and sinks away in a breakdown
    st["level"] += ((1.0 if busy else 0.0) - st["level"]) * (1 - exp(-beats / (22 if busy else 5)))
    rest = -1.38 + (0.35 + (0.15 if early else 0.70) * st["level"]) * drive + 0.10 * st["wave"] * drive * (0.5 + rumble)
    top = rest + flood * (min(1.0, 0.15 + big) * 2.42 - 1.38 - rest)
    if flood:  # it stands in all four posts, not only at the front
        near = near + flood * np.maximum(0.62 - near, 0)
    deep = top - y
    block = np.clip(deep * 22, 0, 1)
    skin = np.clip(1.4 - np.abs(deep - 0.03) * 20, 0, 1)
    glow = (0.20 + 0.42 * rumble + 0.20 * exp(-st["kick"] * 1.6) + 0.45 * flare) * drive * near * (0.5 if early else 1.0)
    if flood:  # deep orange, not yellow
        glow = np.minimum(glow + flood * near * (0.42 + 0.25 * exp(-st["kick"] * 1.6)), 0.92)
    warm = np.maximum(np.clip(1 - deep * 1.1, 0, 1), 0.8 * flood)[:, None]
    rgb += (c["resin"] + (c["amber"] - c["resin"]) * warm) * (block * glow)[:, None]
    add(rgb, skin * drive * near * (0.75 - 0.35 * flood), c["honey"])

    if drive > 0.05:
        # kick: the wood shudders, floor to top
        k = st["kick"]
        climb = -1.3 + 3.6 * k
        shock = np.clip(1.2 - np.abs(y - climb) * 3.4, 0, 1) * st["post"] * exp(-k * 0.9)
        add(rgb, shock * drive * near * (0.6 if early else 0.95), c["wood"])
        add(rgb, (y > 1.0) * st["front"] * np.clip(1 - np.abs(k - 0.72) * 5, 0, 1) * drive * 0.55, c["wood"])
        if act == 1 and not early and big > 8:  # the rings of the trunk, growing outwards across the front
            ring = (np.hypot(x, y) - 0.12 * st["clock"]) / 0.27 % 1.0 < 0.34
            add(rgb, ring * st["front"] * (y > top) * drive * 0.5, c["resin"] + 0.25 * c["amber"])
        elif act == 2 and not early and big > 8:  # the block grows down from the top as well
            roof = np.clip((y - 1.35 + (0.30 + 0.30 * st["level"]) - 0.12 * st["wave"]) * 22, 0, 1)
            add(rgb, roof * glow * 0.8, c["amber"])

    # --- snare: it cracks, from the front of the floor outwards
    q = st["snare"]
    if q < 2.5:
        gap = st["cracks"][st["crack"]]
        reach = np.clip((0.5 + q * 9 - st["far"]) * 4, 0, 1)
        held = exp(-q * 0.9) * drive * reach * np.clip((top + 0.9 - y) * 6, 0, 1)
        rgb *= (1 - 0.9 * held * np.clip((0.17 - gap) * 20, 0, 1))[:, None]
        add(rgb, np.clip(1.5 - gap * 22, 0, 1) * held * (0.5 + 0.5 * near), c["split"])

    # --- a beat after the flood the whole block cracks white, and the splits stay in it, black
    if 0.9 < big < 12:
        gap = np.minimum(st["cracks"][0], st["cracks"][3])
        rgb *= (1 - 0.95 * min(1.0, (12 - big) / 3) * np.clip((0.15 - gap) * 20, 0, 1))[:, None]
        add(rgb, np.clip(1.7 - gap * 13, 0, 1) * near * (y < top + 0.1) * exp(-(big - 0.9) / 1.3) * 1.1, c["split"])

    # --- every eight bars it shatters, and the pieces fly up
    b = st["burst"]
    if b < 6:
        gap = st["cracks"][(st["crack"] + 3) % 6]
        piece = gap > 0.10
        front_ = -1.4 + 1.5 * b
        shards = piece * np.clip((y - front_ + 1.0) * 5, 0, 1) * np.clip((front_ - y + 0.3) * 8, 0, 1)
        add(rgb, shards * near * exp(-b / 3) * 0.55, c["honey"])

    # --- a build: loud, but the bass is away. The trunk strains, and amber wells in along the top from both corners
    st["pulse"] = 1.0 if ear.beat else st["pulse"] * exp(-beats / 0.4)
    st["rise"] += (float(np.clip((f.energy - 0.70) / 0.2, 0, 1)) * (not busy) - st["rise"]) * (1 - exp(-beats / (0.1 if busy else 3)))
    rise = st["rise"]
    st["strain"] = min(1.0, st["strain"] + beats * rise / 32) if rise > 0.08 else 0.0
    if rise > 0.02:
        strain, pulse = st["strain"], st["pulse"]
        grain = (y * 1.6 + 0.3 * st["wave"] - (0.5 + 0.8 * strain) * st["clock"]) % 1.0 < 0.30 + 0.12 * pulse
        add(rgb, grain * st["post"] * near * rise * (0.16 + 0.30 * pulse), c["wood"])
        well = (y > 1.0) & (np.abs(x) > 1.3 - 1.05 * strain)
        hang = (y > 1.0 - (0.15 + 0.55 * strain) * (0.8 + 0.2 * pulse)) & (st["post"] > 0)
        add(rgb, (well | hang) * near * rise * (0.22 + 0.10 * strain + 0.10 * pulse), c["amber"])
    rgb *= alive * (1 - 0.3 * shine_ * (1 - flood)) * (1.0 if st["tap"].since < 20 else s.light)

    # --- the hero: the beads
    if busy and h.note and big > 2 and (not st["beads"] or st["beads"][-1][0] > 0.25):
        st["next"] += 1
        both = s.storm > 0.5 and st["next"] % 4 == 0
        st["beads"] = st["beads"][-5:] + [[0.0, 2 if both else st["next"] % 2, 0.16 + 0.07 * level]]
    way = st["way"]
    sides = np.zeros((2, 2, len(way)), np.float32)  # left and right: amber, wet
    speed = 0.35 + 3.4 * st["push"] if busy else 0.12
    for one in st["beads"]:
        one[0] += beats * speed * (1.0 + 0.25 * one[1])
        body, wet = bead(way, one[0], one[2], 0.35 + 0.6 * st["push"])
        for lane in (0, 1):
            if one[1] in (lane, 2):
                np.maximum(sides[lane, 0], body, out=sides[lane, 0], casting="same_kind")
                np.maximum(sides[lane, 1], wet, out=sides[lane, 1], casting="same_kind")
    st["beads"] = [o for o in st["beads"] if o[0] < END + 0.3]
    amber, shine = np.where(st["left"] > 0, sides[0][:, st["slot"]], sides[1][:, st["slot"]])
    if not busy:  # one alone, creeping, at the front only
        st["lone"] += beats * (0.05 + 0.10 * level)
        if st["lone"] > END:
            st["lone"] = 0.6
        body, wet = bead(run, st["lone"], 0.32 + 0.05 * sin(TAU * st["clock"] / 8), 0.9)
        only = st["front"] * st["left"] * (1 - drive) * (1 - 0.7 * rise)
        amber, shine = np.maximum(amber, body * only), np.maximum(shine, wet * only)
        # the smear it leaves, thin and dark
        trail = np.clip((st["lone"] - run) * 6, 0, 1) * (run > 0.2) * only
        add(rgb, trail * alive * 0.45 * s.light, c["resin"])
        # and the trunk on the other side breathes with the bass
        grain = (y * 2.2 + 0.4 * st["wave"] - 0.05 * st["clock"]) % 1.0 < 0.3
        add(rgb, grain * st["front"] * (1 - st["left"]) * st["post"] * alive * (1 - drive) * (1 - rise) * (0.15 + 0.45 * rumble) * s.light, c["wood"])
    amber, shine = amber * near, shine * near
    lit = alive * (float(np.clip((big - 2) / 3, 0, 1)) if big < 20 else s.hero_light)
    rgb *= (1 - 0.85 * np.maximum(amber, shine) * lit)[:, None]
    add(rgb, amber * lit * (0.8 + 0.2 * level), c["amber"])
    add(rgb, shine * lit * 0.8, c["honey"])
