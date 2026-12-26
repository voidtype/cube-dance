"""The horse that knows the way home. Its rider is asleep. All there is to see is a honey-coloured saddle lantern
swaying between the two front posts at waist height, its pool of light sliding along the ground, and four small
hoof sparks tapping one, two, three, four under it. Blue-black hills roll past on the posts and rails. Every eight
bars there's a fork, the reins hang loose, and the lantern goes once round the cube by itself and comes back.
The drop is the smell of the stable. The sparks stretch into a gallop along the ground, the lantern streams out
flat, and a doorway of warm rose light opens across the front, from the middle out, until its whole frame stands
there. Then the horse goes through it: the frame flies past to the back and the next one opens. In between it
jumps gates, the lantern leaping up the posts and coming down hard, while fence posts race by along the rails."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Carry Me On ft Chrom3 (Journeyman Remix)", "artist": "Brookes Brothers", "bpm": 128.0, "seconds": 345}
SWATCHES = {"honey": "#ff9812", "spark": "#ffe2b0", "hill": "#0c22a8", "ridge": "#2f6bff", "rose": "#ff3350"}
KNOBS = {"lantern": Knob(1.0, 0.2, 1.4), "hills": Knob(1.0, 0.0, 1.5)}
PADS = {"door": Pad("fire", "rose")}
HOOVES = (-0.72, 0.24, -0.24, 0.72)


class Slam:
    """Hears the real drop: a deep bass that lands after a gap, or far heavier than any so far."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.low = self.loud = self.full = self.mean = self.gap = 0.0
        self.since, self.count, self.hit = 999.0, 0, False

    def hear(self, f, span):
        beats = f.dt / span
        self.since, self.hit = min(999.0, self.since + beats), False
        wave = f.audio.wave
        if wave is None or len(wave) < 64 or f.dt <= 0:
            return self
        mono = np.asarray(wave, np.float32).mean(axis=1)
        total = np.cumsum(mono)
        loud, low = float(mono.std()), float(((total[26:] - total[:-26]) / 26).std())
        fall = float(np.exp(-f.dt / 0.12))
        self.low, self.loud = max(low, self.low * fall), max(loud, self.loud * fall)
        before = self.full
        self.full = max(self.low, self.full * float(np.exp(-f.dt / 60)), 1e-3)
        lands = self.gap > 1.3 and self.low > 0.6 * self.full or self.low > 1.5 * before
        if lands and self.low > 0.5 * self.loud and loud > 1.3 * self.mean and self.since > 6 and self.mean > 0.02:
            self.hit, self.since, self.count = True, 0.0, self.count + 1
        self.gap = self.gap + beats if self.low < 0.48 * self.full else 0.0
        self.mean += (loud - self.mean) * (1 - float(np.exp(-f.dt / 5)))
        return self


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    facing = np.abs(z) > np.abs(x)
    # The way things go by: along the front to the left, and down both sides to the back
    past = np.where(facing, -x, 1 - z + np.where(x > 0, 0.4, 0)).astype(np.float32)
    return {
        "hero": Hero("voice", 280, 1500), "score": Score(), "slam": Slam(), "at": at, "x": x, "y": y, "z": z,
        "past": past, "low": y < -0.72, "high": y > 0.72, "front": z > 0.7, "post": np.abs(x) + np.abs(z) > 1.62,
        "near": np.where(z > 0.7, 1.0, 0.62).astype(np.float32),
        "clock": 0.0, "scroll": 0.0, "run": 0.0, "hit": np.zeros(4), "tap": 0, "gallop": 0.0, "weight": 0.0,
        "loud": False, "heavy": 0.0, "thud": 0.0, "flare": 0.0, "bright": 0.6, "burst": 99.0,
        "walked": 99.0, "rides": 0,
    }


def render(f, rgb):
    v, c, k = f.state, f.colour, f.knob
    h, dt = v["hero"], f.dt
    s = v["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        v["slam"].clear()
        v.update(clock=0.0, gallop=0.0, weight=0.0, loud=False, heavy=0.0, burst=99.0, walked=99.0, rides=0)
    slam = v["slam"].hear(f, s.span)

    def ease(name, to, up, down=None):
        v[name] += (to - v[name]) * (1 - float(np.exp(-beats / (up if to > v[name] else down or up))))

    # --- where we are: walking, trotting or galloping
    known = f.track is not None and bool(f.track.phrase)
    landed = slam.hit or known and s.drop and slam.since > 16
    since, drops = min(slam.since, s.since if known else 999.0), slam.count + (s.drops if known else 0)
    ease("weight", s.drive, 3.0)
    v["heavy"] = v["heavy"] + beats if s.drive > 0.8 else max(0.0, v["heavy"] - 2 * beats)
    was, v["loud"] = v["loud"], v["weight"] > (0.75 if v["loud"] else 0.92) and (drops > 0 or v["heavy"] > 70)
    landed = landed or f.pad["door"].pressed or v["loud"] and not was and since > 16
    v["clock"] += beats
    if ear.beat:
        v["clock"] += 0.5 * (round(v["clock"]) - v["clock"])
    if landed:
        v["rides"] += v["walked"] > 32
        v["clock"] = v["burst"] = v["walked"] = 0.0
    v["burst"] += beats
    ease("gallop", float(v["loud"] or v["burst"] < 12), 0.5, 2.0)
    go, drive, clock = v["gallop"], s.drive, v["clock"]
    walk = 1 - go
    v["walked"] += beats * (go < 0.3)
    v["thud"] = 1.0 if ear.beat or ear.kick else v["thud"] * float(np.exp(-beats / 0.45))
    v["flare"] = 1.0 if ear.snap else v["flare"] * float(np.exp(-beats / 0.6))
    v["scroll"] += beats * (0.10 + 0.14 * drive + 0.34 * go)
    v["run"] += beats * (0.5 + 1.1 * go)
    ease("bright", 0.55 + 0.5 * h.level, 0.15, 0.8)
    x, y, z, near = v["x"], v["y"], v["z"], v["near"]
    ink = {name: np.zeros(len(x), np.float32) for name in SWATCHES}

    # --- the hills behind: a rolling skyline, jogged by the kick and swollen by the bass
    lie = v["past"] - v["scroll"] % 40
    skyline = 0.52 * np.sin(2.2 * lie) + 0.34 * np.sin(np.float32(1.1) * lie + 1.3)
    skyline += -0.10 + 0.22 * v["thud"] * drive + 0.30 * (ear.rumble - 0.4) * drive
    under = skyline - y
    hills = near * alive * k["hills"] * (0.50 + 0.50 * drive)
    ink["hill"] += (under > 0) * (under < 0.75) * np.clip(1.1 - under, 0, 1) * hills * 0.75
    ink["ridge"] += (np.abs(under) < 0.075 + 0.05 * v["thud"] * drive) * hills * (0.55 + 0.45 * v["thud"])

    # --- the ground: hoof sparks, tapping or stretched into a gallop
    if ear.beat or (drive < 0.4 and int(clock) != int(clock - beats)):
        v["tap"] += 1
        v["hit"][v["tap"] % 4] = 1.0
        if drive > 0.5:  # a trot: the legs move in pairs
            v["hit"][(v["tap"] + 2) % 4] = 1.0
    v["hit"] *= np.exp(-beats / 0.7)
    low = v["low"]
    if walk > 0.01:
        reach = 0.11 + 0.07 * drive
        for hoof, hit in zip(HOOVES, v["hit"]):
            if hit > 0.04:
                step = (np.abs(x - hoof) < reach * (1.6 - 0.6 * hit)) & low
                ink["spark"] += step * (float(hit) * walk * alive * near)
        # trotting, the off-beat knocks sparks off the stones up at the top as well
        chips = v["high"] & ((v["past"] * 2.5 + v["run"] % 20) % 1.0 < 0.22)
        ink["honey"] += chips * (v["flare"] * drive * walk * alive * near * 0.8)

    act = int(clock // 32) % 2 if go > 0.5 else 0
    if go > 0.01:
        # three beats of the hoof and a rest: da-da-dum
        q = clock % 1.0
        legs = float(max(np.exp(-(q % 0.25) / 0.10) * (q < 0.75), 0.25))
        stride = (v["past"] * 1.15 + 20 - v["run"] % 20) % 1.0
        dash = low & (stride < 0.42)
        ink["spark"] += dash * (np.clip(1.1 - stride * 1.6, 0, 1) * go * alive * near * (0.45 + 0.65 * legs))

    # --- the doorway of the stable, or the gates and fences on the way to it
    if go > 0.01 and act == 0:
        turn = clock % 16
        full = go * alive
        glow = 0.62 + 0.38 * v["flare"]
        if turn < 13:
            wide = min(1.0, 0.12 + (int(turn) + min(1.0, 3 * (turn % 1))) / 7) if clock >= 16 else min(1.0, 1.5 * turn + 0.1)
            rise = min(1.0, max(0.0, (turn - 6.5) / 2.5)) if clock >= 16 else min(1.0, 1.2 * turn)
            sill = v["front"] & (np.abs(y) > 0.72) & (np.abs(x) < wide * 1.02)
            jamb = v["front"] & v["post"] & (np.abs(y) > 1 - rise)
            door = sill & ~(low & (ink["spark"] > 0.1)) | jamb
            ink["hill"] *= ~door
            ink["ridge"] *= ~door
            ink["rose"] += door * (full * glow * 0.95)
            edge = v["front"] & (np.abs(y) > 0.72) & (np.abs(np.abs(x) - wide) < 0.06)
            ink["spark"] += edge * (full * (wide < 0.99))
        else:  # through it: the frame flies past to the back
            deep = 1 - 2 * min(1.0, (turn - 13) / 2.2)
            frame = np.abs(z - deep) < 0.20
            ink["rose"] += frame * (full * 1.1)
            trail = (z > deep) & (z < deep + 0.9)
            ink["rose"] += trail * (full * 0.30 * (1 - np.clip(z - deep, 0, 0.9)))
        if v["rides"] >= 2:  # the second ride home is down the lane, with lit fences on both sides
            picket = (v["past"] * 2.2 + 40 - 1.5 * v["run"] % 40) % 1.0 < 0.34
            ink["honey"] += (picket & ~v["front"] & ~v["post"]) * (full * (0.45 + 0.55 * v["thud"]))
    elif go > 0.01:
        full = go * alive
        picket = (v["past"] * 2.2 + 40 - 1.5 * v["run"] % 40) % 1.0 < 0.34
        ink["honey"] += (picket & v["high"]) * (near * full * (0.35 + 0.65 * v["thud"]))
        # the gate: two rose bars across all the posts, ringing with the snare
        gate = v["post"] & (np.abs(np.abs(y + 0.12) - 0.27) < 0.115)
        ink["hill"] *= ~gate
        ink["ridge"] *= ~gate
        ink["rose"] += gate * (near * full * (0.45 + 0.65 * v["flare"]))
        land = clock % 4
        if land < 1.2:  # down on the far side
            splash = low & (np.abs(np.abs(x) - 1.3 * land) < 0.20)
            ink["rose"] += splash * (full * near * (1.2 - land))

    if v["burst"] < 2.5:  # the smell of the stable: the door comes flying out of the back at us
        deep = -1 + 2.0 * min(1.0, v["burst"] / 0.8)
        frame = np.abs(z - deep) < 0.16
        ink["spark"] += frame * (alive * min(1.0, max(0.0, 1.6 - v["burst"])))
        ink["rose"] += frame * (alive * min(1.0, max(0.0, 2.5 - v["burst"])))

    for name in ("hill", "ridge", "rose", "honey", "spark"):
        rgb += ink[name][:, None] * c[name]
    # The bass has gone and something is about to land: only the lantern is left
    hush = min(1.0, max(0.0, (slam.gap - 0.9) / 0.5)) * (drops > 0 or drive > 0.3 or v["weight"] > 0.3)
    rgb *= s.light * (1 - 0.88 * hush)

    # --- the lantern
    swing = float(np.sin(np.pi * clock / 2))
    lx, ly, lz = 0.98 * swing, -0.14 + 0.10 * abs(swing), 1.0
    lap = clock % 32 - 28
    if walk > 0.5 and lap > 0:  # a fork: it turns by itself, once round, and is back for the next bar
        turned = 2 * np.pi * (lap / 4)
        lx, lz = float(np.sin(turned)), float(np.cos(turned))
        big = 1 / max(abs(lx), abs(lz))
        lx, lz = lx * big, lz * big
    shine = float(v["bright"]) * alive * k["lantern"] * s.hero_light
    if go > 0.5:
        lx = 0.98 * float(np.sin(np.pi * clock))  # twice as fast, and it leaves a flat streak
        ly = -0.10 + float(0.95 * abs(np.sin(np.pi * clock / 4)) if act else 0.12 * np.sin(np.pi * clock))
    tall = 0.23 + 0.10 * v["bright"] - 0.07 * go
    off = np.hypot(x - lx, z - lz)
    lamp = v["post"] & (np.abs(y - ly) < tall)
    here = np.clip(1.25 - off, 0, 1)
    if go > 0.5:
        here = np.maximum(here, 0.55 * near)
    pool = low & (off < 0.42 + 0.1 * go)
    halo = lamp * here
    rgb *= 1 - (0.85 * np.maximum(lamp * np.minimum(1, 2 * here), 0.7 * pool * walk) * min(1.0, shine))[:, None]
    rgb += c["honey"] * ((1.15 * halo + pool * np.clip(1.1 - 1.6 * off, 0, 1) * (0.75 - 0.4 * go)) * shine)[:, None]
    rgb += c["spark"] * ((v["post"] & (np.abs(y - ly) < 0.33 * tall)) * here * (0.6 * shine))[:, None]
    f.light("door", c["rose"], 0.2 + 0.8 * go)
