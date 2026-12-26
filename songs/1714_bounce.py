"""One on one, on an empty court at night. A big burnt-orange ball with black seams pounds the floor along
the front of the cube, and each bounce sends a ring through the honey floorboards and up the posts.

Facing it is the defender: a white outline standing on one front corner with an arm out along the top rail,
who lunges at the ball on every snare. The bass fills the dark blue stands behind them, row by row. When the
drums stop the ball hangs under the hand, breathing with the bass: the hesitation.

The drop is the crossover, fired by the jump in the bass itself. The floodlights come on for eight bars: honey
boards, blue stands, white defender. The ball is on the far side at once, its shadow still sliding after it, and the
defender's outline topples over: a white line falling across the whole front until it lies along the floor.
Every eight bars there's a new handle and he's beaten again: a low pound, crossovers through the middle,
two balls going round behind the back, then one ball on each post, turn about.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Bounce", "artist": "Dub Phizix and Strategy", "bpm": 174.0, "seconds": 275}
SWATCHES = {"ball": "#ff5208", "ember": "#a61c00", "boards": "#ffa23c", "stands": "#1533e0", "chalk": "#eef3ff"}
KNOBS = {"ball": Knob(0.5, 0.3, 0.7), "stands": Knob(1.0, 0.0, 1.4)}
PADS = {"crossover": Pad("fire", "chalk"), "slam": Pad("fire", "ball")}
FLOOR, FAR = -0.92, 1.16


class Landing:
    """Hears weight land: a jump in the bass (``big``) or only in the loudness, or the bass back after a rest.

    The song's own sudden steps are often not a breakdown and a drop, so this listens for the step itself.
    """

    def __init__(self, jump=1.8, share=0.6, stir=1.8, rest=999, back=0.5, gap=16, floor=0.1):
        self.want = (jump, share, stir, rest, back, gap, floor)
        self.clear()

    def clear(self):
        self.now, self.usual, self.top = np.zeros(2), np.zeros(2), np.full(2, 1e-3)
        self.heard = self.quiet = self.was = self.beats = 0.0
        self.since, self.count, self.hit, self.big = 999.0, 0, False, False

    def hear(self, f, beats):
        jump, share, stir, rest, back, gap, floor = self.want
        if f.discontinuity:
            self.clear()
        dt, wave, self.hit = f.dt, f.audio.wave, False
        if dt <= 0:
            return self
        new = np.array([f.audio.bass, f.energy]) * 0.4
        if wave is not None and len(wave) >= 64:
            mono = np.asarray(wave).mean(axis=1)
            total = np.cumsum(mono)
            new = np.sqrt([np.square((total[16:] - total[:-16]) / 16).mean(), np.square(mono).mean()])
        self.heard += dt
        self.beats += beats
        self.since = min(999.0, self.since + beats)
        self.now = np.maximum(np.minimum(new, self.now + (new - self.now) * (1 - np.exp(-dt / 0.03))), self.now * np.exp(-dt / 0.5))
        if self.heard < 2:
            self.usual = self.now.copy()
        low, loud = self.now
        big = low > floor and (low > share * self.top[0] and low > jump * self.usual[0] or self.quiet > rest and low > back * self.top[0])
        again = 1 < self.since < gap and low > 1.7 * self.was and big       # that was only the pick-up
        if self.heard > 2 and (self.since > gap and (big or loud > max(0.03, stir * self.usual[1])) or again):
            self.hit, self.big, self.since, self.was = True, bool(big), 0.0, low
            self.count += 1
        self.quiet = 0.0 if low > back * self.top[0] else self.quiet + beats
        if self.since < 4:
            self.was = max(self.was, low)
        self.usual = self.usual + (self.now - self.usual) * (1 - np.exp(-dt / 2.5))
        self.top = np.maximum(self.top * np.exp(-dt / 300), self.usual)
        return self


def setup(cube):
    xyz = np.asarray(cube.xyz, np.float32)
    x, y, z = xyz.T
    ends = np.abs(z) > np.abs(x)  # the boards run across the front and back, and along the sides
    along = np.where(ends, x, z)
    plank = (along + 1.4) / 0.23 % 1.0
    rows = (y + 1.36) / 0.30 % 1.0
    seats = np.where(np.abs(y) > 1.0, plank < 0.5, rows < 0.5)
    front = z > 0.95
    return {
        "hero": Hero("bass", 45, 220), "score": Score(fade=False), "land": Landing(1.8, 0.6, 1.8, floor=0.25),
        "x": x, "y": y, "z": z, "xyz": xyz, "front": front,
        "wood": np.where(y < -0.95, (plank > 0.14) * 1.0, front * 0.75 * np.clip(1.1 - (y + 0.95) / 2.6, 0, 1)).astype(np.float32),
        "seats": (seats & ~front & (y > -0.95)).astype(np.float32), "row": (y + 1.35) / 2.7 + 0.12 * (z < 0),
        "arms": front & (y > 0.95),
        "ph": 0.0, "side": -1.0, "rings": [], "lean": 0.0, "lunge": 0.0, "down": 99.0, "scene": 0,
        "fill": 0.0, "shade": -1.0, "swell": 0.0, "dash": 9.0, "go": 0.0, "court": 0.0, "power": 0.0,
    }


def _tri(v):
    return 1 - abs(v % 2 - 1)


def _balls(kind, ph, side):
    """Where each ball is, (x, y, z), at this many beats. All of them hit the floor on a beat."""
    if kind == 0:  # a low pound, every fourth one high
        p = ph % 1
        top = 1.7 if int(ph) % 4 == 3 else 0.85
        return [(side * FAR, FLOOR + top * 4 * p * (1 - p), FAR)]
    if kind == 1:  # crossing over: hand, floor in the middle, other hand
        p = (ph / 2) % 1
        x = FAR * (1 - 2 * _tri(ph / 2 + 0.5)) * side
        return [(x, FLOOR + 1.75 * 4 * p * (1 - p), FAR)]
    if kind == 2:  # round the back, two of them, so one is always coming past the front
        out = []
        for k in (0.0, 2.0):
            lap = (ph / 2 + k) % 4
            leg, q = int(lap), 2 * (lap % 1) - 1
            x, z = ((q, 1), (1, -q), (-q, -1), (-1, q))[leg]
            p = ph % 1
            out.append((x * FAR * side, FLOOR + 1.0 * 4 * p * (1 - p), z * FAR))
        return out
    out = []  # one on each post, turn about
    for k, x in ((0, -1), (1, 1)):
        p = ((ph + k) / 2) % 1
        out.append((x * FAR, FLOOR + 1.9 * 4 * p * (1 - p), FAR))
    return out


def _landed(kind, before, now):
    """Which balls touched the floor between these two moments."""
    if int(before) == int(now):
        return ()
    n = int(now)
    if kind == 1:
        return (0,) if n % 2 == 0 else ()
    if kind == 2:
        return (0, 1)
    return ((n % 2),) if kind == 3 else (0,)


def render(f, rgb):
    s, c = f.state, f.colour
    h = s["hero"]
    o = s["score"].follow(f, h)
    ear, xyz, x, y, z = o.ear, s["xyz"], s["x"], s["y"], s["z"]
    beats, dt = f.dt / o.span, f.dt
    if f.discontinuity:
        s["rings"].clear()
        s.update(lean=0.0, lunge=0.0, down=99.0, scene=0, fill=0.0, dash=9.0, go=0.0, court=0.0, power=0.0)
    alive = min(1.0, 3 * f.energy)
    s["go"] += (o.drive - s["go"]) * (1 - np.exp(-beats / (0.3 if o.drive > s["go"] else 1.5)))
    go = s["go"]
    land = s["land"].hear(f, beats)
    if land.hit:  # floodlights: all of them when the bass lands, half for a smaller step up
        s["power"] = 1.0 if land.big else 0.55
    if land.since < 3 and land.now[0] > max(0.2, 0.6 * land.top[0]):  # the pick-up came first, here's the weight
        land.big, s["power"] = True, 1.0
    lit = min(1.0, max(0.0, ((40 if land.big else 18) - land.since) / 8)) * s["power"]
    s["court"] += (lit - s["court"]) * (1 - np.exp(-beats / 0.08))
    court = s["court"]
    playing = go > 0.35 or court > 0.8

    # --- the crossover: at a drop, and again whenever the handle changes ----------
    scene = o.ear.beats // 32 if playing else s["scene"]
    beaten = land.hit or f.pad["crossover"].pressed or playing and scene != s["scene"] and s["down"] > 8 and land.since > 24  # once is enough
    s["scene"] = scene
    if beaten:
        s["side"] = -s["side"]
        s["down"], s["dash"] = 0.0, 0.0
        s["ph"] = float(round(s["ph"]))
        s["rings"].append([s["side"] * FAR, FAR, 0.0, 1.3])
    s["down"] = min(99.0, s["down"] + beats)
    s["dash"] = min(9.0, s["dash"] + beats)
    side, down = s["side"], s["down"]
    kind = (land.count + int(min(land.since, 990) // 32)) % 4 if playing and land.since > 8 else 0

    # --- the dribble. It keeps time with the beat, and hangs in the hand without one ---
    before = s["ph"]
    pace = 1.0 if playing else 0.5
    now = before + beats * pace
    if playing and ear.beat:
        now = max(before, now + 0.35 * (round(now) - now))
    elif not playing:
        if before % 1 < 0.5 <= now % 1 or 0.5 <= before % 1 < 0.52:
            now = before if before % 1 >= 0.5 else int(before) + 0.5
            if ear.kick or ear.snap or h.note:
                now = int(before) + 0.53
    s["ph"] = now
    balls = _balls(kind, now, side)
    for i in _landed(kind, before, now):
        bx, _, bz = balls[i]
        s["rings"].append([bx, bz, 0.0, 0.35 + 0.75 * go + 0.5 * court])
    if f.pad["slam"].pressed:
        s["rings"].append([0.0, FAR, 0.0, 1.5])
    s["rings"] = s["rings"][-5:]

    # --- the floor: a ring through the boards from every bounce --------------------
    wood = np.full(len(x), 0.03 + 0.10 * go * ear.thump + (0.62 + 0.20 * ear.thump) * court, np.float32)
    for ring in s["rings"]:
        ring[2] += beats
        gap = np.sqrt(np.square(x - ring[0]) + np.square(y - FLOOR) + np.square(z - ring[1]))
        wood += ring[3] * (np.exp(-np.square((gap - 0.2 - 1.7 * ring[2]) / 0.24)) * np.exp(-ring[2] / 1.3)
                           + 0.8 * np.clip(1.4 - gap / 0.55, 0, 1) * np.exp(-ring[2] / 0.5))
    s["rings"] = [r for r in s["rings"] if r[2] < 3.5]
    rgb += (np.minimum(wood, 1) * s["wood"] * alive)[:, None] * c["boards"]

    # --- the stands fill with the bass ----------------------------------------------
    want = go * (0.12 + 0.42 * ear.rumble + 0.2 * h.level) + 0.12 * h.level
    s["fill"] += (want - s["fill"]) * (1 - np.exp(-dt / (0.04 if want > s["fill"] else 0.22)))
    crowd = s["seats"] * np.clip((s["fill"] * 1.15 - s["row"]) * 9, 0, 1)
    if court > 0.05:  # they're on their feet
        crowd = np.maximum(crowd, s["seats"] * min(1.0, 1.4 * court))
    rgb += (crowd * (0.2 + go * (0.25 + 0.35 * ear.thump) + 0.45 * court) * f.knob["stands"] * alive)[:, None] * c["stands"]

    # --- the defender: up on the far corner, or falling across the front ---------------
    if ear.snap:
        s["lunge"] = 1.0
    s["lunge"] *= np.exp(-beats / 0.45)
    if down < 1.4:
        lean = (np.pi / 2) * (down / 1.4) ** 2
    elif down < 9:
        lean = np.pi / 2
    else:
        lean = np.pi / 2 * max(0.0, 1 - (down - 9) / 2) + 0.42 * s["lunge"] * go
    # He stood where the ball has just gone, and falls away from it
    foot = side if down < 11 else -side
    px, py = (x * -foot + 1.16), y + 1.16  # from his foot, into the front
    off = px * np.cos(lean) - py * np.sin(lean)
    reach = px * np.sin(lean) + py * np.cos(lean)
    body = s["front"] & (np.abs(off) < 0.19) & (reach > -0.2)
    if down > 11:
        arm = s["arms"] & (px < 0.35 + 0.3 + (0.1 + 0.9 * s["lunge"]) * go)
        body = body | arm
    standing = 0.42 + 0.10 * h.level + 0.45 * s["lunge"] * (0.15 + 0.85 * go)
    shine = 1.0 if down < 2.2 else max(0.6 if down < 9 else standing, 0.95 * court)
    rgb *= (1 - body)[:, None]
    rgb += (body * shine * alive)[:, None] * c["chalk"]

    # --- the ball, with the places it has just been burning behind it ---------------------
    r = f.knob["ball"] * (1 + 0.14 * h.level) * f.size
    s["shade"] += (balls[0][0] - s["shade"]) * (1 - np.exp(-beats / 0.6))
    rgb *= (1 - 0.92 * (s["front"] & (y < -0.95) & (np.abs(x - s["shade"]) < 0.34)))[:, None]  # its shadow is late
    if playing:
        for back, glow in ((0.34, 0.22), (0.17, 0.45)):
            for bx, by, bz in _balls(kind, max(0.0, now - back), side):
                gap = np.square(x - bx) + np.square(y - by) + np.square(z - bz)
                rgb += ((gap < r * r * 0.8) * glow * alive)[:, None] * c["ember"]
    if s["dash"] < 1.5:  # the streak of the crossover
        streak = s["front"] & (y < -0.6) & (x * side > -1.3 + 2.4 * s["dash"] / 1.5)
        rgb += (streak * (1 - s["dash"] / 1.5) * 0.9)[:, None] * c["ball"]
    spin = now * 1.1 * side
    cs, sn = np.cos(spin), np.sin(spin)
    for bx, by, bz in balls:
        p = (now if kind != 1 else now / 2) % 1
        flat = 1 - 0.3 * max(0.0, 1 - 7 * min(p, 1 - p))  # it squashes as it lands
        qx, qy, qz = x - bx, (y - by) / flat, z - bz
        gap = np.sqrt(qx * qx + qy * qy + qz * qz)
        on = np.clip((r - gap) / 0.03, 0, 1)
        u, v = qx * cs + qy * sn, qy * cs - qx * sn
        seam = (np.abs(v) < 0.035) | (np.abs(np.abs(v) - 0.62 * r - 0.25 * u * u / r) < 0.035)
        lit = on * np.where(seam, 0.0, 0.45 + 0.15 * go + 0.4 * max(h.level, ear.thump))
        rgb *= (1 - on)[:, None]
        rgb += (lit * (0.4 + 0.6 * alive))[:, None] * (c["ball"] + 0.12 * h.level * c["boards"])
    np.clip(rgb, 0, 1, out=rgb)
