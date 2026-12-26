"""A sorting office with a rubber stamp. A heavy pale block drops down a post or slides along the top and lands on
one corner, thud, and leaves a round violet postmark with three wavy lines trailing off it, which dry to grey.
With the drums there's a stamp on every beat, corner after corner, while manila parcels jerk along two belts
that run opposite ways round the floor and the roof. Every clap ripples the wavy lines.
On the drop the belts stop and the clerk goes berserk: the same top corner over and over, each blow sending one
thick violet ring out along the frame, with black behind it, until the ink runs down the post in drips and spreads
over the floor. After two bars that corner is spent and it's the other one's turn. Later everything is URGENT: red
ink, all four corners of the front in a row, then both top corners at once. In a breakdown there's one stamp, one corner, and the dark."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "01. Julio Bashmore - Au Seve", "artist": "", "bpm": 124.01, "seconds": 393}
SWATCHES = {"violet": "#6400ff", "urgent": "#ff1420", "grey": "#33435c", "parcel": "#b86a1c", "block": "#ffeccc"}
KNOBS = {"ink": Knob(1.0, 0.2, 1.4), "belts": Knob(1.0, 0.0, 1.5)}
PADS = {"stamp": Pad("fire", "violet")}
ROUND = (3, 5, 7, 1)                    # the front corners in the order they're stamped: across and across
FAR = {3: 4, 5: 2, 7: 0, 1: 6}          # the corner furthest from each, stamped more softly on the back
SIDE = {3: 0, 7: 1, 2: 2, 6: 3}         # top corners to posts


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
    along = np.where(facing, x * np.sign(z), -z * np.sign(x)) + np.choose(
        np.where(facing, np.where(z > 0, 0, 2), np.where(x > 0, 1, 3)), (0, 2, 4, 6))
    post = (np.abs(x) > 0.72) & (np.abs(z) > 0.72)
    lane = at.lane.astype(np.float32)
    foot = [np.hypot(x - a, z - b).astype(np.float32) for a, b in ((-1, 1), (1, 1), (-1, -1), (1, -1))]
    return {
        "hero": Hero("stab", 300, 2000), "score": Score(), "slam": Slam(), "x": x, "y": y, "z": z,
        "far": at.gaps.T.astype(np.float32), "along": along.astype(np.float32), "down": (1 - at.up).astype(np.float32),
        "low": y < -0.72, "high": y > 0.72, "front": z > 0.7, "post": post, "lane": lane, "foot": foot,
        "which": np.where(z > 0, 0, 2) + (x > 0), "flat": ~post & (np.abs(y) > 0.72),
        "drip": 0.62 + 0.55 * lane, "marks": [], "count": 0, "clock": 0.0, "belt": 0.0, "belt_to": 0.0,
        "rings": [], "steps": 0.0, "still": 0.0, "drops": 0, "ripple": 0.0, "thud": 0.0, "weight": 0.0, "heavy": 0.0, "loud": False, "mad": 0.0, "blows": 0.0,
        "spent": 9.0, "target": 3, "run": np.zeros(4), "wet": np.zeros(4), "burst": 99.0, "last": 0.0,
    }


def render(f, rgb):
    v, c, k = f.state, f.colour, f.knob
    h, dt = v["hero"], f.dt
    s = v["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        v["slam"].clear()
        v["marks"].clear()
        v["rings"].clear()
        v["run"][:] = v["wet"][:] = 0
        v.update(clock=0.0, weight=0.0, heavy=0.0, loud=False, mad=0.0, burst=99.0, steps=0.0, still=0.0, drops=0)
    slam = v["slam"].hear(f, s.span)

    # --- where we are. The first landing may only be the drums coming in: a short frenzy, then back to work
    known = f.track is not None and bool(f.track.phrase)
    if slam.hit and v["still"] > 10 or known and s.drop:  # after a real rest it's the drop, not the drums coming in
        v["drops"] += 1
    drops = v["drops"]
    drive = max(s.drive, 0.95 * ear.drive)  # a beat that only stumbles is still a beat
    v["steps"] += bool(ear.kick) * 0.12 - v["steps"] * (1 - float(np.exp(-beats / 8)))
    if drops > 2 and v["steps"] > 0.6:  # the last kicks have no weight left, but he's still at work
        drive = max(drive, 0.6)
    v["still"] = v["still"] + beats if drive < 0.5 else 0.0
    v["weight"] += (drive * min(1.0, 1.9 * f.energy) - v["weight"]) * (1 - float(np.exp(-beats / 3.0)))
    v["heavy"] = v["heavy"] + beats if drive > 0.8 else max(0.0, v["heavy"] - beats)
    was, v["loud"] = v["loud"], v["weight"] > (0.60 if v["loud"] else 0.90) and (
        drops > 0 or v["heavy"] > 160 or slam.count > 0 and f.energy > 0.6)
    landed = slam.hit or known and s.drop or v["loud"] and not was and v["burst"] > 16
    if v["loud"] and not drops:  # joined just before a drop: this is one
        drops = v["drops"] = 1
    v["clock"] += beats
    if ear.beat:
        v["clock"] += 0.5 * (round(v["clock"]) - v["clock"])
    if landed:
        v["clock"] = v["burst"] = v["blows"] = 0.0
        v["target"], v["spent"] = 3, 9.0
    v["burst"] += beats
    v["mad"] += (float(v["loud"] or v["burst"] < 20 and drops > 0) - v["mad"]) * (1 - float(np.exp(-beats / 0.4)))
    mad, clock = v["mad"], v["clock"]
    act = int(clock // 32) % 3 if mad > 0.5 else 0
    plain = 0.55 if mad < 0.5 else 1.0  # an ordinary day, well below the drop
    v["thud"] = 1.0 if ear.beat or ear.kick else v["thud"] * float(np.exp(-beats / 0.45))
    v["ripple"] = 1.0 if ear.snap or h.note else v["ripple"] * float(np.exp(-beats / 0.6))
    v["last"] += beats
    ink = {name: np.zeros(len(rgb), np.float32) for name in SWATCHES}
    colour = "urgent" if act or mad > 0.5 and (clock >= 96 or drops >= 3) else "violet"

    # --- the belts: parcels jerk on one notch a beat, the roof the other way from the floor
    if ear.beat and drive > 0.4:
        v["belt_to"] += 0.5
    v["belt"] += (v["belt_to"] - v["belt"]) * (1 - float(np.exp(-beats / 0.16)))
    ways = np.where(v["low"], np.float32(1), np.float32(-1)) * np.float32(v["belt"] % 8)
    parcel = v["flat"] & ((v["along"] + ways + 16) % 1.0 < 0.30)
    ink["parcel"] += parcel * (alive * drive * k["belts"] * (1 - mad) * (0.24 + 0.34 * v["thud"]))

    # --- one stamp at a time, corner after corner
    blow = ear.beat and drive > 0.4 or f.pad["stamp"].pressed
    quiet = drive <= 0.4 and (h.note and v["last"] > 3 or v["last"] > 4)
    if blow or quiet or landed:
        v["last"] = 0.0
        v["count"] += 1
        if mad < 0.5 or act == 1:
            where = ROUND[v["count"] % 4]
            v["marks"] = v["marks"][-1:] + [[0.0, where, colour, 0.0 if quiet else 1.0]]
            if mad > 0.5:  # two at once, straight across from each other
                v["marks"] = v["marks"][-1:] + [[0.0, ROUND[(v["count"] + 1) % 4], colour, 1.0]]
        if mad > 0.5:
            v["blows"] += 1
    for mark in v["marks"]:
        mark[0] += beats
        age, where, tint, strong = mark
        life = (1.5 if mad > 0.5 else 1.9) if strong else 4.0
        if age > life:
            continue
        wet = float(np.exp(-age / (1.0 if strong else 2.0)))
        gone = min(1.0, (life - age) / 0.8)
        spread = 1 - 0.45 * float(np.exp(-age / 0.12))
        for corner, share in ((where, 1.0), (FAR[where], 0.75 * strong)):
            if share == 0:
                continue
            d = v["far"][corner]
            ring = (np.abs(d - 0.36 * spread) < 0.055) | (d < 0.21 * spread)
            # three wavy lines, running off along the rail
            same = v["low"] if corner in (0, 1, 4, 5) else v["high"]
            wave = same & (d > 0.47) & (d < 0.47 + min(0.55, 0.9 * age)) & (
                (d * 5.4 + 0.3 * v["lane"] - 0.6 * age) % 1.0 < 0.42 + 0.25 * v["ripple"])
            shape = (ring + wave * (0.55 + 0.45 * v["ripple"])) * (share * alive * gone * plain)
            ink[tint] += shape * (1.1 * wet)
            ink["grey"] += ring * (share * alive * gone * plain * (1 - wet))
            if age < 0.35:  # the block, still on it
                ink["block"] += (d < (0.23 if mad < 0.5 else 0.34)) * (share * alive * plain * (1 - age / 0.35))
    # the block on its way to the next corner. It hangs, then it drops
    if mad < 0.5 or act == 1:
        nxt = ROUND[(v["count"] + 1) % 4]
        q = min(1.0, v["last"]) if drive > 0.4 else min(1.0, v["last"] / 4)
        gap = 0.80 * (1 - q**3) + 0.12
        d = v["far"][nxt]
        if nxt in (1, 5):
            path = v["post"] & v["front"] & (v["x"] * (1 if nxt == 5 else -1) > 0)
        else:
            path = v["high"] & v["front"]
        ink["block"] += (path & (np.abs(d - gap) < 0.085)) * (alive * plain * (0.45 + 0.5 * q))

    # --- berserk: ring upon ring out of one corner, until the ink runs
    v["spent"] += beats
    if mad > 0.01 and act != 1:
        half = int(clock // 8) % 2
        both = act == 2
        target = 7 if half else 3
        if target != v["target"]:
            v["target"], v["blows"], v["spent"] = target, 1.0, 0.0
        size = min(1.35, 0.75 + 0.10 * v["blows"])
        if ear.beat or landed:  # every blow sends one ring out, and only the newest two are left on the frame
            v["rings"] = v["rings"][-1:] + [[0.0, size]]
        full = mad * alive * k["ink"]
        d = np.minimum(v["far"][3], v["far"][7]) if both else v["far"][target]
        back = v["far"][FAR[target] ^ 2]
        near = d < 0.24 + 0.06 * v["thud"]
        ink[colour] += near * (full * (0.55 + 0.55 * v["thud"]))
        for ring in v["rings"]:
            ring[0] += beats
            age, most = ring
            reach = 0.22 + (0.55 if both else 0.72) * age
            left = min(1.0, max(0.0, (most - reach) * 4))
            if left:
                ink[colour] += (np.abs(d - reach) < 0.10 + 0.03 * v["thud"]) * (1.35 * left * full)
                ink["block"] += (np.abs(d - reach - 0.11) < 0.022) * (0.9 * left * full)
                ink[colour] += (np.abs(back - 0.8 * reach) < 0.07) * (0.8 * left * full)
        ink["block"] += (d < 0.17 + 0.05 * v["thud"]) * (full * v["thud"])
        running = [SIDE[target]] if not both else [0, 1]
        for i in running + [3 - j for j in running]:
            v["wet"][i] = 1.0
            v["run"][i] = min(1.35, v["run"][i] + beats * 0.06 + 0.12 * bool(ear.beat))
    v["wet"] *= float(np.exp(-beats / 1.0))  # spent ink is gone within a bar
    v["run"][v["wet"] < 0.06] = 0.0
    if v["run"].any():
        which = v["which"]
        length = v["run"].astype(np.float32)[which]
        damp = v["wet"].astype(np.float32)[which]
        tip = length * v["drip"] - v["down"]
        ooze = v["post"] & (tip > 0) & (length > 0)
        shine = np.where(tip < 0.09, 1.3, 0.45 + 0.35 * v["thud"]) * ooze * (alive * k["ink"])
        ink[colour] += shine * damp
        ink["grey"] += shine * ((1 - damp) * damp)
        for i, foot in enumerate(v["foot"]):  # and over the floor
            if v["run"][i] > 0.95:
                pool = v["low"] & (foot < 1.5 * (v["run"][i] - 0.90) * v["drip"])
                ink[colour] += pool * (float(v["wet"][i]) * 1.0 * alive * k["ink"])
                ink["parcel"] *= ~pool

    if v["burst"] < 1.6 and drops > 0:  # the drop is one enormous blow: a pale ring hits the corner and goes right across the cube
        d = v["far"][3]
        ink["block"] += (np.abs(d - 1.5 * v["burst"]) < 0.11) * (alive * min(1.0, 1.9 - 1.2 * v["burst"]))

    # the postmarks win over the parcels
    ink["parcel"] *= ink["violet"] + ink["urgent"] + ink["grey"] + ink["block"] < 0.08
    for name, amount in ink.items():
        rgb += amount[:, None] * c[name]
    # The bass has gone and something is about to land
    hush = min(1.0, max(0.0, (slam.gap - 0.9) / 0.5)) * (v["weight"] > 0.35)
    rgb *= (s.light if v["burst"] > 20 else 1.0) * (1 - 0.85 * hush)
    f.light("stamp", c[colour], 0.2 + 0.8 * v["thud"])
