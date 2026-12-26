"""A glass filled past the top. Petrol-blue water stands level with the roof and then higher, a trembling dome
held in by nothing, while silver drops land on the front rim, split and run out to the corners. It holds.
Every sub note makes the skin shiver from corner to corner. The drop is the one it can't take: the skin breaks at
one front corner, a twisting rope of water runs down that post, the level lurches down a step with each bass hit
and a shining puddle spreads along the floor. When the glass is nearly empty it surges full and breaks at the
other corner; later both go at once.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "01 - Spilling", "artist": "", "bpm": 140, "seconds": 300}
SWATCHES = {"deep": "#003c5c", "petrol": "#00a0b4", "silver": "#eaf6ff", "oil": "#5a28ff"}


def add(rgb, tone, much):
    """Add a colour, touching only the lights that are on."""
    on = np.flatnonzero(much)
    rgb[on] += np.asarray(tone, np.float32) * much[on].astype(np.float32)[:, None]


def setup(cube):
    at = Place(cube)
    x, y, z = np.asarray(cube.xyz, np.float32).T
    axis = np.abs(np.stack((at.x, at.y, at.z))).argmin(axis=0)
    front = np.where(z > 1.0, 1.0, np.where(axis == 2, 0.36, 0.24)).astype(np.float32)
    ropes = []
    for side in (1, -1):  # the front right post, then the front left
        ropes.append({"post": (x * side > 1.0) & (z > 1.0), "twist": np.arctan2(z - 1.25, x - 1.25 * side).astype(np.float32),
                      "far": (np.abs(x - 1.3 * side) + np.abs(z - 1.3)).astype(np.float32)})
    dome = 1 - (np.square(x) + np.square(z)) / 3.4  # 1 in the middle of the pool, 0 at its corners
    return {"hero": Hero("lead", 350, 1200), "score": Score(), "x": x, "y": y, "z": z, "front": front, "ropes": ropes,
            "dome": dome.astype(np.float32), "roof": y > 1.05, "floor": y < -1.05, "diag": (x + z) / 2.6,
            "level": 1.0, "shown": 1.0, "tilt": 0.0, "speed": 0.0, "way": 1, "shiver": 0.0, "time": 0.0,
            "drops": [], "count": 0, "spill": 0.0, "side": 0, "puddle": 0.0, "crown": 9.0, "wait": 0.0, "burst": 9.0,
            "since": 9.0, "refill": 0.0, "low": 0.0}


def render(f, rgb):
    s, c = f.state, f.colour
    x, y, z, front = s["x"], s["y"], s["z"], s["front"]
    m = s["score"].follow(f, s["hero"])
    ear, dt = m.ear, f.dt
    beats = float(dt / m.span)
    if f.discontinuity:
        s["drops"].clear()
        s.update(level=1.0, shown=1.0, tilt=0.0, speed=0.0, spill=0.0, puddle=0.0, crown=9.0, burst=9.0)
    alive = min(1.0, 3 * f.energy)
    busy = float(m.drive)
    for name in ("crown", "burst", "since"):
        s[name] += beats
    s["time"] += beats

    # What the water does
    if m.drop:
        s["level"], s["burst"], s["side"] = 1.0, 0.0, (m.drops - 1) % 2
        s["refill"] = 0.0
    pouring = m.drops > 0 and (busy > 0.25 or m.since < 32)
    s["spill"] += ((1.0 if pouring else 0.0) - s["spill"]) * (1 - np.exp(-beats / (0.3 if pouring else 2.0)))
    s["refill"] = max(0.0, s["refill"] - beats)
    if (ear.kick or ear.beat and ear.rumble > 0.55) and s["since"] > 0.45:
        s["since"] = 0.0
        s["shiver"] = 1.0
        s["way"] = -s["way"]
        if busy > 0.3:
            s["speed"] += s["way"] * (0.9 + 0.9 * busy)
        if pouring and s["refill"] == 0:
            s["level"] -= 0.055
            if s["level"] < 0.14:  # it fills again, and the other corner goes
                s["level"], s["refill"], s["side"], s["burst"] = 1.0, 2.0, 1 - s["side"], -1.5
    if not pouring:
        s["level"] = min(1.0, s["level"] + beats / 14)
    s["shiver"] *= np.exp(-beats / 1.1)
    s["shown"] += (s["level"] - s["shown"]) * (1 - np.exp(-beats / (0.5 if s["refill"] else 0.10)))
    step = min(beats, 0.2)  # the slosh is a weight on a spring, a swing every two beats
    s["speed"] += (-9.0 * s["tilt"] - 1.1 * s["speed"]) * step
    s["tilt"] = float(np.clip(s["tilt"] + s["speed"] * step, -0.5, 0.5))
    low = s["low"] = s["low"] + (ear.rumble - s["low"]) * (1 - np.exp(-beats / 0.2))

    for name in ("level", "shown", "tilt", "speed", "spill", "puddle", "shiver", "low"):
        s[name] = float(s[name])
    low = s["low"]

    # The body, up to its skin, with light wandering in it
    wave = np.sin(5.0 * s["diag"] * 1.6 - 9.0 * s["time"])
    top = -1.35 + 2.62 * s["shown"] + s["tilt"] * (0.85 * x + 0.35 * z) * min(1.0, 0.25 + s["spill"])
    top = top + 0.12 * s["shiver"] * wave * (0.4 + 0.6 * low)
    depth = top - y
    under = np.clip(depth * 25, 0, 1)
    ripple = np.sin(4.2 * y + 2.1 * x + 1.3 * s["time"]) + np.sin(3.1 * x - 2.7 * y + 2.2 * z - 0.9 * s["time"])
    glints = np.clip((ripple - 0.75) * 3, 0, 1)
    body = under * front * alive
    add(rgb, c["deep"], body * (0.17 + 0.25 * low * busy))
    add(rgb, c["petrol"], body * glints * (0.28 + 0.5 * max(low * busy, s["shiver"] * busy)))
    # Each bass hit lights a thick slice of water under the skin
    slice_ = under * (depth < 0.25 + 0.75 * low) * front * alive
    add(rgb, c["petrol"], slice_ * s["shiver"] * busy * 0.6)
    skin = np.clip(1.6 - np.abs(depth) / 0.07, 0, 1) * (y < 1.12)
    add(rgb, c["silver"], skin * (0.35 + 0.65 * front) * alive * 0.95)

    # Full to the roof and over: the dome, thickest in the middle, shivering from corner to corner
    brim = float(np.clip((s["shown"] - 0.88) / 0.12, 0, 1))
    if brim > 0:
        swell = s["dome"] + 0.45 * s["shiver"] * wave + 0.07 * np.sin(1.5 * s["time"])
        held = np.clip((swell - 0.24 + 0.22 * ear.voice) * 5, 0, 1) * s["roof"]
        add(rgb, c["petrol"], held * brim * front * alive * 0.75)
        run = np.clip(1.5 - np.abs(s["diag"] - 1.4 * (1 - 2 * s["shiver"]) * s["way"]) / 0.13, 0, 1) * s["roof"]
        add(rgb, c["silver"], run * s["shiver"] * brim * front * alive * 0.8)

    # The snare throws a crown of beads off the surface
    if ear.snap and busy > 0.3 and s["crown"] > 0.8:
        s["crown"] = 0.0
    if s["crown"] < 1.6:
        t = s["crown"]
        up = top + 0.15 + 1.5 * t - 1.0 * t * t
        beads = (np.abs(y - up) < 0.09) | (np.abs(np.abs(x) - 1.25 * t / 0.9) < 0.085) & (np.abs(y) > 1.05)
        add(rgb, c["silver"], beads * (1 - t / 1.6) * front * busy)

    # It breaks. A rope of water down one post, and the puddle under it
    for i, rope in enumerate(s["ropes"]):
        share = s["spill"] if i == s["side"] or m.drops >= 3 else 0.0
        if share < 0.02:
            continue
        fallen = 1.35 - 3.0 * max(0.0, s["burst"]) if i == s["side"] else -2.0
        strand = np.sin(7.0 * y + 11.0 * s["time"] + rope["twist"])
        braid = np.where(np.abs(strand) > 0.55, 1.0, 0.22) * rope["post"] * (y > fallen)
        rgb[rope["post"]] *= 1 - 0.7 * share
        add(rgb, (c["silver"] * 0.35 + c["petrol"] * 0.65), braid * share * (0.65 + 0.35 * low))
        head = rope["post"] * np.clip(1.4 - np.abs(y - fallen) / 0.14, 0, 1)
        add(rgb, c["silver"], head * share)
        rim = s["floor"] * (rope["far"] < 2.75 * s["puddle"])
        shine = 0.30 + 0.70 * (np.sin(6.5 * rope["far"] - 7.0 * s["time"]) > 0.35)
        add(rgb, (c["petrol"] * 0.6 + c["oil"] * 0.4), rim * shine * share * front * (0.45 + 0.55 * low))
        edge = s["floor"] * np.clip(1.5 - np.abs(rope["far"] - 2.75 * s["puddle"]) / 0.09, 0, 1)
        add(rgb, c["silver"], edge * share * front)
    if pouring:
        s["puddle"] = min(1.0, s["puddle"] + beats / 14) if s["burst"] > 0.8 else s["puddle"] * np.exp(-beats / 0.5)
    else:
        s["puddle"] *= np.exp(-beats / 6)
    # The moment it goes: the skin tears away from that corner
    if 0 <= s["burst"] < 2.5:
        far = np.sqrt(np.square(x - (1.3 if s["side"] == 0 else -1.3)) + np.square(y - 1.3) + 0.3 * np.square(z - 1.3))
        tear = np.abs(far - 1.6 * s["burst"])
        rgb *= np.where(far < 1.6 * s["burst"], 1.0, 0.45)[:, None]
        add(rgb, c["silver"], np.clip(1.5 - tear / 0.12, 0, 1) * (1 - s["burst"] / 2.5) * front)
    rgb *= m.light

    # One silver drop after another
    s["wait"] -= beats
    if (s["hero"].note or ear.beat and busy < 0.4 and s["count"] % 2 == 0 and s["wait"] < -3) and s["wait"] <= 0 and alive > 0.2:
        spots = (0.0, -0.55, 0.45, -0.2, 0.7, 0.15, -0.8)
        s["drops"] = s["drops"][-3:] + [[0.0, spots[s["count"] % 7]]]
        s["count"] += 1
        s["wait"] = 0.9
    for one in s["drops"]:
        one[0] += beats
    s["drops"] = [d for d in s["drops"] if d[0] < 3.0]
    rail = (y > 1.05) & (z > 1.0)
    for age, x0 in s["drops"]:
        reach = 1.1 * age
        bead = np.abs(np.abs(x - x0) - reach) < 0.10
        plop = (np.abs(x - x0) < 0.2) * np.exp(-age / 0.35)
        add(rgb, c["silver"], np.maximum(bead * (1 - age / 3), plop) * rail * 1.3 * alive * m.hero_light)
        sink = (np.abs(y - (1.3 - 0.9 * (age - 0.9))) < 0.10) & (np.abs(x) > 1.05) & (z > 1.0) & (y < 1.1)
        if age > 0.9:  # and what's left of it sinks down the two front posts
            add(rgb, c["silver"], sink * (1 - age / 3) * alive * m.hero_light)
