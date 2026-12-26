"""A whitewashed ladder stands against the front: two posts and a stack of slanting rungs. Sharp dots in violet,
ochre and brick strut along the pavement, one step for each note of the clavinet, bobbing as they go, and each
steps out round the ladder's foot. Their long shadows cross the wall above. Kicks light the paving slabs and the
snare runs up the rungs. On the horns somebody walks under it: the rungs go black, the shadow of the ladder
swings over the floor and up the far wall, and the dots are flipped up the post to strut home on the ceiling."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Superstition - Single Version", "artist": "Stevie Wonder", "bpm": 100.43, "seconds": 244}
SWATCHES = {"whitewash": "#fff0d2", "violet": "#7a26ff", "ochre": "#ffa812", "brick": "#ee3214", "shade": "#3a0f8c"}
DOTS = 9


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    front, low, high = z > 0.6, y < -0.6, y > 0.6
    # Once round the pavement, and once round the front: up a post, back along the ceiling, down the other
    street = np.where(front, (x + 1) / 2, np.where(x > 0.6, 1 + (1 - z) / 2, np.where(z < -0.6, 2 + (1 - x) / 2, 3 + (z + 1) / 2)))
    loop = np.where(low, (x + 1) / 2, np.where(high, 2 + (1 - x) / 2, np.where(x > 0, 1 + (y + 1) / 2, 3 + (1 - y) / 2)))
    walk = np.abs(np.stack((x, y, z), 1)).argmin(axis=1)
    sole = np.where(walk == 1, np.abs(x) > 0.86, np.abs(y) > 0.86)  # the outer line of each pair, to bob between
    return {"hero": Hero("stab", 280, 1500), "score": Score(), "x": x, "y": y, "z": z,
            "ladder": front & ~low & ~high, "pave": low, "wall": front & high, "face": front,
            "far": (z < -0.6) & ~low & ~high, "sides": ~front & high & (z > -0.6),
            "street": street.astype(np.float32), "loop": loop.astype(np.float32), "sole": sole,
            "pos": 0.0, "to": 0.0, "speed": 0.0, "steps": 0, "idle": 0.0, "climb": 9.0, "flip": 0.0,
            "swing": 0.0, "sweep": 0.0, "slab": 0}


def file_of(where, pos, half):
    """A file of dots spaced evenly round a loop of four sides: which lights are in one, and in whose."""
    q = (where - pos) * (DOTS / 4)
    n = np.floor(q)
    return np.abs(q - n - 0.5) < half * DOTS / 4, (n % 3).astype(int)


def render(f, rgb):
    st, c = f.state, f.colour
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, beats, x, y, z = s.ear, f.dt / s.span, st["x"], st["y"], st["z"]
    if f.discontinuity:
        st.update(flip=0.0, climb=9.0, speed=0.0)
        st["to"] = st["pos"]
    alive = min(1.0, 4 * f.energy)
    power = max(s.drive, s.storm)
    act = s.opened // 32 % 4
    team = np.stack((c["violet"] * 1.0, c["ochre"], c["brick"]))

    # One step for each note, with a strut: it goes past the mark and settles back
    st["idle"] += beats
    if h.note or ear.beat and st["idle"] > 0.8:
        st["steps"] += 1
        st["to"] += 0.125
        st["idle"] = 0.0
    st["speed"] += ((st["to"] - st["pos"]) * 60 - st["speed"] * 7) * min(beats, 0.1)
    st["pos"] += st["speed"] * min(beats, 0.1)
    bob = st["steps"] % 2
    if ear.kick or ear.beat:
        st["slab"] += ear.beat
    if ear.snap:
        st["climb"] = 0.0
    st["climb"] += beats

    # Under the ladder: everything turns over on the drop, and back when the horns have gone
    under = s.storm > 0.72 and s.drops > 0
    st["flip"] += (under - st["flip"]) * (1 - np.exp(-beats / 0.08))
    flip = st["flip"]
    build = float(np.clip(s.togo / 6, 0.15, 1))

    # The ladder. Its rungs slant, and lean the other way every beat once the band is in.
    st["swing"] += ((0.10 if act % 2 == 0 or st["slab"] % 2 else -0.10) - st["swing"]) * (1 - np.exp(-beats / 0.12))
    st["sweep"] += beats * (0.5 * flip)
    rung = ((y + st["swing"] * x * 1.6) * 2.4 + 0.5 * act - st["sweep"])
    number = np.floor(rung).astype(int)
    rung = rung % 1.0
    step = rung < 0.52
    if act == 1 and power > 0.6:  # every other rung, and the others on the next beat
        step = step & (number % 2 == st["slab"] % 2)
    elif act == 2 and power > 0.6:  # built a rung at a time, one for each step below
        step = step & (y < -0.7 + 1.5 * (st["steps"] % 8) / 7)
    runner = np.abs((y + 1) / 2 - st["climb"] * 1.3) < 0.2  # the snare goes up it, hand over hand
    glow = (0.62 + 0.25 * ear.thump * power + 0.9 * runner * power) * build
    ladder = st["ladder"] * ((1 - flip) * step * glow + flip * ~step * (0.75 + 0.25 * h.level))
    rgb += c["whitewash"] * ladder[:, None]

    # The pavement: every other slab on the kick, the ones between on the next
    slab = np.floor((x + z) * 2.5 + 0.25).astype(int) % 2 == st["slab"] % 2
    rgb += c["shade"] * (st["pave"] * slab * (1.1 * ear.thump * power) * (1 - flip) * build)[:, None]

    # Long shadows of the walkers on the wall behind, going the other way because the lamp is low
    shadow = np.abs(((x * 0.9 + st["pos"] * 1.4) % 1.0) - 0.5) < 0.22
    rgb += c["violet"] * ((st["wall"] | st["sides"]) * shadow * (0.34 + 0.35 * ear.rumble * power) * (1 - flip) * build)[:, None]
    # and in the second half of a verse the ladder's own faint shadow stands on the far wall
    if act >= 2:
        rgb += c["shade"] * (st["far"] * step * (0.5 + 0.5 * ear.crack) * power * (1 - flip))[:, None]

    # On the drop the shadow of the ladder runs out over the floor and up the far wall
    if flip > 0.02:
        reach = min(1.0, s.since + 0.2)
        floor = st["pave"] & ((1 - z) / 4 < reach)
        climb = st["far"] & (0.5 + (y + 1) / 4 < reach)
        bars = np.where(st["pave"], (z * 2.4 + x * 1.2 + st["sweep"]) % 1.0, 1 - rung) < 0.45
        rgb += c["violet"] * ((floor | climb) * bars * flip * (0.50 + 0.45 * ear.thump))[:, None]
        if s.drops % 2 == 0:  # the second time the sides are caught in it too
            rgb += c["brick"] * (st["sides"] * ((z * 2.4 + st["sweep"]) % 1.0 < 0.45) * flip * (0.4 + 0.5 * ear.crack))[:, None]

    rgb *= alive * s.light

    # The procession, last so it stays on top
    bright = (0.8 + 0.2 * h.level) * alive * s.hero_light
    lift = np.where(st["sole"] == bool(bob), 1.0, 0.45)
    if flip < 0.98:
        pos, where = st["pos"], st["street"]
        if act == 3:  # they part in the middle and go both ways round
            where = np.where(st["face"], np.abs(x), where)
        dot, who = file_of(where, pos, 0.085)
        dot = dot & st["pave"]
        rgb *= (1 - dot * (1 - flip))[:, None]
        rgb += team[who] * (dot * lift * bright * (1 - flip))[:, None]
    if flip > 0.02:
        dot, who = file_of(st["loop"], st["pos"] * 1.5, 0.10)
        dot = dot & st["face"]
        rgb *= (1 - dot * flip)[:, None]
        rgb += team[who] * (dot * np.maximum(lift, 0.55) * bright * flip)[:, None]
