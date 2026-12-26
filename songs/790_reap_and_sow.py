"""You reap what you sow: four seeds are pressed into one half of the bottom edge, one a beat, and each comes
up on the opposite side as a stalk in the colour it was planted.

Every stalk is one long strip of a post, so they stand side by side like a row of crops, jumping up a length
a beat. The two halves of the cube swap over every eight beats. Sweat runs down the posts, a drop for each
note of the lead. The drop is harvest: straw gold standing tall on one side, bare brown furrows on the other,
a white scythe swinging through on the clap, and every four bars it mows the field and the far side comes
up. In the second drop the crop stands in the colours that were sown, and in the first that comes back every other eight bars.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Bixel Boys Remix", "artist": "Karma Fields/Bixel Boys", "bpm": 123, "seconds": 418}
SWATCHES = {"straw": "#ffb01c", "earth": "#8c3206", "poppy": "#ff1a24", "flax": "#2a55ff", "beet": "#d010a0",
            "leaf": "#28d040", "sweat": "#bfeaff", "blade": "#fff8ea"}
SLOTS = np.array([0.72, 0.52, 0.32, 0.12])          # where the seeds go, from the outside in


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    ax, az = np.abs(x), np.abs(z)
    chord = lambda a: (np.abs(a - 0.77) < 0.045) | (a > 0.93)
    stem = chord(ax) & chord(az)
    side = (x > 0).astype(int)
    row = (ax > 0.9) * 1 + (az > 0.9) * 2
    return {
        "hero": Hero("lead", 300, 1000), "score": Score(), "at": g,
        "stem": stem.astype(np.float32), "side": side, "stalk": side * 4 + row,
        "husk": (g.corner & ~stem & (y > 0)).astype(np.float32),
        "rail": ((y > 0.72) & ~g.corner & ~g.post).astype(np.float32),
        "floor": (y < -0.72) & ~stem, "front": z > 0.7,
        "u": np.where(ax > 0.75, z, x), "ax": ax,
        "tall": np.zeros(8), "clock": 0.0, "q": 0.0, "swing": 9.0, "kick": 0.0, "drops": [], "turn": 0, "sway": 0.0,
    }


def render(f, rgb):
    v, c, dt = f.state, f.colour, f.dt
    g, h = v["at"], v["hero"]
    s = v["score"].follow(f, h)
    ear, x, y = s.ear, g.x, g.y
    beats = dt / s.span
    if f.discontinuity:
        v["drops"].clear()
        v.update(clock=0.0, q=0.0, swing=9.0, kick=0.0)
        v["tall"][:] = 0
    alive = min(1.0, 3 * f.energy)
    drive, storm = s.drive * alive, s.storm * alive
    pace = 1.0 if s.drive > 0.5 else 0.5             # a breakdown grows at half speed
    v["q"] += beats
    v["clock"] += beats * pace
    if s.drop:
        v["q"], v["clock"] = 0.0, 0.0
    elif ear.beat:
        v["q"] += np.clip(round(v["q"]) - v["q"], -0.3, 0.3)
        if pace == 1.0:
            v["clock"] += np.clip(round(v["clock"]) - v["clock"], -0.3, 0.3)
    v["kick"] = 1.0 if ear.beat else v["kick"] * np.exp(-beats / 0.4)
    v["swing"] = 0.0 if ear.snap and drive > 0.5 and v["swing"] > 0.8 else v["swing"] + beats / 0.7
    v["sway"] += beats * (0.25 + 0.35 * ear.rumble)
    kick = v["kick"]
    near = float(np.clip(1 - s.togo / 8, 0, 1))
    seeds = np.array([c["poppy"], c["flax"], c["beet"], c["leaf"]])
    harvest = s.since < 900 and storm > 0.45
    tall = v["tall"]

    if harvest:
        n = v["q"]
        step = n % 16
        gold = int(n // 16) % 2 ^ 1                  # the side that's standing
        up = np.ones(4) if n < 4 else np.clip(step - np.arange(4) * 0.5 + 0.5, 0, 1)
        if step > 12:
            up = np.clip(1 - (step - 12.5 - np.arange(4)[::-1] * 0.7) * 3, 0.12, 1)
        lift = 0.74 + 0.26 * kick * np.array([1, 0.4, 0.4, 1] if int(n) % 2 else [0.4, 1, 1, 0.4])
        want = np.zeros(8)
        want[gold * 4:gold * 4 + 4] = up * lift
        inks = np.tile(seeds, (2, 1)) if (s.drops + s.scene) % 2 == 0 else np.tile(c["straw"], (8, 1))
    else:
        n = v["clock"]
        step, sown = n % 8, int(n // 8) % 2          # which side is being sown
        whole, part = int(step), step % 1
        grown = whole + min(1.0, part * 4)           # up a length on each beat, then a pause
        want = np.zeros(8)
        want[(1 - sown) * 4:(1 - sown) * 4 + 4] = np.clip((grown - 2 - np.arange(4)) / 2.4, 0, 1)
        want[sown * 4:sown * 4 + 4] = np.clip(1 - (step - np.arange(4) * 0.8) * 2, 0, 1)
        want *= (1 - near)
        inks = np.tile(seeds, (2, 1))
        gold = 1 - sown
    tall += (want - tall) * (1 - np.exp(-beats / 0.10))

    # --- the crop: each long strip of a post is one stalk ----------------------------------------
    ink = inks[v["stalk"]].astype(np.float32)
    top = (tall * 2.04 - 1.02)[v["stalk"]]
    stalk = np.clip((top - y) * 22, 0, 1) * v["stem"]
    joint = 0.45 + 0.55 * ((y * 2.5 - top * 2.5) % 1.0 > 0.16)
    tip = np.clip(1 - (top - y) / 0.22, 0, 1)
    level = 0.6 + 0.3 * drive + 0.2 * storm + 0.4 * storm * kick
    rgb += ink * (stalk * joint * (0.6 + 0.6 * tip) * level * alive)[:, None]
    ripe = np.array([tall[:4].mean(), tall[4:].mean()])
    ears = np.clip(ripe * 4 - 2.6, 0, 1)[v["side"]] * v["husk"]
    rgb += c["straw"] * (ears * alive * (0.35 + 0.75 * kick * drive))[:, None]
    if storm > 0.1:                                  # the field behind, bowing in the wind
        wave = (v["u"] * 3.0 - v["sway"] * 2) % 1.0
        rgb += c["straw"] * (v["rail"] * (wave < 0.72) * (0.4 + 1.2 * wave) * ears_side(ripe, v["side"]) * storm * (0.6 + 0.5 * kick))[:, None]

    # --- the earth: furrows that shift a step on each kick, and heave with the bass -----------------
    clod = (v["u"] * 3 + (ear.beats % 2) * 0.5) % 1.0
    dug = np.clip((0.30 + 0.38 * ear.rumble * drive - np.abs(clod - 0.5)) * 14, 0, 1)
    bare = np.where(v["side"] == gold, 0.35, 1.0)
    rgb += c["earth"] * (v["floor"] * dug * bare * (0.35 + 0.75 * drive * ear.rumble) * alive * (1 - 0.7 * near))[:, None]
    if storm > 0.1:                                  # ploughed ground climbs the bare side
        ridge = -0.62 + 1.0 * ear.rumble * (0.6 + 0.4 * kick)
        rows = (y * 4 - v["sway"]) % 1.0 < 0.55
        rgb += c["earth"] * ((v["side"] != gold) * (y > -0.76) * (y < ridge) * rows * storm * 1.1)[:, None]

    # --- the seeds: pressed in on the beat, then a small light waits under the ground -------------
    if not harvest:
        way = 1 if gold == 0 else -1
        base = v["front"] & (y < -0.72)
        at = n % 8
        for i in range(4):
            age = at - i
            if age < 0:
                continue
            press = max(0.0, 1 - age * 1.6)
            place = way * SLOTS[i]
            if age > 1.5:                            # it goes across below ground to where it comes up
                place += (-2 * way * SLOTS[i]) * min(1.0, (age - 1.5) / 1.2)
            if age > 2.9:
                continue
            size = 0.085 + 0.13 * press
            dot = np.clip((size - np.abs(x - place)) * 30, 0, 1) * base
            rgb += seeds[i] * (dot * (0.8 + 0.7 * press) * alive * (1 - 0.5 * storm))[:, None]
            if press > 0 and drive > 0.3:            # the thumb coming down the post
                thumb = np.clip((0.16 - np.abs(y - (0.9 - 1.9 * (1 - press)))) * 20, 0, 1)
                rgb += seeds[i] * (thumb * v["stem"] * (v["side"] != gold) * v["front"] * drive * (1 - storm))[:, None]

    # --- the scythe, on the clap ---------------------------------------------------------------------
    mow = harvest and step > 12
    if v["swing"] < 1 or mow:
        p = (step - 12) / 4 if mow else v["swing"]
        sgn = 1 if gold else -1
        angle = np.arctan2(y + 1.05, x * sgn + 1.05) # it turns about the foot of the bare side
        cut = np.abs(angle - (np.pi / 2) * (1 - p) * 1.05)
        rgb += c["blade"] * (np.clip(2 - cut / (0.055 if mow else 0.04), 0, 1) * v["front"] * drive * (1.1 if mow else 1 - 0.6 * p))[:, None]

    rgb *= s.light

    # --- sweat: a drop down a front post for each note ---------------------------------------------------
    if h.note and len(v["drops"]) < 8:
        v["turn"] += 1
        v["drops"].append([0.55 + 0.45 * h.pitch, v["turn"] % 2, 0.0])
    keep = []
    for d in v["drops"]:
        d[2] += beats
        d[0] -= beats * (0.35 + 1.1 * d[2])
        if d[0] < -1.1:
            continue
        keep.append(d)
        gap = y - d[0]
        bead = np.clip((0.07 - np.abs(gap)) * 30, 0, 1) + 0.55 * np.clip(1 - gap / 0.4, 0, 1) * (gap > 0)
        rgb += c["sweat"] * (bead * v["stem"] * v["front"] * (v["side"] == d[1]) * alive * s.hero_light)[:, None]
    v["drops"] = keep


def ears_side(ripe, side):
    """How far up each half of the field is, by light."""
    return np.clip(ripe * 2.2 - 0.5, 0, 1)[side]
