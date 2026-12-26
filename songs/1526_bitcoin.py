"""A fortune lost in the town tip. One small gold oblong lies on a front post while grey, khaki and
dirty-white slabs of rubbish slide in over it, a fresh one on every kick. A steel digger's claw snaps shut
on each snare and always bites the wrong square, leaving a black hole. The growling bass is the gold itself:
each note bursts out of the oblong and races away through the cracks between the slabs. Every drop is a
landslide that buries it a layer deeper, and the deeper it lies the further and fiercer the gold gets out."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Bitcoin", "artist": "Neonlight", "bpm": 174.0, "seconds": 243}
SWATCHES = {"gold": "#ffa808", "molten": "#ff6a00", "grey": "#66707a", "khaki": "#5c6e34", "dirty": "#ccd2cc",
            "steel": "#bfe0ff"}
SLABS = 7
STAGGER = np.array([0, 3, 1, 5, 2, 6, 4]) * 0.28


def setup(cube):
    at = Place(cube)
    x, y, z, up = at.x, at.y, at.z, at.up
    maps = []
    for deep in (up + 0.20 * x + 0.08 * z, up - 0.20 * x - 0.08 * z, (x + 1) / 2 + 0.16 * y + 0.08 * z):
        p = (deep - deep.min()) / (np.ptp(deep) + 1e-6) * SLABS
        which = np.minimum(p.astype(int), SLABS - 1)
        part = p - which
        maps.append((which, np.minimum(part, 1 - part).astype(np.float32)))  # 0 in the crack, 0.5 mid-slab
    gold = np.array([1.0, -0.30, 1.0])
    far = np.sqrt((x - gold[0]) ** 2 + (y - gold[1]) ** 2 + (z - gold[2]) ** 2) / 2  # 1 is one edge
    return {
        "hero": Hero("bass", 60, 260), "score": Score(), "at": at, "maps": maps,
        "slide": (x, -x, -y),
        "bar": ((x > 0.78) & (z > 0.78) & (np.abs(y - gold[1]) < 0.17)).astype(np.float32),
        "far": far.astype(np.float32), "front": (0.45 + 0.55 * np.clip(z * 2 + 0.5, 0, 1)).astype(np.float32),
        "face": (z > 0.72).astype(np.float32),
        "age": np.arange(SLABS) * 1.0 + 4, "side": np.array([1, -1, 1, -1, 1, -1, 1]), "stuff": np.arange(SLABS) * 2 % 5,
        "next": 0, "clock": 0.0, "scene": 0, "busy": 0.0, "reach": 0.0, "waves": [],
        "claw": 9.0, "bite": 0, "bites": 0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["waves"].clear()
        st["claw"], st["age"][:] = 9.0, 4.0
    st["busy"] += (s.drive - st["busy"]) * (1 - np.exp(-beats / 0.7))
    busy = st["busy"]
    build = float(np.clip(1 - s.togo / 16, 0, 1)) if s.togo < 16 else 0.0
    depth = min(3, s.drops)

    # --- the tip: slabs sliding in over each other
    age, side, stuff = st["age"], st["side"], st["stuff"]
    age += beats
    st["clock"] += beats
    if s.drop or s.scene != st["scene"] and busy > 0.5:  # a landslide: the whole tip comes down again
        age[:] = -STAGGER * (1.0 if s.drop else 0.6)
        side *= -1
        stuff[:] = (stuff + 2) % 5
    elif (ear.beat and s.drive > 0.4) or (s.drive <= 0.4 and st["clock"] > 4):
        for _ in range(2 if s.drive > 0.4 else 1):
            i = st["next"] = (st["next"] + 3) % SLABS
            if age[i] > 1:
                age[i], side[i], stuff[i] = 0.0, -side[i], (stuff[i] + 2) % 5
        st["clock"] = 0.0
    st["scene"] = s.scene
    kind = (s.scene + s.drops) % 3
    which, crack = st["maps"][kind]
    slow = 0.55 if busy > 0.4 else 2.2
    front = -1.15 + 2.3 * age / slow
    gone = front[which] - st["slide"][kind] * side[which] if kind < 2 else front[which] - st["slide"][kind]
    here = np.clip(gone * 12, 0, 1)
    lip = np.clip(1.4 - np.abs(gone - 0.09) / 0.10, 0, 1) * (age[which] < slow * 1.1)
    weight = (0.34 + 0.55 * np.exp(-np.maximum(age, 0) / 1.3)) * (0.62 + 0.38 * busy) * (1 - 0.85 * build)
    tone = np.stack((c["grey"], c["grey"] * 0, c["khaki"], c["grey"] * 0, c["dirty"] * 0.8))[stuff]  # gaps between slabs stay black
    body = here * (crack > 0.12) * st["front"] * alive
    rgb += (tone * weight[:, None])[which] * body[:, None]
    rgb += c["dirty"] * (lip * st["front"] * alive * (0.35 + 0.6 * busy) * (1 - 0.8 * build))[:, None]

    # --- the claw: two jaws run along the frame and shut on a front corner that isn't the right one
    st["claw"] += beats
    if (ear.snap and busy > 0.35 and st["claw"] > 0.8) or (busy <= 0.35 and st["claw"] > 8 and ear.beat):
        st["bites"] += 1
        st["claw"], st["bite"] = 0.0, (3, 7, 1)[st["bites"] % 3]
    bitten = st["claw"]
    if bitten < 3:
        gap = at.gaps[:, st["bite"]]
        shut = min(1.0, bitten / (0.30 if busy > 0.35 else 1.5))
        hole = np.clip((gap - 0.34) * 25, 0, 1)
        if shut >= 1:
            rgb *= (hole + (1 - hole) * np.clip((bitten - 1.6) / 1.2, 0, 1))[:, None]
        jaw = np.clip(1.5 - np.abs(gap - (0.36 + 0.50 * (1 - shut))) / 0.055, 0, 1) * st["face"]
        chomp = (1 - hole) * np.exp(-max(0.0, bitten - 0.3) / 0.35) * (shut >= 1)
        rgb += c["steel"] * ((jaw * np.exp(-bitten / 1.1) + 0.9 * chomp) * alive * (0.35 + 0.65 * busy) * (1 - 0.7 * build))[:, None]

    # everything makes way for the gold
    rgb *= (1 - 0.40 * h.level * busy) * s.light

    # --- the gold: bursts from the oblong through the cracks
    if s.drop:
        st["waves"] = [0.0]
        st["reach"] = 2.0
    elif h.note and (busy > 0.3 or len(st["waves"]) == 0):
        st["waves"] = st["waves"][-3:] + [0.0]
    st["waves"] = [w + beats for w in st["waves"] if w < 2.4]
    goal = (0.30 + 0.9 * h.level * (0.7 + 0.25 * depth)) * (0.55 + 0.45 * busy) * (1 - 0.8 * build)
    st["reach"] += (goal - st["reach"]) * (1 - np.exp(-beats / (0.08 if goal > st["reach"] else 0.9)))
    far, wide = st["far"], 0.13 + 0.035 * depth + 0.16 * np.exp(-s.since / 5)
    seam = np.clip((wide - crack) * 22, 0, 1)
    glow = np.clip((st["reach"] - far) * 7, 0, 1) * (0.55 + 0.45 * h.level)
    for w in st["waves"]:
        glow = np.maximum(glow, np.clip(1.6 - np.abs(far - 1.25 * w) / 0.13, 0, 1) * np.exp(-w / 1.6) * (0.3 + 0.7 * busy))
    glow = glow * seam * (0.55 + 0.45 * st["front"]) * alive * s.hero_light
    heat = np.clip(1.2 - far * 0.7, 0, 1)[:, None]
    rgb *= (1 - 0.9 * np.clip(glow, 0, 1))[:, None]
    rgb += (c["molten"] + (c["gold"] - c["molten"]) * heat) * (glow * 1.25)[:, None]
    # the oblong is never quite lost
    bar = st["bar"] * alive * max(s.hero_light, 0.3)
    rgb *= (1 - st["bar"])[:, None]
    rgb += c["gold"] * (bar * (0.65 + 0.55 * h.level))[:, None]
    np.clip(rgb, 0, 1, out=rgb)
