"""Breathing into a paper bag in a cold room. The bag is a crumpled brown shape on the front face, with a torn bright
edge: every kick blows it out into a tight square block that fills the frame and bulges back down the sides, every
snare sucks it flat with a crackle till its sides stick together, and it gets new creases each time. Cold air is
drawn in dashes towards its neck and pushed out again. Damp olive patches spread from the neck the longer it goes
on. The drop is two hands swung in from the sides, and bang: the raw white inside of the paper, then brown rags
tumbling down every edge. Then it's one bag again, or two lungs taking turns on the front posts, or a bag that
breathes up and down, or a bellows. Never enough air."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Mouthbreather", "artist": "Noisia/The Upbeats", "bpm": 172.0, "seconds": 283}
SWATCHES = {"paper": "#b8560e", "edge": "#ffc27a", "damp": "#6f8f00", "inside": "#fff6ea", "air": "#7fc4e0"}
CELLS = 2048


def setup(cube):
    at = Place(cube)
    # creases: every strip is folded into flat facets about a hand wide
    along = np.zeros(cube.n, int)
    for part in cube.runs:
        along[part] = np.arange(part.stop - part.start) // 11
    facet = (at.run * 37 + along * 101) % CELLS
    front = at.z > 0.6
    # how far the air has to go from the neck: out along the top, down the posts, in along the bottom
    path = np.where(at.y > 0.8, np.abs(at.x), np.where(at.y < -0.8, 4 - np.abs(at.x), 2 - at.y))
    return {"hero": Hero("bass", 60, 400), "score": Score(), "x": at.x.astype(np.float32), "y": at.y.astype(np.float32),
            "z": at.z.astype(np.float32), "front": front, "facet": facet, "path": path.astype(np.float32),
            "rand": cube.rng.random(CELLS).astype(np.float32), "shade": cube.rng.random(CELLS).astype(np.float32),
            "face": np.where(front, 1.0, np.where(at.z < -0.6, 0.0, 0.55)).astype(np.float32),
            "size": 0.3, "goal": 0.3, "other": 0.3, "aim": 0.3, "calm": 0.0, "fold": 0, "crackle": 0.0, "flow": 0.0,
            "damp": 0.0, "burst": 99.0, "puffs": 0, "since": 9.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, x, y, z = st["hero"], st["x"], st["y"], st["z"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(burst=99.0, damp=0.0, crackle=0.0)
    alive = min(1.0, 3 * f.energy)
    busy = float(np.clip(1.3 * max(s.drive, s.storm) - 0.15, 0, 1))
    scene = s.scene % 4 if s.drops and busy > 0.4 else 0
    if s.drop:
        st["burst"], st["damp"] = 0.0, 0.0
    st["burst"] = burst = min(99.0, st["burst"] + beats)

    # --- breathing
    st["since"] += beats
    st["calm"] = (st["calm"] + beats / 8) % 1.0
    if busy > 0.4:
        if ear.kick:                        # out
            st["puffs"] += 1                # a half breath, then a whole one
            st["goal"], st["aim"], st["since"] = 1.12 if st["puffs"] % 2 == 0 else 0.66, 0.10, 0.0
            st["fold"] += 37
        elif ear.snap and st["since"] > 0.3:    # in, and it crackles
            st["goal"], st["aim"], st["crackle"] = 0.10, 1.12, 1.0
            st["fold"] += 61
        elif st["since"] > 1.6:
            st["goal"] = 0.40 + 0.45 * h.level
    else:
        lung = 0.5 - 0.5 * np.cos(6.283 * st["calm"])
        st["goal"] = 0.18 + 0.62 * lung ** 1.5 + 0.20 * h.level
        st["aim"] = 1.0 - st["goal"]
        if h.note:
            st["crackle"], st["fold"] = 0.8, st["fold"] + 61
    was = st["size"]
    k = 1 - np.exp(-beats / (0.16 if busy > 0.4 else 0.6))
    st["size"] += (st["goal"] - st["size"]) * k
    st["other"] += (st["aim"] - st["other"]) * k
    size, other = st["size"], st["other"]
    st["crackle"] *= np.exp(-beats / 0.35)
    st["damp"] = min(3.2, st["damp"] + beats * busy / 40)

    facet = (st["facet"] + st["fold"]) % CELLS
    rough, shade = st["rand"][facet], st["shade"][facet]
    jag = (rough - 0.5) * 0.30 * (1.1 - 0.6 * min(1.0, size))

    # --- the bag: how far inside it every light is
    ax, ay = np.abs(x), np.abs(y)
    if scene == 1:          # two lungs on the two posts, one in while the other's out
        deep = np.where(x < 0, size, other) * 1.05 - (1 - ax) - np.where(ax > 0.8, 1 - np.where(x < 0, size, other), 0) * ay
    elif scene == 2:        # breathing up and down
        deep = size - ay
    elif scene == 3:        # a bellows: pleats that crowd together and spread
        reach = 0.35 + 0.65 * size
        pleat = np.abs((np.where(ay > 0.8, ax, ay) / reach * 3.0) % 1.0 - 0.5)
        deep = np.where(np.where(ay > 0.8, ax, ay) < reach * 1.02, 0.36 - pleat, -1.0)
    else:
        deep = size - ax
    deep = deep + jag
    # blown right out it also bulges back along the sides
    bulge = z > 1.0 - 2.4 * max(0.0, max(size, other if scene == 1 else 0) - 0.80) / 0.3
    face = st["face"] * bulge
    bag = (deep > 0) * face
    rim = ((deep > 0) & (deep < 0.11)) * face
    crease = 0.22 + 0.78 * shade
    crease = crease * (shade > 0.30)                # some folds are in shadow
    wet = np.clip((st["damp"] - st["path"] + 1.2 * (rough - 0.5)) * 6, 0, 1)[:, None]
    skin = c["paper"] + (c["damp"] - c["paper"]) * wet
    glow = bag * crease * (0.50 + 0.30 * busy + 0.35 * ear.rumble * busy) * alive
    rgb += skin * glow[:, None]
    rgb += c["edge"] * (rim * (0.45 + 0.55 * busy) * alive)[:, None]
    # the crackle: a few facets catch the light as it crumples
    if st["crackle"] > 0.04:
        pop = (rough > 0.86) * st["face"] * st["crackle"]
        rgb += c["inside"] * (pop * (0.35 + 0.65 * busy) * alive)[:, None]

    # --- the cold air round it, drawn to the neck as it shrinks and pushed off as it swells
    st["flow"] += 1.1 * (size - was) + beats * 0.05
    dash = ((st["path"] * 1.25 - st["flow"] * 1.6) % 1.0 < 0.24) * (bag <= 0)
    room = np.where(st["front"], 1.0, 0.75)
    rgb += c["air"] * (dash * room * (0.20 + 0.32 * busy * (0.4 + 0.6 * ear.crack)) * alive)[:, None]

    # --- the drop: two hands, and bang
    if burst < 14:
        if burst < 0.45:
            gap = 1.05 - 2.2 * burst
            hand = (np.abs(ax - gap) < 0.22) * (z > -0.6)
            rgb *= 0.15
            rgb += c["inside"] * hand[:, None]
        else:
            t = burst - 0.45
            blown = np.clip((3.2 * t - st["path"] * 0.6 - 0.3 * (1 - z)) * 6 + 1, 0, 1)
            flash = blown * np.exp(-t / 0.9)
            fade = np.clip((13.5 - t) / 6, 0, 1)
            # rags: torn pieces that fall, each strip at its own pace
            pace = 0.10 + 0.22 * st["rand"][st["facet"] % 97]
            torn = st["rand"][((st["facet"] % 97) * 13 + ((y + pace * t * 2) * 5).astype(int) * 29) % CELLS]
            rag = (torn > 0.66) * blown * fade
            rgb *= 1 - 0.85 * fade * np.exp(-t / 9)
            rgb += c["paper"] * (rag * 0.95)[:, None] + c["edge"] * (rag * (torn > 0.93) * 0.8)[:, None]
            rgb += c["inside"] * (flash * (st["front"] | (rough > 0.45)) * 0.95)[:, None]

    rgb *= s.light
    # --- the neck: a pinch of light at the top that opens with the growl, the last thing left before the drop
    neck = (ax < 0.07 + 0.16 * h.level) & (y > 0.8) & st["front"]
    lit = s.hero_light * max(0.25, alive) * (0.45 + 0.55 * h.level)
    rgb *= (1 - neck * lit)[:, None]
    rgb += c["inside"] * (neck * lit)[:, None]
