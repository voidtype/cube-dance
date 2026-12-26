"""A clear night with big meteors, every one on the same slant: right, down and towards the crowd. Each note of the riff
lets one go, a hard white head as wide as the beam with a long mint tail behind it, and each kick shoves them all along.
At the drop a lilac star plunges down a front post and stops dead. Its flash fills the whole post, and it hangs there while
the shower streams past, flaring with the riff and throwing a glint across all the other posts, then it falls
upwards and burns in the corner it came from. After the long breakdown the sky runs backwards: the meteors climb, and two
stars hang on the two front posts from the first beat. The snare makes corners twinkle and the bass is the Milky Way.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Shooting Stars", "artist": "Bag Raiders", "bpm": 125, "seconds": 235}
SWATCHES = {"mint": "#30ffb0", "silver": "#dfeaff", "lilac": "#a040ff", "core": "#ecd0ff", "night": "#28489a"}
MOST = 4
# Every road goes along x, down y or along z. Corner numbers hold one bit for each (x 4, y 2, z 1).
# The crowd sees the front, so every other meteor crosses it from end to end.
ROADS = ((3, 7, 5), (2, 0, 1, 5), (3, 1, 5), (2, 6, 7, 5), (2, 3, 7, 5), (2, 6, 4, 5), (2, 3, 1, 5), (2, 0, 4, 5))


def add(rgb, tone, much, where=None):
    """Add a colour where there's any of it. ``where`` says which lights ``much`` is about."""
    lit = np.flatnonzero(much > 0.004)
    if lit.size:
        spot, much = lit if where is None else where[lit], much[lit].astype(np.float32)
        for k in range(3):
            rgb[spot, k] += tone[k] * much


def setup(cube):
    at = Place(cube)
    lanes = {}
    for road in ROADS:
        for a, b in zip(road, road[1:]):
            pixels, along = cube.route(a, b)
            lanes[a, b] = pixels, along.astype(np.float32)
    sky = np.flatnonzero(at.grain > 0.991)
    slant = ((at.x - at.y + at.z) / 3 + 1) / 2        # 0 where they all come from, 1 where they all go
    milk = slant - 0.52 - 0.07 * np.sin(4 * at.x + 3 * at.z)
    pillar = np.flatnonzero((np.abs(at.x) > 0.70) & (np.abs(at.z) > 0.70))
    return {"hero": Hero("lead", 300, 1400), "score": Score(), "lanes": lanes, "sky": sky,
            "phase": cube.rng.random(len(sky)) * 6.28, "falling": [], "road": 0, "wait": 9.0, "quiet": 0.0, "twin": False, "usual": 0.0, "before": 1.0,
            "milk": np.abs(milk).astype(np.float32), "dust": at.grain, "gaps": at.gaps.astype(np.float32),
            "twinkle": 9.0, "turned": 0, "bass": 0.0, "clock": 0.0, "flare": 0.0, "sweep": 0.0, "corner": cube.corner,
            "pillar": pillar, "high": cube.xyz[pillar, 1].astype(np.float32),
            "own": {top: np.sign(at.x[pillar]) * (1 if top & 4 else -1) + np.sign(at.z[pillar]) > 1 for top in (7, 3)},
            "burn": np.zeros(8), "hung": 0.0}


def bass(f):
    """How much bass there is right now, not levelled, so a breakdown is really quieter."""
    wave = f.audio.wave
    if wave is None or len(wave) < 32:
        return 0.3 * float(f.audio.bass)
    run = np.cumsum(np.mean(wave, axis=1, dtype=np.float64))
    n = len(run) // 16
    return float(np.sqrt(np.mean(np.square((run[n:] - run[:-n]) / n))))


def send(st, speed, tail):
    """One more meteor, on the next road along."""
    if len(st["falling"]) < MOST:
        road = ROADS[st["road"] % len(ROADS)]
        st["road"] += 1
        st["falling"].append([0.0, speed, tail, [st["lanes"][a, b] for a, b in zip(road, road[1:])]])


def star(st, c, rgb, top, y, size, flare, flash, power):
    """A hard bright middle with spikes up and down the post, and a glint level with it on all the others."""
    there, own = st["pillar"], st["own"][top]
    away = np.abs(st["high"] - np.float32(y))
    middle = own * np.clip((size - away) / 0.03, 0, 1)
    heart = own * np.clip((0.55 * size - away) / 0.03, 0, 1)
    spike = own * np.clip(1 - away / (size + 0.15 + 0.80 * flare), 0, 1)
    glint = ~own * np.clip((0.13 + 0.05 * flare - away) / 0.02, 0, 1) * flare
    if flash > 0:                                     # the whole post, white in the middle and lilac to its ends
        middle = np.maximum(middle, own * (away < 2.8 * flash))
        heart = np.maximum(heart, own * (away < 0.55 * flash))
    add(rgb, c["lilac"], (np.maximum(middle, spike) + 0.75 * glint) * power, there)
    add(rgb, c["core"], (heart + 0.55 * glint) * power, there)


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    if f.discontinuity:
        st["falling"].clear()
        st.update(clock=0.0, hung=0.0, quiet=0.0, twin=False, usual=0.0, before=1.0)
        st["burn"][:] = 0
    b = 0.0 if f.freeze else f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    wild = s.storm > 0.5
    busy = wild or s.drive > 0.5
    st["wait"] += b
    st["clock"] += b
    st["sweep"] += b
    if s.drop:                                        # out of a long breakdown, everything is double and backwards
        st["twin"], st["before"] = st["quiet"] > 16, max(st["usual"], 0.005)
        st["clock"] = st["quiet"] = 0.0
        st["falling"].clear()
        for _ in range(3):                            # and the shower breaks with it
            send(st, 1.2, 0.9)
        st["wait"] = 0.0
    st["quiet"] = max(s.calm, st["quiet"] - 2 * b)
    low = bass(f)
    if s.drops and s.since < 0.3 and low > 2.5 * st["before"]:
        st["twin"] = True                             # the bass came from nowhere, so that was a breakdown
    st["usual"] += (low - st["usual"]) * (1 - np.exp(-f.dt / 1.3))
    twin = st["twin"]
    back = twin != f.reverse
    if h.note:
        st["flare"] = 1.0
    st["flare"] *= np.exp(-b / 0.40)
    st["burn"] *= np.exp(-b / 1.6)

    # --- a few fixed stars, so the dark has some depth ---
    glow = 0.13 + 0.10 * np.sin(st["phase"] + st["sweep"] * 0.7)
    rgb[st["sky"]] += np.outer(glow * alive, c["silver"] * 0.6 + c["night"]).astype(np.float32)

    # --- who falls next: one for every note, and never an empty sky ---
    if alive > 0.2 and b:
        few = len(st["falling"]) < (3 if busy else 2)
        if h.note and st["wait"] > (0.45 if busy else 0.9) or few and st["wait"] > (0.6 if busy else 1.6):
            st["wait"] = 0.0
            send(st, 0.95 if busy else 0.55, 0.75 if busy else 0.95)
    shove = 1 + 1.1 * ear.thump * s.drive             # the kick shoves them all along
    for one in st["falling"]:
        one[0] += one[1] * b * shove
        head, _, tail, path = one
        for k, (pixels, along) in enumerate(path):
            if back:                                  # the same road, walked from its far end
                k, along = len(path) - 1 - k, 1 - along
            if not k - 0.05 < head < k + 1 + tail:
                continue
            late = head - k - along
            add(rgb, c["mint"], ((late >= 0.13) & (late < tail)) * (1 - 0.75 * np.clip(late / tail, 0, 1)) * alive, pixels)
            add(rgb, c["silver"], ((late >= 0) & (late < 0.13)) * 1.15 * alive, pixels)
    st["falling"] = [x for x in st["falling"] if x[0] < len(x[3]) + x[2]]

    # --- the full sky, as strong as the beat ---
    go = s.drive * alive * (0.65 + 0.35 * s.storm)
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-f.dt / (0.03 if ear.rumble > st["bass"] else 0.15)))
    if go > 0.05:
        band = np.clip((0.02 + 0.10 * st["bass"] - st["milk"]) * 40, 0, 1) * (st["dust"] > 0.35)
        add(rgb, c["night"], band * (0.50 + 0.60 * st["bass"]) * go)
    st["twinkle"] += b
    if ear.snap and go > 0.3 and st["twinkle"] > 0.7:
        st["twinkle"], st["turned"] = 0.0, st["turned"] + 1
    if st["twinkle"] < 1.3 and go > 0.1:              # a front corner and the one furthest from it
        near = (7, 1, 3, 5)[st["turned"] % 4]
        for top in (near, near ^ 7):
            spike = np.clip((0.12 + 0.24 * np.exp(-st["twinkle"] / 0.35) - st["gaps"][:, top]) * 9, 0, 1)
            add(rgb, c["silver"], spike * np.clip(1.3 - st["twinkle"], 0, 1) * 0.8 * go)
    if wild:
        rgb *= np.float32(1 - 0.30 * h.level)         # the shower makes room for the riff
    rgb *= np.float32(s.light)

    # --- the star that stops, on one front post and then the other. Later there's one on each ---
    st["hung"] += (wild - st["hung"]) * (1 - np.exp(-b / (0.1 if wild else 1.5)))
    if s.drop:
        st["hung"] = 1.0
    power = st["hung"] * alive * s.hero_light
    cycle, part = divmod(st["clock"], 16)
    lead = (7, 3)[int(cycle) % 2]
    for j, top in enumerate((lead, lead ^ 4) if twin else (lead,)):
        stop = 0.28 if j == 0 else -0.42
        begin, end = (-1.2, 1.2) if back else (1.2, 1.2)
        if part < 0.25:                               # a plunge, and no easing at all at the end of it
            y = begin + (stop - begin) * part / 0.25
        elif part < 12:
            y = stop
        else:
            y = stop + (end - stop) * min(1.0, ((part - 12) / 1.75) ** 2.5)
        landed = part > 13.75
        if landed and wild:
            st["burn"][top] = max(st["burn"][top], 0.55 + 0.45 * st["flare"])
        shock = float(np.exp(-max(0.0, part - 1.25) / 0.45)) if part >= 0.25 else 0.0   # full for a beat, then it shrinks back
        if power > 0.02 and not landed:
            star(st, c, rgb, top, y, 0.26 + 0.10 * h.level, max(st["flare"], shock), shock if shock > 0.1 else 0.0, power)
            if part < 0.25 or part > 12.4:            # a solid tail behind it while it travels
                low, high = sorted((y, begin if part < 0.25 else stop))
                tail = st["own"][top] & (st["high"] > low) & (st["high"] < high)
                add(rgb, c["lilac"], tail * (0.8 * power), st["pillar"])
    # Outside the chorus it's only a corner that answers the tune
    if not wild and s.drops:
        st["burn"][lead] = max(st["burn"][lead], 0.7 * h.level * h.shine)
    for top in np.flatnonzero(st["burn"] > 0.03):
        rgb[st["corner"][top]] += (c["lilac"] * np.float32(st["burn"][top] * alive * s.hero_light)).astype(np.float32)
