"""Solar wind meets the pole. Every note of the lead is a pale needle that streaks in from the right, and where
it strikes the top square a tall green fold of the northern lights drops down that post and sways like cloth.

Intro and breakdown: near dark, ribbons on the posts only as long as the needles have made them, and each beat
sends a ripple down the cloth. Drop: the hem tears to magenta, the folds come loose from the posts and whip round
the top ring, so each post flares from top to bottom as a fold goes by, and snares rip pieces off the hem.
After eight bars it becomes one huge wavy sheet rolling through the inside of the cube, then a string of beads
racing round the ring over four thin ribbons. The second drop has both poles at once: the southern lights stand
up from the floor in magenta, turning the other way."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Aurora", "artist": "Camo & Krooked/Metrik", "bpm": 175, "seconds": 263}
SWATCHES = {"oxygen": "#18ff6a", "pale": "#d6fff0", "hem": "#ff1f9c", "high": "#5426ff"}

POST = np.array([0.5, 1.5, 2.5, 3.5], np.float32)  # where the four posts are on the way round the ring


def setup(cube):
    x, y, z = (cube.xyz / 1.33).T.astype(np.float32)
    # Steps round the top square: a whole number in the middle of each side, a half at each post
    big = np.maximum(np.abs(x), np.abs(z)) + 1e-6
    side = np.where(np.abs(x) >= np.abs(z), np.where(x > 0, 0, 2), np.where(z > 0, 1, 3))
    slant = np.select([side == 0, side == 1, side == 2], [z, -x, -z], x) / big
    u = ((side + slant / 2) % 4).astype(np.float32)
    at = Place(cube)
    which = np.floor(u).astype(int) % 4
    # Left posts are reached along the top, right posts by climbing them. Order follows POST.
    ways = [cube.route(5, 7), cube.route(7, 3), cube.route(6, 2), cube.route(4, 6)]
    return {"hero": Hero("lead", 330, 1100), "score": Score(), "at": at, "x": x, "z": z, "y": at.up.astype(np.float32),
            "u": u, "which": which, "off": u - POST[which], "upright": (np.abs(x) > 0.7) & (np.abs(z) > 0.7),
            "ring": at.up > 0.85, "floor": at.up < 0.15, "rag": (at.lane - 0.5).astype(np.float32), "ways": ways,
            "needles": [], "long": np.array([0.35, 0.2, 0.5, 0.25]), "flare": np.zeros(4), "ripple": np.full(4, 9.0),
            "clock": 0.0, "spin": 0.0, "scraps": [], "turn": 0, "tear": 0.0}


def ramp(v):
    return np.clip(v, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, y, u = s.ear, st["y"], st["u"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["needles"], st["scraps"] = [], []
        st["flare"][:] = 0
        st["tear"] = 0.0
    alive = 0.25 + 0.75 * min(1.0, 3 * f.energy)
    storm = s.storm
    raging = storm > 0.5
    st["clock"] += beats
    now = st["clock"]
    scene = s.scene % 3 if raging else -1
    whip = np.exp(-s.since / 2.5)
    st["spin"] += beats * (0.28 + 0.35 * ear.thump + 1.6 * whip)
    st["tear"] += ((1.0 if raging else 0.0) - st["tear"]) * (1 - np.exp(-beats / (0.3 if raging else 6)))

    # --- needles: each note sends one, half a beat from the strike
    if h.note and len(st["needles"]) < 7:
        st["turn"] += 1
        st["needles"].append([0.0, (1, 0, 2, 3)[st["turn"] % 4]])
    for one in st["needles"]:
        was = one[0]
        one[0] += beats / 0.5
        if was < 1 <= one[0]:
            st["flare"][one[1]] = 1.0
            st["long"][one[1]] = min(1.0, st["long"][one[1]] + 0.35)
    st["needles"] = [o for o in st["needles"] if o[0] < 1.7]
    st["flare"] *= np.exp(-beats / 0.9)
    st["long"] += (0.22 - st["long"]) * (1 - np.exp(-beats / 14))
    if ear.beat:
        st["ripple"][ear.beats % 4] = 0.0
    st["ripple"] += beats / 1.6

    # --- the cloth: g is how green-bright each light is, m how magenta, v how violet
    n = len(y)
    which, off = st["which"], st["off"]
    g, m = np.zeros(n, np.float32), np.zeros(n, np.float32)
    calm = 1.0 - ramp((storm - 0.3) * 3)
    if calm > 0.01 or scene == 2:
        # a ribbon hung on each post, swaying across its width
        sway = 0.075 * np.sin(5.5 * y - 0.9 * now + 1.7 * which) + 0.03 * np.sin(11 * y - 1.7 * now + which)
        thin = 0.068 if scene != 2 else 0.055
        ribbon = ramp((thin + 0.03 * st["flare"][which] - np.abs(off - sway)) * 40) * st["upright"]
        length = st["long"][which] if scene != 2 else 0.6 + 0.4 * st["flare"][which]
        above = y - (1 - length + 0.05 * np.sin(9 * off * 6 + 2 * now))
        roll = np.clip(1 - np.abs((1 - y) - st["ripple"][which]) / 0.09, 0, 1)
        lit = ribbon * ramp(above * 25)
        some = calm if scene != 2 else 1.0
        g += lit * (0.42 + 0.8 * st["flare"][which] + 0.6 * roll * s.drive) * some
        m += lit * ramp(1 - above / 0.13) * (0.25 + 0.75 * st["tear"]) * some
    poles = [(1, y)] if s.drops < 2 else [(1, y), (-1, 1 - y)]
    if scene == 0:
        # torn loose: three folds whip round the ring, trailing down whatever they pass
        for way, high in poles:
            lean = way * st["spin"] - 0.32 * (1 - high) + 0.05 * np.sin(8 * high - 3 * now)
            place = (u * 3 / 4 - lean) % 1.0
            inside_ = ramp(place * 14) * ramp((0.58 - place) * 14)
            pleat = 0.45 + 0.75 * (np.sin(6.283 * (u * 4 + 1.6 * now * way + 0.8 * high)) > -0.3)
            hem = 0.12 + 0.20 * st["rag"] + 0.10 * np.sin(5 * u + 2 * now) + 0.35 * (len(poles) - 1)
            above = high - hem
            lit = inside_ * ramp(above * 25) * pleat
            if way > 0:
                g += lit * (0.85 + 0.35 * ear.thump) * storm
                m += lit * ramp(1.3 - above / 0.30) * 1.3 * storm
            else:
                m += lit * (0.85 + 0.35 * ear.crack) * storm
    elif scene == 1:
        # one enormous wavy sheet rolls through the inside
        turn = 0.10 * now
        a, b = np.cos(turn), np.sin(turn)
        along, across = a * st["x"] + b * st["z"], a * st["z"] - b * st["x"]
        for way, high in poles:
            wave = 0.80 * np.sin(0.32 * now * way) + 0.30 * np.sin(2.6 * along - 1.1 * now * way + 1.5 * high)
            gap = np.abs(across - wave)
            above = high - (0.10 + 0.40 * (len(poles) - 1) + 0.08 * np.sin(5 * along + 2 * now))
            lit = ramp((0.34 + 0.10 * ear.thump - gap) * 18) * ramp(above * 20) * storm
            if way > 0:
                g += lit * (0.85 + 0.35 * ear.thump)
                m += lit * ramp(1.3 - above / 0.30) * 1.3
            else:
                m += lit * 0.9
    elif scene == 2:
        for way, high in poles:  # beads race round the ring
            band = st["ring"] if way > 0 else st["floor"]
            bead = np.abs((u * 2 - way * 1.1 * st["spin"] * 2) % 1.0 - 0.5)
            lit = ramp((0.24 - bead) * 25) * band * storm
            if way > 0:
                g += lit
            else:
                m += lit
    # snares rip scraps off the hem, and they fall down a post
    if ear.snap and raging and len(st["scraps"]) < 6:
        st["scraps"].append([0.75, int(f.cube.rng.integers(4))])
    for scrap in st["scraps"]:
        scrap[0] -= beats * 0.55
        m += ramp((0.05 - np.abs(y - scrap[0] - 0.5 * off)) * 40) * (which == scrap[1]) * st["upright"]
    st["scraps"] = [q for q in st["scraps"] if q[0] > -0.1]

    m = np.minimum(m, 1.2)
    g = np.minimum(g, 1.2) * (1 - np.minimum(m, 1))
    v = g * np.clip((y - 0.55) * 1.6, 0, 0.75) * (0.4 + 0.6 * calm)  # violet at the very top of the cloth
    rgb += (g - v)[:, None] * c["oxygen"] + v[:, None] * c["high"] * 1.2 + m[:, None] * c["hem"]
    dim = 1 - 0.35 * h.shine * (1 if raging else 0.4)
    rgb *= s.light * alive * dim

    # --- the hero: needles, then the spark where they strike
    for age, post in st["needles"]:
        idx, along = st["ways"][post]
        behind = age * 1.12 - along
        body = ramp(behind * 30) * ramp((0.42 - behind) * 5) * (age < 1.45)
        rgb[idx] += (body * s.hero_light * 1.25)[:, None] * c["pale"]
        if age >= 1:
            hit = np.abs(u - POST[post])
            spark = ramp((0.30 * (age - 1) / 0.7 + 0.14 - hit) * 25) * st["ring"] * (1 - (age - 1) / 0.7)
            rgb += (spark * s.hero_light * 1.2)[:, None] * c["pale"]
