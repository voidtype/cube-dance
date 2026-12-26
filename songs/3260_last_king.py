"""Winning at the free card game. A bottle-green table is the front of the frame, with four piles along its top edge.
In the verses each note sends a white-edged card up a front post, along the top and home, with a small white click, and the
piles fatten. Just before the drop the table goes dark and one last king climbs. At the drop the piles jump off: cards fall
down the posts and bounce on the kick in shorter and shorter hops, leaving a copy of themselves at every step, while their
shadows walk along the floor. Red and black stripes stack up over the frame. The second win pours upwards off the floor."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "4Me", "artist": "Bad Computer", "bpm": 128.0, "seconds": 233}
SWATCHES = {"felt": "#00622e", "card": "#fff6e6", "red": "#f0061c", "black": "#07071c", "gold": "#ffb020"}
SLOTS = np.array([-0.84, -0.28, 0.28, 0.84], np.float32)  # the four piles, in metres across the top
HOPS = (2.05, 1.5, 1.0, 0.6)  # how high each bounce is, one a beat


def setup(cube):
    x, y, z = (cube.xyz[:, i].astype(np.float32) for i in range(3))
    front, back = z > 0.98, z < -0.98
    side = np.abs(x) > 0.98
    upright = side & (np.abs(z) > 0.98)
    return {"hero": Hero("lead", 300, 950), "score": Score(), "at": Place(cube), "x": x, "y": y, "z": z,
            "front": front, "back": back, "upright": upright,
            "rail": (np.abs(y) > 0.98) & (np.abs(z) > 0.98), "deep": (np.abs(y) > 0.98) & side,
            "table": np.zeros((cube.n, 3), np.float32), "fly": [], "jump": [], "pile": np.zeros(4), "click": np.zeros(4),
            "deal": 0, "win": 0.0, "step": 0.0, "flip": 0.0, "wait": 9.0}


def stamp(table, where, off, half, face, edge):
    """Lay a card over whatever is there: a flat face with a hard white border."""
    off = np.abs(off)
    on = where & (off < half)
    table[on] = face
    table[on & (off > half - 0.055)] = edge


def render(f, rgb):
    st, c = f.state, f.colour
    s = st["score"].follow(f, st["hero"])
    h, ear, x, y = st["hero"], s.ear, st["x"], st["y"]
    beats = f.dt / s.span
    table = st["table"]
    if f.discontinuity:
        table[:] = 0
        st["fly"], st["jump"], st["pile"][:] = [], [], 0
    alive = min(1.0, 3 * f.energy)
    st["win"] = win = float(s.storm > 0.5 or s.drops > 0 and s.drive > 0.8 and s.togo > 32)
    up = -1.0 if s.drops and s.drops % 2 == 0 else 1.0  # the second win falls upwards
    st["click"] *= np.exp(-beats / 0.35)
    st["flip"] = 1.0 if ear.snap else st["flip"] * np.exp(-beats / 0.35)
    st["wait"] += beats

    if s.drop:
        table[:] = 0
        st["fly"], st["jump"] = [], []
    # A card for every note, or for every beat when the tune rests
    if not win and st["wait"] > 0.45 and (h.note or ear.beat and s.drive > 0.3) and alive > 0.2:
        st["fly"] = st["fly"][-5:] + [[0.0, st["deal"] % 4, st["deal"] // 4 % 2 ^ st["deal"] % 2]]
        st["deal"] += 1
        st["wait"] = 0.0
    if win and ear.beat:
        n = st["deal"]
        st["deal"] += 1
        both = s.scene % 2 == 1 or s.since < 1
        for way in ((-1, 1) if both else ((-1,) if n % 2 else (1,))):
            st["jump"].append([0.0, way, (n + (way > 0)) % 2, -1.0 if s.scene % 4 >= 2 else 1.0])
        st["jump"] = st["jump"][-10:]
    if s.drive < 0.3 and 16 < s.calm < 16.3 and s.drops:
        st["pile"][:] = 0  # a new game

    # The table keeps what was painted on it for a while
    table *= np.exp(-beats / (1.7 if win else 0.5))
    st["step"] += beats * 8  # eight copies a beat
    painted = st["step"] >= 1
    st["step"] %= 1.0
    for one in st["jump"]:
        one[0] += beats
    st["jump"] = [one for one in st["jump"] if one[0] < 5]
    if painted or s.drop or ear.beat:
        for age, way, red, walk in st["jump"]:
            k, u = int(age), age % 1.0
            high = 1.1 - 2.2 * u * u if k == 0 else -1.1 + HOPS[min(k, 4) - 1] * 4 * u * (1 - u)
            face = c["red"] if red else c["black"]
            stamp(table, st["upright"] & (x * way > 0), y - up * high, 0.23, face, c["card"])
            # its place on the floor: from the middle out to the corner, or the other way
            over = 0.1 + 0.27 * age if walk > 0 else 1.3 - 0.27 * age
            stamp(table, st["rail"] & (y * up < 0), x - way * over, 0.17, face, c["card"])
            stamp(table, st["deep"] & (y * up < 0) & (x * way > 0), np.abs(st["z"]) - (1.3 - 0.27 * age), 0.17, face, c["card"])

    # The felt: dark green, breathing with the bass, and gone just before a win
    hush = float(np.clip((s.togo - 3) / 5, 0, 1)) if s.togo < 90 else 1.0
    felt = (0.40 + 0.30 * ear.rumble + 0.25 * ear.thump * s.drive) * alive * hush * (0.26 if win else 0.85)
    rgb += c["felt"] * (felt * (st["front"] + 0.2 * st["back"] * (1 - win)))[:, None]
    lum = table.max(axis=1)
    covered = lum > 0.05
    rgb[covered] = table[covered]
    if win:
        rgb[covered] *= 0.72 + 0.4 * ear.thump

    # The piles, four neat blocks along the top. On the snare they all turn over.
    pile = st["pile"]
    if win:
        pile += (1.0 - pile) * min(1.0, beats)
    top = st["rail"] & (y * up > 0)
    turn = int(st["deal"]) if win else 0
    for i, at in enumerate(SLOTS):
        half = 0.05 + 0.17 * pile[i]
        off = np.abs(x - at)
        on = top & (off < half) & (st["front"] | bool(win))
        if pile[i] < 0.03:
            continue
        tone = c["red"] if (i + turn) % 2 else c["black"]
        rgb[on] = (tone + (c["card"] - tone) * (st["flip"] * 0.9 if win else 0)) * alive
        rgb[on & (off > half - 0.05)] = c["card"] * (0.55 + 0.45 * ear.thump) * alive
    rgb *= s.light

    # The hero: cards going home
    for one in st["fly"]:
        was = one[0]
        one[0] += beats / 0.9
        slot, red = one[1], one[2]
        way = -1 if slot < 2 else 1
        inner = 1.3 - abs(SLOTS[slot])
        gone = one[0] ** 0.8 * (2.5 + inner)  # metres up the post, then in along the top
        face = c["red"] if red else c["black"]
        lit = np.zeros((f.cube.n, 3), np.float32)
        post = st["upright"] & st["front"] & (x * way > 0)
        if gone < 2.7:
            stamp(lit, post, y + 1.25 - gone, 0.27, face, c["card"])
            tail = post & (y < gone - 1.52) & (y > gone - 2.5)
            lit[tail] = face * 0.35
        if gone > 2.3:
            stamp(lit, st["rail"] & st["front"] & (y > 0), x - way * (1.3 - (gone - 2.5)), 0.2, face, c["card"])
        on = lit.max(axis=1) > 0
        rgb[on] = lit[on] * s.hero_light * alive
        if was < 1 <= one[0]:
            pile[slot] = min(1.0, pile[slot] + 0.13)
            st["click"][slot] = 1.0
    st["fly"] = [one for one in st["fly"] if one[0] < 1]
    for i, at in enumerate(SLOTS):
        if st["click"][i] > 0.03 and not win:
            rgb += c["card"] * (st["click"][i] * s.hero_light * (st["front"] & (y > 0.98) & (np.abs(x - at) < 0.25)))[:, None]
    # The last king: a gold-edged card climbs both front posts as the lights go
    if s.togo < 6:
        king = 1.1 - 2.2 * max(0.0, s.togo - 0.5) / 5.5
        on = st["front"] & st["upright"] & (np.abs(y - king) < 0.2)
        rgb[on] = c["gold"] * 0.8 * alive
