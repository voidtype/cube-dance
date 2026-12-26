"""A newspaper press with one bad sheet. Cream pages wrap round the cube's rollers in perfect step: along the
floor, up the front, back over the top, until the bass grabs a leading edge. The page buckles into sharp pleats,
and half a beat later the page behind trips on it, under a blinking red lamp. The drop is the pile-up: zigzag wads
are thrown from the back into the front face, crumple there and get wiped away sideways by the rollers. Later the
press runs double speed and trips over itself, then a jammed page fans open round one roller with the growl."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Struikel", "artist": "Posij/d:enigma", "bpm": 140, "seconds": 276}
SWATCHES = {"cream": "#ffdf9e", "white": "#fff4da", "lamp": "#ff1408", "steel": "#2f5f9a"}

PAGE = 0.78   # length of a page, in edges
PAGES = 2     # in flight on a loop of four edges


def tri(v):
    return np.abs(v % 1.0 - 0.5) * 4 - 1


def paint(rgb, colour, light):
    """Add light only where there is some."""
    i = np.flatnonzero(light)
    rgb[i] += colour * light[i, None].astype(np.float32)


def setup(cube):
    g = Place(cube)
    x, y, z = (np.asarray(v, np.float32) for v in (g.x, g.y, g.z))
    # The way of the paper round the frame, seen from the side: floor, front, top, back
    flat = np.abs(y) >= np.abs(z)
    way = np.where(flat, np.where(y < 0, (z + 1) / 2, 2 + (1 - z) / 2),
                   np.where(z > 0, 1 + (y + 1) / 2, 3 + (1 - y) / 2)).astype(np.float32) % 4
    roller = ~g.corner & (np.abs(y) > 0.75) & (np.abs(z) > 0.75)
    lamp = np.zeros(cube.n, bool)
    lamp[cube.corner[7]] = True
    # A fan opens round the front bottom roller
    turn = np.arctan2(y + 1.0, 1.0 - z).astype(np.float32) / (np.pi / 2)
    return {"hero": Hero("bass", 45, 260), "score": Score(), "x": x, "y": y, "z": z, "way": way,
            "roller": roller, "lamp": lamp, "turn": turn, "base": 0.0, "roll": 0.0,
            "lag": [0.0] * PAGES, "held": [0.0] * PAGES, "trip": [], "next": 6.0, "who": 0,
            "wads": [], "gap": 9.0, "count": 0, "blink": 9.0, "fan": 0.0, "spin": 0.0}


def pages(f, s, st, beats, speed, every, note):
    """Move the press on, and trip whichever page is due. Gives the light of the paper and its hard edges."""
    st["base"] += beats * speed
    st["next"] -= beats
    if st["next"] <= 0 and note:
        st["next"] = every
        first = st["who"] % PAGES
        st["who"] += 1
        st["trip"] = [[0.0, first], [0.5, (first + 1) % PAGES]]
        st["blink"] = 0.0
    for one in st["trip"]:
        one[0] -= beats
        if one[0] <= 0:
            st["held"][one[1]] = 0.62 * PAGE / speed
    st["trip"] = [one for one in st["trip"] if one[0] > 0]
    paper, lip = np.zeros(len(st["x"]), np.float32), np.zeros(len(st["x"]), np.float32)
    for i in range(PAGES):
        if st["held"][i] > 0:
            st["held"][i] -= beats
            st["lag"][i] = min(0.7 * PAGE, st["lag"][i] + beats * speed)  # the front is stuck, the tail isn't
        else:
            st["lag"][i] *= np.exp(-beats / 0.35)
        lag = st["lag"][i]
        long = PAGE - lag
        back = (st["way"] - (st["base"] + i * 4 / PAGES - PAGE)) % 4  # edges from the tail
        crush = lag / PAGE
        on = back < long
        part = back / long
        # Flat paper has one fold down the middle. Buckled paper is all pleats, leaning left and right.
        flat = np.abs(part - 0.5) > 0.045
        pleat = (part * 5 + 0.45 * tri(st["x"] * 0.75)) % 1.0 < 0.5
        body = pleat if crush > 0.12 else flat
        paper += on * body * (0.34 + 0.9 * crush)
        lip += on * (long - back < 0.075)
    return paper, lip


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats = min(0.5, f.dt / s.span)
    x, y, z = st["x"], st["y"], st["z"]
    if f.discontinuity:
        st.update(wads=[], trip=[], lag=[0.0] * PAGES, held=[0.0] * PAGES, next=4.0, gap=9.0)
    alive = min(1.0, 4 * f.energy)
    st["gap"] += beats
    st["blink"] += beats
    st["roll"] += beats * 0.5
    note = h.note or s.ear.kick
    storm = s.storm > 0.45 or s.since < 32
    order = (0, 1, 2, 3) if s.drops < 2 else (2, 3, 0, 1)
    scene = order[s.scene % 4] if storm else -1
    if s.drop:
        st["wads"], st["trip"], st["gap"] = [], [], 9.0

    # The rollers: thin steel marks winding along four bars
    marks = st["roller"] & ((x * 2.5 + st["roll"]) % 1.0 < 0.14)
    paint(rgb, c["steel"], marks * (0.55 * alive))

    if scene in (-1, 1):
        calm = s.drive < 0.4 and not storm
        speed = 0.5 if scene == 1 else 0.22 if calm else 0.3
        paper, lip = pages(f, s, st, beats, speed, 3.0 if scene == 1 else 11.0 if calm else 7.0, note)
        power = (1.05 + 0.25 * h.level if scene == 1 else 0.6 if calm else 0.8) * alive
        paint(rgb, c["cream"], paper * power)
        paint(rgb, c["white"], lip * (power * 0.9))
    elif scene in (0, 2):
        # The pile-up. Each bass note throws a wad from the back, never more than one a beat.
        late = st["gap"] > 3.4 and s.ear.beat and f.energy > 0.15   # a long growl still moves the pile
        if s.drop or late or (note and st["gap"] > (1.9 if scene == 0 else 1.45)):
            n = st["count"]
            st["count"] += 1
            st["gap"] = 0.0
            st["blink"] = 0.0 if n % 2 == 0 else st["blink"]
            st["wads"] = st["wads"][-2:] + [[0.0, n]]
        for wad in st["wads"]:
            wad[0] += beats
        st["wads"] = [w for w in st["wads"] if w[0] < 24]
        for k, (age, n) in enumerate(st["wads"]):
            side = scene == 2 and n % 2
            deep, wide = (x, z) if side else (z, x)
            if n % 4 >= 2:
                wide = -wide
            fly = min(1.0, age / 0.42)
            old = k < len(st["wads"]) - 1
            at = -1.15 + 2.1 * fly
            crease = tri(y * 1.1 + 0.55 * wide + 0.37 * n)          # the torn, zigzag front of the wad
            thick = 0.46 - 0.20 * fly
            solid = np.abs(deep - at - 0.20 * (1 - fly) * crease) < thick
            squash = 2.2 + 1.6 * fly + 1.2 * h.level * (not old)      # pleats tighten as it hits, and with the growl
            pleat = (squash * (y + 0.32 * tri(wide * 1.3)) * 0.8 + 0.21 * n) % 1.0
            clean = pleat < 0.5
            smear = (pleat > 0.5) & (pleat < 0.58)
            # The rollers kick it clear sideways as the next one comes
            gone = min(1.0, st["gap"] / 0.8) if k == len(st["wads"]) - 2 else float(old)
            if gone >= 1:
                continue
            left = wide > -1.15 + 2.4 * gone
            roller = np.abs(wide - (-1.15 + 2.4 * gone)) < 0.07
            hit = np.exp(-max(0.0, age - 0.42) / 0.7)
            bright = (0.6 + 0.6 * hit + 0.4 * h.level) * alive
            shown = solid & left
            paint(rgb, c["cream"], (shown & clean) * bright)
            paint(rgb, c["lamp"], (shown & smear) * (0.4 * bright))
            if 0 < gone < 1:
                paint(rgb, c["steel"], (roller & (np.abs(deep - at) < 0.35)) * (1.6 * alive))
    else:
        # One page fanned open round the front roller, its pleats swinging with the growl
        if note and st["gap"] > 1.9:
            st["gap"] = 0.0
            st["count"] += 1
            st["blink"] = 0.0
        want = 0.25 + 0.75 * h.level
        st["fan"] += (want - st["fan"]) * (1 - np.exp(-beats / (0.12 if want > st["fan"] else 0.5)))
        flip = st["count"] % 2
        a = 1 - st["turn"] if flip else st["turn"]
        opened = np.clip(st["fan"] * 1.15, 0.12, 1.1)
        blade = (a / opened * 4.5 + 0.18 * tri(x * 0.75)) % 1.0 < 0.42
        paint(rgb, c["cream"], ((a < opened) & blade) * ((0.6 + 0.6 * h.level) * alive))
        paint(rgb, c["white"], (np.abs(a - opened) < 0.035) * (0.9 * alive))

    rgb *= s.light
    # The lamp: two slow blinks after every jam, in one corner
    b = st["blink"]
    lamp = np.exp(-(b % 1.5) / 0.6) if b < 3 else 0.0
    rgb[st["lamp"]] *= 1 - 0.9 * lamp
    paint(rgb, c["lamp"], st["lamp"] * ((lamp * 1.1 + 0.05) * alive * s.hero_light))
