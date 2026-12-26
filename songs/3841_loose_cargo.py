"""Loose cargo in a ship's hold. The cube is the hull: dark teal bilge water leans left, leans right, and one heavy
rust-orange crate, lashed down at first, creaks, lets go, grinds across the floor and booms into the wall on the beat.
In the break the hold floods and the crate floats up a pair of posts. On the drop three crates are loose: the heavy
one on the floor, an amber one across the deckhead, a small quick one from bow to stern, and each slam knocks a jet
of white spray up the side it hits. The second drop is a cross sea: the ship swings round and all of it changes walls.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "LEFT TO RIGHT (33 Below Remix)", "artist": "Odd Mob", "bpm": 136.0, "seconds": 218}
SWATCHES = {"rust": "#ff3203", "amber": "#ffa21a", "bilge": "#00808a", "spray": "#e8fbff"}
KNOBS = {"lean": Knob(1.0, 0.2, 1.6), "spray": Knob(1.0, 0.0, 1.5)}
PADS = {"slam": Pad("fire", "spray"), "flood": Pad("hold", "bilge")}
SPAN = (4.0, 2.0, 1.0)                                    # beats each crate takes from wall to wall
HALF = (0.40, 0.30, 0.20)                                 # and half its length, for a cube 2 wide
WALL = 0.98


def setup(cube):
    g = Place(cube)
    run_lag = cube.rng.random(len(cube.runs))[g.run]
    walls = {(j, hit): np.flatnonzero(v * hit > 0.80) for j, v in ((0, g.x), (1, g.z)) for hit in (-1.0, 1.0)}
    decks = {hit: np.flatnonzero(np.abs(g.y - hit) < 0.26) for hit in (-1.0, 1.0)}
    return {"walls": walls, "decks": decks, "hero": Hero("bass", 45, 260), "score": Score(), "at": g, "lag": run_lag.astype(np.float32),
            "x": g.x.astype(np.float32), "y": g.y.astype(np.float32), "z": g.z.astype(np.float32),
            "clock": 0.0, "turn": [0, 0, 0], "tilt": 0.0, "loose": 0.0, "level": -0.9, "swing": 0,
            "jets": [], "jolt": 9.0, "heat": 0.0, "float": 0.0}


def slide(clock, span):
    """Where a crate is, -1 to 1, and how fast it goes: stuck while the ship leans, then all at once."""
    n = np.floor(clock / span)
    q, side = clock / span - n, 1.0 if int(n) % 2 else -1.0
    go = np.clip((q - 0.40) / 0.60, 0, 1)
    back = 0.13 * np.sin(np.pi * min(q / 0.16, 1.0))      # knocked back off the wall
    return side * (1 - 2 * go * go - back), go, side


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    if f.discontinuity:
        st["jets"].clear()
    alive = min(1.0, 4 * f.energy)
    storm = s.storm if s.drops else 0.0
    ease = lambda t: 1 - float(np.exp(-beats / t))

    # --- the ship's clock runs in beats, held to the music's own beat; a drop is always a slam
    st["clock"] += beats
    off = (f.audio.beat - st["clock"] + 0.5) % 1 - 0.5
    st["clock"] += 0.15 * off * (beats > 0)
    if s.drop:
        st["clock"] = 4.0 * np.ceil(st["clock"] / 4)
        st["float"], st["loose"], st["level"] = 0.0, 1.0, -0.85
    clock = st["clock"] = float(st["clock"])
    adrift = (s.drive < 0.4 and s.calm > 4 and s.opened > 8) or f.pad["flood"].held
    st["float"] += (adrift - st["float"]) * ease(0.15 if s.since < 1 else 3.0)
    lashed = s.opened < 24 and not s.drops                # it only strains at first
    st["loose"] += ((not lashed) - st["loose"]) * ease(0.5)
    if storm > 0.3 and s.drops >= 2:
        st["swing"] = int(s.since // 8) % 2
    elif s.drops < 2:
        st["swing"] = int(s.since // 32) % 2 if s.drops else 0
    a, b, y = (st["z"], st["x"], st["y"]) if st["swing"] else (st["x"], st["z"], st["y"])

    # --- the crates
    crates = []
    where, go, side = slide(clock, SPAN[0])
    strain = 0.06 * np.sin(clock * np.pi * 0.5) + 0.03 * h.level * np.sin(clock * 12.6)
    reach = WALL - HALF[0]
    crates.append((0, a, -1.0, (where * st["loose"] + strain * (1 - st["loose"])) * reach, go * st["loose"]))
    if storm > 0.25:
        u, g2, _ = slide(clock + 2.0, SPAN[1])
        crates.append((1, a, 1.0, u * (WALL - HALF[1]), g2))
        u, g3, _ = slide(clock, SPAN[2])
        crates.append((2, b, -1.0, u * (WALL - HALF[2]), g3))
    st["jolt"] += beats
    for i, span in enumerate(SPAN):                       # did one just hit?
        turn = int(np.floor((clock + (2.0 if i == 1 else 0.0)) / span))
        if turn != st["turn"][i] and i < len(crates) and st["float"] < 0.5 and alive > 0.2 and (i or st["loose"] > 0.5):
            hit = 1.0 if turn % 2 else -1.0
            st["jets"].append([st["swing"] ^ (i == 2), hit, 0.0, (1.0, 0.75, 0.42)[i], st["swing"], i])
            if i == 0:
                st["jolt"] = 0.0
        st["turn"][i] = turn
    if f.pad["slam"].pressed:
        st["jets"] += [[st["swing"], -1.0, 0.0, 1.0, 0, 0], [st["swing"], 1.0, 0.0, 1.0, 0, 0]]
        st["jolt"] = 0.0

    # --- the bilge water shows the lean: it piles up on the low side before the crate follows
    lean = side * np.cos(np.pi * np.clip((clock / 4 % 1) / 0.55, 0, 1))
    lean = lean * (0.55 + 0.45 * storm) * (1 - 0.7 * st["float"])
    st["tilt"] += (float(lean) - st["tilt"]) * ease(0.35)
    want = -0.80 + 0.95 * st["float"] * (0.55 + 0.45 * min(1, s.calm / 24)) + 0.08 * storm
    st["level"] += (want - st["level"]) * ease(0.3 if s.since < 2 else 1.2)
    slosh = 0.10 * float(np.exp(-st["jolt"] / 0.8)) * np.sin(5 * a - 7 * st["jolt"]) if st["jolt"] < 4 else 0.0
    top = st["level"] + 0.60 * k["lean"] * st["tilt"] * a + slosh + 0.03 * np.sin(3 * b + clock)
    depth = top - y
    n = np.flatnonzero(depth > -0.04)
    depth = depth[n]
    wet = np.clip(depth * 30, 0, 1)
    streak = (np.sin(9 * depth + 1.5 * np.sin(4 * a[n] + clock * 0.8)) > 0.1)
    line = np.clip(1.5 - np.abs(depth - 0.03) / 0.03, 0, 1)
    water = wet * (0.14 + 0.40 * streak * np.exp(-1.6 * np.maximum(depth, 0))) + 0.9 * line
    rgb[n] += c["bilge"] * (water * alive)[:, None]

    # --- spray: thrown up the wall that was hit, breaking into drops as it falls
    keep = []
    for jet in st["jets"][-8:]:
        jet[2] += beats
        way, hit, age, power, _, i = jet
        if age > 2.2:
            continue
        keep.append(jet)
        n = st["walls"][int(way), hit]
        up = 1.0 - y[n] if i == 1 else y[n] + 1.0         # off the deckhead it falls instead
        late = np.maximum(age - 0.22 * st["lag"][n], 0)
        head = 3.3 * power * k["spray"] * (late - 0.52 * late * late)
        tail = head - 0.95 * power / (1 + 1.4 * age)
        jetlit = (up < head) & (up > tail)
        jetlit &= (age < 0.35) | ((up * 5 + 7 * st["lag"][n]) % 1 < 0.95 - 0.35 * age)
        rgb[n] += c["spray"] * (jetlit * np.clip(1.25 - 0.55 * age, 0, 1) * power**0.5 * alive)[:, None]
    st["jets"] = keep
    rgb *= s.light

    # --- the crates last, in a gap of their own. The bass is their weight: each note makes the boards flare.
    st["heat"] = max(h.level, st["heat"] * np.exp(-beats / 0.25), 1.0 if h.note else 0.0)
    show = alive * s.hero_light
    for i, way, deck, at, go in crates[::-1]:
        at, go = float(at), float(go)
        half, tall = HALF[i], (0.62, 0.45, 0.34)[i]
        floor = deck
        if i == 0 and st["float"] > 0.02:                 # afloat: rides the water by one pair of posts
            shore = 1.0 if int(s.calm // 16) % 2 else -1.0
            at = at + (shore * reach - at) * min(1, st["float"] * 1.5)
            floor = max(-1.0, st["level"] + 0.60 * k["lean"] * st["tilt"] * shore - 0.15 + 0.05 * np.sin(clock * 0.8))
        close = np.flatnonzero(np.abs(way - at) < half + 0.1)
        rise = (y[close] - floor) if deck < 0 else (deck - y[close])
        over = np.maximum(np.abs(way[close] - at) - half, np.abs(rise - tall / 2 + 0.02) - tall / 2 - 0.04)
        rgb[close] *= np.clip((over - 0.02) * 14, 0, 1)[:, None]
        n = close[over < 0]
        r, t = (way[n] - at) / half, rise[over < 0] / tall
        rim = (np.abs(r) > 0.80) | (t > 0.86)
        board = ((r + 1) * 2.5 % 1 > 0.22) & ((t * 3) % 1 > 0.2)
        blow = 0.5 * np.exp(-st["jolt"] / 0.3) if i == 0 else 0.0
        glow = np.where(rim, 0.95 + blow, board * (0.25 + 0.65 * st["heat"] + blow))
        tone = c["rust"] if i == 0 else c["amber"] if i == 1 else 0.5 * (c["amber"] + c["spray"])
        rgb[n] += tone * (glow * show)[:, None]
        if go > 0.02 and st["float"] < 0.3:               # sparks where it grinds along the deck
            m = st["decks"][deck]
            behind = (at - way[m]) * -np.sign(slide(clock + (2.0 if i == 1 else 0.0), SPAN[i])[2])
            on = (behind > half + 0.03) & (behind < half + 0.75 * go)
            n, behind = m[on], behind[on]
            spark = (way[n] * 6 + 5 * st["lag"][n]) % 1 < 0.45
            rgb[n] += c["amber"] * (spark * (1 - (behind - half) / 0.8) * 0.8 * show)[:, None]
    f.light("slam", c["spray"], 0.25 + 0.75 * float(np.exp(-st["jolt"])))
