"""A chameleon on a twig. Its long body clings to the frame, and takes the colour of whatever block parks beside it:
scale by scale, never evenly, the tail last. Two cone eyes swivel on their own and jump to a new place with each
sung note, two round green-gold patches of light far from the body.

The drop fires the tongue: a pink line shoots along three edges to the far corner, sticks to the block waiting there and
hauls it back into the mouth. The block goes down the body as a lump, and the skin turns that colour. Later it walks on
and has several blocks to pick from. When the weight comes back late in the song two tongues strike at once from opposite
corners, and it can't decide any more: it stretches over four edges and wears every colour, and strikes again every
eight bars.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Chameleon", "artist": "PNAU", "bpm": 120, "seconds": 198}
SWATCHES = {"leaf": "#18c81e", "orange": "#ff6a00", "violet": "#7a18ff", "sea": "#00c8c0", "lemon": "#ffe000",
            "red": "#ff1420", "tongue": "#ff3f9e", "eye": "#d8ff70"}
SKINS = ("leaf", "orange", "violet", "sea", "lemon", "red")
WALK = (5, 7, 3, 1, 0, 2, 6, 4)  # corners in the order it climbs them
LONG, HUNTING, FEAST = 1.25, 2.4, 4.3  # body, in edges


def setup(cube):
    at = Place(cube)
    path = np.full(cube.n, 99.0, np.float32)
    for i in range(8):
        idx, along = cube.route(WALK[i], WALK[(i + 1) % 8])
        path[idx] = i + along
    # Scales: rough patches a hand wide, each with its own slowness
    cell = np.floor((cube.xyz + 5) / 0.19).astype(int)
    slow = np.modf(np.abs(np.sin(cell @ np.array([12.99, 78.23, 37.72]))) * 43758.5)[0]
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "xyz": cube.xyz.astype(np.float32),
            "corner": np.asarray(cube.corner_xyz, np.float32), "path": path, "slow": slow.astype(np.float32),
            "grain": at.grain, "head": 1.0, "goal": 1.0, "skin": 0, "old": 5, "turn": 99.0, "eyes": np.array([[1.3, 0.2, -1.3], [-1.3, 0.4, 1.3]]),
            "look": np.array([[1.3, 0.2, -1.3], [-1.3, 0.4, 1.3]]), "which": 0, "shot": 99.0, "eaten": True, "legs": [], "reach": 1.0,
            "block": None, "next": 1, "count": 0, "scene": 0, "nod": 0.0,
            "legs2": [], "twin": False, "long": LONG, "low": 0.0, "deep": 0.0, "full": 0.3, "hush": 0.0, "struck": 999.0,
            "phrase": None, "backs": 0, "feast": False}


def spot(st, away):
    """Where along the tongue's way: metres of the cube for a distance in edges."""
    begin, way = st["start"], st["way"]
    first = st["first"]
    if away <= first or first < 1e-6 and away <= 0:
        return begin + (way[0] - begin) * (away / max(first, 1e-6))
    leg = min(int(away - first), 2)
    return way[leg] + (way[leg + 1] - way[leg]) * min(away - first - leg, 1.0)


def aim(f, st, turn):
    """Lay the tongue's way: from the head to the next corner, then to the corner furthest from it."""
    head = st["head"]
    i = int(np.ceil(head - 1e-3)) % 8
    st["first"] = float(np.ceil(head - 1e-3) - head)
    behind = WALK[(i - 1) % 8]
    corner = WALK[i]
    axes = [4, 2, 1]
    axes.remove(corner ^ behind)
    axes = axes[::-1] if turn % 2 else axes
    axes.insert(1, corner ^ behind)  # never straight back over itself
    st["way"], st["legs"], st["legs2"] = [st["corner"][corner]], [], []
    j = (i - 1) % 8
    st["start"] = st["corner"][behind] + (st["corner"][corner] - st["corner"][behind]) * (1 - st["first"])
    idx, along = f.cube.route(behind, corner)
    st["legs"].append((idx, along - (1 - st["first"])))
    idx, along = f.cube.route(behind ^ 7, corner ^ 7)  # and the other one's, from the opposite corner
    st["legs2"].append((idx, along - (1 - st["first"])))
    for n, axis in enumerate(axes):
        idx, along = f.cube.route(corner, corner ^ axis)
        st["legs"].append((idx, st["first"] + n + along))
        idx, along = f.cube.route(corner ^ 7, corner ^ 7 ^ axis)
        st["legs2"].append((idx, st["first"] + n + along))
        corner ^= axis
        st["way"].append(st["corner"][corner])
    st["reach"] = st["first"] + 3


def weight(f, st, beats):
    """True when the full weight comes in after a long lean stretch, and every eight bars while it lasts."""
    wave, low = f.audio.wave, 0.0
    if wave is not None and len(wave) >= 64:
        total = np.cumsum(np.asarray(wave).mean(axis=1, dtype=np.float64))
        low = float(np.sqrt(np.square((total[20:] - total[:-20]) / 20).mean()))
    st["low"] += (low - st["low"]) * (1 - np.exp(-beats / 0.15))
    st["deep"] += (low - st["deep"]) * (1 - np.exp(-beats / 3))
    st["full"] = max(st["deep"], st["full"] * np.exp(-beats / 900), 0.3)
    st["struck"] += beats
    back = False
    if st["low"] < 0.35 * st["full"]:
        st["hush"] += beats
    elif st["low"] > 0.6 * st["full"]:
        back, st["hush"] = st["hush"] > 6, 0.0
    heavy = back or st["deep"] > 0.5 * st["full"]
    st["backs"] += back
    phrase = f.track.phrase.time if f.track and f.track.phrase else None
    turn = phrase != st["phrase"] and st["struck"] > 28 or 32 <= st["struck"] < 40
    st["phrase"] = phrase
    strike = back or heavy and turn
    if strike:
        st["struck"] = 0.0
    return heavy, strike


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(shot=99.0, eaten=True, block=None, turn=99.0, low=0.0, deep=0.0, hush=0.0, struck=999.0, feast=False)
    heavy, strike = weight(f, st, beats)
    st["backs"] += s.drop
    late = bool(f.track and f.track.elapsed and f.track.duration and f.track.elapsed > 0.6 * f.track.duration)
    st["feast"] = heavy and (st["feast"] or strike) and (st["backs"] >= 2 or late)
    feast = st["feast"]
    hunt = heavy or s.drops > 0 and (s.since < 32 or s.drive > 0.6) or s.drops == 0 and s.drive > 0.6 and s.opened >= 40
    scene = s.scene % 4
    st["turn"] += beats
    st["shot"] += beats

    def become(skin):
        st["old"], st["skin"], st["turn"] = st["skin"], skin, 0.0

    # --- walking: a step, a rock back, a step ----------------------------------------
    if s.scene != st["scene"]:
        st["scene"] = s.scene
        st["goal"] += 1.0
    if st["shot"] > 3:
        st["head"] += (st["goal"] - st["head"]) * (1 - np.exp(-beats / 5))
        if st["goal"] - st["head"] < 0.02:
            st["head"] = st["goal"] = float(round(st["goal"]) % 8)
    st["nod"] += (0.05 * (ear.beats % 2) - st["nod"]) * (1 - np.exp(-beats / 0.12))

    # --- blocks turn up beside it, or at the end of its reach -------------------------------
    if ear.beat and alive > 0.1:
        n = st["count"] = st["count"] + 1
        if hunt:
            if st["shot"] < 4 and st["twin"]:
                pass
            elif (n % 4 == 0 or s.drop) and st["block"] is not None and st["shot"] > 3:
                st["shot"], st["eaten"], st["twin"] = 0.0, False, False
            elif n % 4 == 2 and st["shot"] > 1.9:
                aim(f, st, n // 4)
                st["block"], st["next"] = st["way"][-1], (st["next"] + 1) % 6
        elif n % 8 == 1:
            i = int(np.floor(st["head"] - 0.01)) % 8
            a, b = WALK[i], WALK[(i + 1) % 8]
            other = [axis for axis in (4, 2, 1) if axis != a ^ b][n // 8 % 2]  # the edge next door
            st["block"] = (st["corner"][a ^ other] + st["corner"][b ^ other]) / 2
            st["next"] = (st["next"] + 1) % 6
        elif n % 8 == 3 and st["block"] is not None:
            become(st["next"])
    if s.drop or strike:
        st["twin"] = feast
        aim(f, st, 0)
        st["block"], st["next"] = st["way"][-1], (st["next"] + 1) % 6
        st["shot"], st["eaten"] = 0.0, False

    out = 0.0
    fast, hold, home = (0.2, 2.0, 3.6) if st["twin"] else (0.4, 0.8, 2.0)
    if st["shot"] < home + 0.2 and st["legs"]:
        age = st["shot"]
        out = st["reach"] * min(1.0, age / fast) ** 0.7 if age < hold else st["reach"] * (1 - np.clip((age - hold) / (home - hold), 0, 1) ** 1.6)
        if age > hold:
            st["block"] = spot(st, out)
        if age > home and not st["eaten"]:
            st["eaten"], st["block"] = True, None
            become(st["next"])

    # --- the body ----------------------------------------------------------------------------
    back = (st["head"] + st["nod"] - st["path"]) % 8  # edges behind the nose
    size = FEAST if feast else HUNTING if hunt else LONG
    st["long"] += (size - st["long"]) * (1 - np.exp(-beats / (0.3 if size > st["long"] else 6)))
    long = st["long"]
    on = (back < long) & (st["path"] < 50)
    b = back[on]
    late = 0.4 + 2.6 * b * LONG / long + 1.6 * st["slow"][on]  # beats until this scale turns
    new = st["turn"] > late
    palette = np.array([c[k] for k in SKINS])
    skin = np.where(new[:, None], palette[st["skin"]], palette[st["old"]])
    if feast or hunt and scene == 3:
        skin = palette[(st["slow"][on] * 6 + s.ear.beats // 2).astype(int) % 6]
    turning = np.exp(-np.square((st["turn"] - late) / 0.3))
    scales = 0.30 + 0.7 * (st["slow"][on] * 7 % 1.0 > 0.38)
    tail = np.clip((long - b) * 2.2, 0.25, 1)
    ribs = np.where((b > 0.28) & (b < 0.85), 0.55 + 0.45 * (b * 14 % 1.0 < 0.55), 1.0)
    glow = ((0.60 if feast else 0.45 if hunt else 0.30) + 0.45 * h.level + 0.20 * ear.thump) * alive
    lump = np.exp(-np.square((b - 0.55 * st["turn"]) / 0.09)) * (st["turn"] < 3) * hunt
    body = skin * (scales * tail * ribs * glow + turning * 0.6 + lump * 1.1)[:, None]
    rgb[on] = body

    # --- the eyes: two cones from the head, each with a mind of its own -----------------------
    if h.note:
        st["which"] ^= 1
        for _ in range(4):  # somewhere on the frame that isn't its own skin
            pick = int(f.cube.rng.integers(f.cube.n))
            if not on[pick]:
                break
        st["look"][st["which"]] = st["xyz"][pick]
    st["eyes"] += (st["look"] - st["eyes"]) * (1 - np.exp(-beats / 0.12))
    i = int(np.floor(st["head"] - 0.01)) % 8
    a, z = st["corner"][WALK[i]], st["corner"][WALK[(i + 1) % 8]]
    face = a + (z - a) * ((st["head"] - 0.01) % 1.0)
    for k in range(2):
        line = (st["eyes"][k] - face).astype(np.float32)
        line /= np.sqrt(line @ line) + 1e-6
        sight = st["xyz"] - (face * 0.96).astype(np.float32)
        far = sight @ line
        wide = np.sqrt(np.maximum((sight * sight).sum(axis=1) - far * far, 0))
        beam = (far > 0.6) & (wide < 0.15 * far) & (wide > 0.04 * far) & ~on  # a cone with a dark pupil
        rgb[beam] += c["eye"] * alive * (0.35 + 0.8 * h.level * (k == st["which"]))

    # --- the block -------------------------------------------------------------------------------
    if st["block"] is not None:
        off = np.abs(st["xyz"] - st["block"]).max(axis=1)
        size = 0.36 if hunt else 0.40
        solid, rim = off < size, (off < size) & (off > size - 0.06)
        tone = palette[st["next"]]
        rgb[solid] = tone * (0.55 + 0.35 * ear.thump) * alive
        rgb[rim] = (tone * 0.6 + 0.4) * alive
    if hunt and scene in (1, 2):  # more to choose from, parked round the frame
        for k in range(3):
            there = st["corner"][WALK[(int(st["goal"]) + 2 + 2 * k) % 8]]
            solid = np.abs(st["xyz"] - there).max(axis=1) < 0.24
            rgb[solid] = palette[(st["next"] + 1 + k) % 6] * (0.6 if (ear.beats + k) % 3 == 0 else 0.22) * alive
    rgb *= s.light

    # --- the tongue ----------------------------------------------------------------------------------
    if out > 0.02:
        for idx, along in st["legs"] + (st["legs2"] if st["twin"] else []):
            wet = (along >= 0) & (along < out)
            tip = wet & (along > out - 0.10)
            shine = 0.85 + 0.35 * np.sin(30 * along - 9 * st["shot"])
            rgb[idx[wet]] = c["tongue"] * shine[wet][:, None]
            rgb[idx[tip]] = (1.0, 0.75, 0.88)
