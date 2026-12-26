"""A fleet at anchor. Three short pewter dashes ride on every edge of the cube, all pointing the same way, and
with each turn of the tide they swing together, so whole sides of the cube draw out into dashes while the rest
close up to dots. One longer mustard dash points wherever it likes and turns on each note. At the drop it slips
its chain and sails along the frame, and the ships it passes spin in its wash. After the second drop the fleet
stops minding the tide: every bow turns to follow the mustard one, and those it has passed take its colour.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Independent", "artist": "Halogenix", "bpm": 172, "seconds": 314}
SWATCHES = {"pewter": "#4c6c8a", "bow": "#a9c6da", "mustard": "#ffa800", "wash": "#38b8a8"}
TIDES = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0], [-1, 0, 0], [0, 0, -1], [0, -1, 0]], float)
SHIPS = 36
MOORED = (5, 7)  # the near post, where the odd one out lies in the intro


def setup(cube):
    lights, ship, along, across = [], [], [], []
    axis, centre = np.zeros(SHIPS, int), np.zeros((SHIPS, 3))
    for e, path in enumerate(cube.paths):
        xyz = cube.xyz[path]
        k = int(np.ptp(xyz, axis=0).argmax())
        mid = xyz.mean(axis=0)
        third = np.clip(((xyz[:, k] + 0.94) / 0.6267).astype(int), 0, 2)
        for j in range(3):
            axis[e * 3 + j] = k
            centre[e * 3 + j] = np.where(np.arange(3) == k, (j - 1) * 0.6267, mid)
        off = xyz - mid
        off[:, k] = 0
        lights.append(path)
        ship.append(e * 3 + third)
        along.append(xyz[:, k] - (third - 1) * 0.6267)
        across.append(off)
    return {"hero": Hero("stab", 250, 1500), "score": Score(), "rng": cube.rng,
            "lights": np.concatenate(lights), "ship": np.concatenate(ship),
            "along": np.concatenate(along).astype(np.float32), "across": np.concatenate(across).astype(np.float32),
            "axis": axis, "centre": centre, "way": np.tile(TIDES[0], (SHIPS, 1)), "spin": np.zeros(SHIPS),
            "about": np.tile([0.0, 1.0, 0.0], (SHIPS, 1)), "tint": np.zeros(SHIPS), "tide": 0, "turned": 99.0, "due": 0.0,
            "leg": MOORED, "last": MOORED, "at": 0.5, "loose": False, "face": 1.0, "aim": 1.0, "flare": 0.0,
            "here": np.zeros(SHIPS), "order": cube.rng.permutation(SHIPS), "scene": 0, "nth": 0, "place": 0.0, "deep": 0.0}


def render(f, rgb):
    st, c, cube, rng = f.state, f.colour, f.cube, f.state["rng"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, min(f.dt / s.span, 0.5)
    place = getattr(f.track, "elapsed", None) or 0.0
    if f.discontinuity:
        st["spin"][:], st["tint"][:] = 0, 0
        st.update(leg=MOORED, last=MOORED, at=0.5, loose=False, turned=99.0, due=0.0)
        if place < st["place"]:
            st["nth"] = 0
    st["place"] = place
    alive = min(1.0, 3 * f.energy)
    way, centre = st["way"], st["centre"]
    st["turned"] += beats
    st["due"] += beats

    if s.drop:
        st["nth"] += 1
        st["loose"], st["scene"], st["due"] = True, 0, 0.0
        st["spin"][:] = rng.choice([-1.0, 1.0], SHIPS) * 3.2
        st["about"][:] = np.roll(np.eye(3)[st["axis"]], 1, axis=1)
        st["tint"][:] = 0
        st["flare"] = 1.0
    storm = s.storm > 0.5 and st["nth"] > 0
    still = s.calm > 6 and not storm
    follow = storm and st["nth"] >= 2
    if storm and s.scene != st["scene"]:
        st["scene"] = s.scene
        st["tint"][:] = 0
    if not storm and st["loose"] and s.since > 16:
        st["loose"] = False  # it drops anchor wherever it has got to

    # The tide turns on a beat, and the turn runs through the fleet from one side to the other
    if ear.beat and st["due"] > (7.5 if storm else 15.5) or still and st["due"] > 24:
        st["tide"] = (st["tide"] + 1) % len(TIDES)
        st["turned"] = st["due"] = 0.0

    # The odd one out
    if h.note:
        st["flare"] = 1.0
        if not st["loose"]:
            st["aim"] = float(rng.choice([k for k in (1.0, -1.0, 0.15) if k != st["aim"]]))
    st["flare"] *= np.exp(-beats / 1.2)
    if st["loose"]:
        st["aim"] = 1.0
        st["at"] += beats * (0.24 + 0.22 * ear.thump + 0.10 * h.level)
        if st["at"] >= 1:
            a, b = st["leg"]
            ways = [b ^ k for k in (1, 2, 4) if b ^ k != a]
            st["last"], st["leg"], st["at"] = (a, b), (b, ways[int(rng.integers(2))]), st["at"] - 1
    st["face"] += (st["aim"] - st["face"]) * (1 - np.exp(-beats / 0.5))
    a, b = cube.corner_xyz[st["leg"][0]] * 0.9, cube.corner_xyz[st["leg"][1]] * 0.9
    boat = a + (b - a) * st["at"]
    gap = boat - centre
    far = np.sqrt((gap * gap).sum(axis=1)) + 1e-6

    # Its wash
    if st["loose"]:
        hit = (far < 0.62) & (np.abs(st["spin"]) < 0.8)
        if hit.any():
            st["spin"][hit] = rng.choice([-1.0, 1.0], int(hit.sum())) * 3.4
            st["about"][hit] = np.roll(np.eye(3)[st["axis"][hit]], int(rng.integers(1, 3)), axis=1)
            if follow:
                st["tint"][hit] = 1.0
    st["spin"] *= np.exp(-beats / 2.6)

    # Every ship swings to where the tide, or the leader, says
    goal = gap / far[:, None] if follow else TIDES[st["tide"]][None]
    reached = 1.0 if follow else (centre @ TIDES[st["tide"]] + 1.3) / 2.6 * 1.6 < st["turned"]
    pull = (1 - np.exp(-beats / (0.6 if storm else 1.3))) * reached * (np.abs(st["spin"]) < 1.0)
    way += (goal - way) * np.reshape(pull, (-1, 1))
    turn = (st["spin"] * beats)[:, None]
    way += np.cross(st["about"], way) * np.sin(turn) - way * (1 - np.cos(turn))
    way /= np.sqrt((way * way).sum(axis=1, keepdims=True)) + 1e-6

    st["deep"] += (float(still) - st["deep"]) * (1 - np.exp(-beats / 2))
    ship = st["ship"]
    lead = way[np.arange(SHIPS), st["axis"]]  # how far each one points along its own edge
    half = (0.045 + 0.20 * np.abs(lead) * (1 + 0.18 * ear.thump)) * (1 - 0.45 * st["deep"])
    slant = np.einsum("ij,ij->i", st["across"], np.take(way.astype(np.float32), ship, axis=0))  # side on, a dash leans across the truss
    x = st["along"] - 0.9 * slant * lead.astype(np.float32)[ship]
    on = np.flatnonzero(np.abs(x) < half.astype(np.float32)[ship])
    who, i = ship[on], st["lights"][on]
    base = alive * ((0.75 + 0.25 * ear.thump) if storm else 0.30 + 0.10 * ear.thump) * (1 - 0.5 * st["deep"])
    churn = np.clip(np.abs(st["spin"]) / 2.5, 0, 1)[:, None]
    tint = st["tint"][:, None]
    hull = c["pewter"] * (1 - churn) + c["wash"] * churn
    # They drop anchor a few at a time as the tune gets going, and seen end on they're faint
    crew = SHIPS if storm or st["nth"] else 12 + s.opened // 5
    st["here"] += ((st["order"] < crew) - st["here"]) * (1 - np.exp(-beats / (0.1 if storm else 2)))
    hull = (hull * (1 - tint) + c["mustard"] * 0.8 * tint) * base * (st["here"] * (0.22 + 0.78 * np.abs(lead)))[:, None]
    front = hull * 0.5 + (c["bow"] * (1 - tint) + c["mustard"] * tint) * base * 0.8 * (st["here"] * np.abs(lead))[:, None]
    hull, front = hull.astype(np.float32), front.astype(np.float32)
    bow = x[on] * np.sign(lead)[who] > (half - 0.09)[who]
    rgb[i] = np.where(bow[:, None], front[who], hull[who])
    rgb *= s.light

    # The mustard one lies clear of the rest, in a gap of dark water, longer and brighter than any of them
    glow = float(alive * s.hero_light * (0.62 + 0.38 * max(st["flare"], h.level * 0.8)))
    long = float((0.17 if st["loose"] else 0.13) * abs(st["face"]) + 0.025)
    for behind, leg, shift in ((True, st["last"], st["at"] + 1), (False, st["leg"], st["at"])):
        if behind and (not st["loose"] or st["at"] > 0.4):
            continue
        idx, way_along = cube.route(*leg)
        d = way_along - shift
        rgb[idx[np.abs(d) < long + 0.09]] = 0
        rgb[idx[np.abs(d) < long]] = c["mustard"] * glow
        nose = np.abs(d) < long
        nose &= d * np.sign(st["face"]) > long - 0.035
        rgb[idx[nose]] = (c["mustard"] * 0.55 + 0.45) * glow
    np.clip(rgb, 0, 1, out=rgb)
