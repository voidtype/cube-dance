"""Mussels in a tank of ditch water. Khaki murk hangs in clots from floor to roof. In one bottom corner a
clump of slate-blue shells gapes on each snare, shows a sliver of coral, sucks and shuts, and every sip
leaves a wider ball of clear black water until the mud is one rag in the far top corner.
The drop is the last gulp. All of it goes, and a pike has been hanging there the whole time: pale gold,
three edges long, corner to corner and dead still. Only the bass moves on it, as light along its flank
and in its jaws. Then it strikes: gone in half a beat, and hanging still again along other edges.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Made It Clear", "artist": "Klinical", "bpm": 140, "seconds": 195}
SWATCHES = {"mud": "#85732c", "silt": "#c8b860", "slate": "#3f6ea8", "coral": "#ff6a3c", "pike": "#ffc658", "fin": "#d8701a"}
KNOBS = {"murk": Knob(1.0, 0.2, 1.4), "pike": Knob(1.0, 0.3, 1.4)}
HOME = 1  # the mussels' corner
LIES = ((0, 4, 5, 7), (4, 6, 7, 3), (2, 6, 7, 5), (5, 7, 6, 2))  # tail to snout
FACING = ((4, 5, 7), (2, 3, 7))


def _fish(cube, stops):
    """A pike on its walk of edges: metres from the tail, its forked tail, and its two jaws."""
    u = np.full(cube.n, -99.0, np.float32)
    for i, (a, b) in enumerate(zip(stops, stops[1:])):
        idx, along = cube.route(a, b)
        u[idx] = np.where(u[idx] < -9, i + along, u[idx])
    legs = len(stops) - 1

    def arms(corner, but):
        out = []
        for bit in (4, 2, 1):
            if corner ^ bit != but:
                idx, along = cube.route(corner, corner ^ bit)
                one = np.full(cube.n, 9.0, np.float32)
                one[idx] = along
                out.append(one)
        return out
    tail = np.minimum(*arms(stops[0], stops[1]))
    jaws = np.minimum(*arms(stops[-1], stops[-2]))
    return u, tail, jaws, legs


def _add(rgb, colour, light):
    """Add a colour only where there's light, which is most often not many places."""
    lit = np.flatnonzero(light)
    rgb[lit] += np.multiply.outer(np.asarray(light)[lit].astype(np.float32), np.asarray(colour, np.float32))


def setup(cube):
    p, rng = cube.xyz, cube.rng
    # Clots: a few long waves crossed, evened out so a share of the frame can be asked for
    clot = np.zeros((3, cube.n), np.float32)
    for one in clot:
        for _ in range(5):
            way = rng.normal(size=3)
            one += np.sin(p @ (way / np.linalg.norm(way) * rng.uniform(2.0, 5.5)) + rng.uniform(0, 6.28))
        one[:] = np.argsort(np.argsort(one)) / cube.n
    home = cube.corner_xyz[HOME]
    shells = np.full(cube.n, 9.0, np.float32)
    for bit in (4, 2, 1):
        idx, along = cube.route(HOME, HOME ^ bit)
        shells[idx] = np.minimum(shells[idx], along * 2.6)
    return {"hero": Hero("bass"), "score": Score(), "at": Place(cube), "clot": clot,
            "far": np.linalg.norm(p - home, axis=1).astype(np.float32), "shells": shells,
            "fish": [_fish(cube, s) for s in LIES], "pair": [_fish(cube, s) for s in FACING],
            "clear": 0.6, "sip": 9.0, "from": 0.6, "drift": 0.0, "lie": 0, "was": 0, "dart": 9.0, "turn": 0, "stir": 0.0}


def _pike(rgb, c, fish, shift, h, level, bite, lane):
    """Draw it moved along by ``shift`` edges. Its bars never move by themselves."""
    u, tail, jaws, legs = fish
    at = u - shift
    body = (at > 0.0) * (at < legs) * (u > -9)
    # Slim at the tail and the snout: fewer of the strips there
    girth = np.clip(np.minimum(0.35 + at * 1.3, 0.45 + (legs - at) * 1.6), 0, 1)
    body = body * (lane < girth)
    bars = (at * 6.5 + 0.35 * (lane > 0.5)) % 1.0 < 0.62
    spot = legs * (0.12 + 0.80 * h.pitch)  # how open the bass sounds is how far up the flank it shines
    shine = np.clip(1.5 - np.abs(at - spot) * 1.7, 0, 1) * h.level
    glow = body * (np.where(bars, 0.50, 0.10) + shine * np.where(bars, 0.75, 0.25))
    eye = np.abs(at - (legs - 0.27)) < 0.055
    socket = np.abs(at - (legs - 0.27)) < 0.12
    _add(rgb, c["pike"], (glow * (1 - socket) * level))
    _add(rgb, (0.4 + 0.6 * c["pike"]), ((eye * body * level) * 1.2))
    if abs(shift) < 0.05:
        fork = (tail < 0.24) * (tail > 0.03)
        gape = 0.13 + 0.26 * bite
        jaw = jaws < gape
        teeth = (jaws * 26 % 1.0 < 0.5) * jaw
        _add(rgb, c["fin"], (fork * 0.85 * level))
        _add(rgb, c["pike"], ((jaw * 0.35 + teeth * 0.75) * level))


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(clear=0.6, stir=0.0, sip=9.0, dart=9.0, turn=0)
    # The growl alone, with no sub under it, still counts as the drop while the deck says so
    chorus = bool(f.track and f.track.phrase and f.track.phrase.kind == "chorus" and f.energy > 0.3)
    out = s.drops > 0 and (s.since < 16 or s.storm > 0.3 or s.drive > 0.7 or chorus)
    st["sip"] += beats
    st["dart"] += beats
    st["drift"] += beats * 0.05

    # --- a sip on every halftime snare -----------------------------------------------------
    if s.drop:
        st.update(sip=0.0, lie=0, was=0, dart=9.0, turn=0)
        st["from"] = max(3.0, st["clear"])
    elif ear.snap and st["sip"] > 1.7:
        st["sip"], st["from"] = 0.0, st["clear"]
        if not out:
            st["clear"] = min(3.9, st["clear"] + 0.12 + 0.11 * (4.4 - st["clear"]))
    if out:
        st["clear"] = 6.0
        st["stir"] = 10.0
    elif st["stir"] > 0:  # stirred up again after a drop, and it has to start over
        st["stir"] -= beats
        st["clear"] += (0.7 - st["clear"]) * (1 - np.exp(-beats / 2.5))
        st["from"] = st["clear"]
    if s.togo < 6 and not out:
        st["clear"] = max(st["clear"], 3.9 - 0.12 * s.togo)
    sip = st["sip"]
    scene = ((0, 1, 2, 3) if s.drops < 2 else (3, 1, 2, 0))[s.scene % 4] if out else -1

    # --- the murk ------------------------------------------------------------------------
    murk = 0.0
    if not out or scene == 2:
        d = st["drift"]
        mix = 0.5 + 0.5 * np.sin(d)
        clot = st["clot"][0] * (1 - mix) + st["clot"][1] * mix + 0.25 * (st["clot"][2] - 0.5) * np.sin(1.7 * d)
        thick = np.clip((clot - (0.60 if out else 0.56)) * 14, 0, 1)
        thin = np.clip((clot - 0.32) * 6, 0, 1)
        murk = 0.40 * thick + 0.07 * thin
        if not out:  # the water it has cleaned, with a hard edge
            grow = min(1.0, sip / 0.8)
            edge = st["from"] + (st["clear"] - st["from"]) * grow
            murk = murk * np.clip((st["far"] - edge) * 14, 0, 1)
            rim = np.clip(1 - np.abs(st["far"] - edge - 0.07) / 0.07, 0, 1) * np.exp(-sip / 1.2)
            _add(rgb, c["silt"], (rim * 0.6 * alive))
        murk = murk * k["murk"] * (0.8 + 0.4 * h.level) * alive
        _add(rgb, c["mud"], murk)
    if sip < 0.75:  # what's being sucked in: hard shells of silt closing on the mussels
        x = sip / 0.75
        size = min(st["from"], 3.6)
        for lag in (0.0, 0.35, 0.70):
            r = size * (1 - x ** 1.5) - lag
            if r > 0.3:
                _add(rgb, c["silt"], ((np.abs(st["far"] - r) < 0.07) * (0.7 - 0.5 * lag) * alive))
    rgb *= s.light

    # --- the mussels ------------------------------------------------------------------------
    gape = max(0.0, 1 - ((sip - 0.28) / 0.42) ** 2) if sip < 0.75 else 0.0
    if s.drop or out and s.since < 1:
        gape = min(1.0, 1.4 * max(gape, 1 - s.since))
    a = st["shells"]
    middle = 0.44
    gap = 0.015 + 0.11 * gape
    away = np.abs(a - middle)
    shell = (away > gap) * (away < 0.23 + gap)
    ridges = 0.55 + 0.45 * ((a * 17) % 1.0 < 0.6)
    quiet = 0.55 if out else 1.0
    rgb *= (1 - 0.95 * (a < 0.78))[:, None]
    _add(rgb, c["slate"], (shell * ridges * (0.85 + 0.4 * gape + 0.25 * ear.thump) * quiet * alive * s.hero_light))
    _add(rgb, c["coral"], ((away < gap - 0.01) * gape * 1.1 * alive * s.hero_light))

    # --- the pike ---------------------------------------------------------------------------
    if not out:
        return
    bite = h.level * (0.35 + 0.65 * h.pitch)
    level = k["pike"] * alive
    if scene in (0, 1, 2):
        every = 32 if scene == 0 else 8 if scene == 1 else 16
        turn = int((s.since % 128) // every) + 100 * scene
        if turn != st["turn"]:
            st["turn"] = turn
            if s.since > 6:
                st["was"], st["lie"], st["dart"] = st["lie"], (st["lie"] + 1) % 4, 0.0
        x = min(1.0, st["dart"] / 0.5)
        fish = st["fish"][st["lie"]]
        if scene == 2:  # the mud is back, and the pike is the hole in it
            u, tail, jaws, legs = fish
            gone = (u > -9) | (tail < 0.24) | (jaws < 0.14 + 0.25 * bite)
            rgb *= (1 - gone * (a >= 0.78))[:, None]
            outline = ((u * 6.5) % 1.0 < 0.10) * (u > -9) * h.level
            eye = np.abs(u - (legs - 0.27)) < 0.055
            teeth = (jaws < 0.14 + 0.25 * bite) * (jaws * 26 % 1.0 < 0.5)
            _add(rgb, c["pike"], ((outline * 0.8 + eye * 1.0 + teeth * 0.9) * level))
        else:
            if x < 1:
                _pike(rgb, c, st["fish"][st["was"]], 3 * x * x + 0.06, h, level * 0.8, 0, g.lane)
            _pike(rgb, c, fish, 3 * (x - 1) if x < 1 else 0.0, h, level, max(bite, 1 - st["dart"]), g.lane)
    else:  # two of them, snout to snout, snapping by turns
        first = ear.beats % 4 < 2
        for i, fish in enumerate(st["pair"]):
            mine = (i == 0) == first
            _pike(rgb, c, fish, 0.0, h, level * (1.0 if mine else 0.55), bite if mine else 0.0, g.lane)
