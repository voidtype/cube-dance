"""The rut: two stags, all antler, and one of them has to leave.

Tall bone antlers stand on opposite sides of the cube, blunt tines climbing the posts and reaching
in along the top. Every cowbell note is a hoof that stamps a red block into the floor, its place
set by the pitch, and hot pink breath steams off the posts. In the verses the two walk side by
side, front to back and round again, pretending not to care. The drop is the clash: tines mesh on
the top edges, and the lock twists as they shove, one way at the front and the other at the back,
sparking on each kick. When the beat goes, one backs down its post into black and the winner
stands alone. The next clash is fought along the other side of the cube.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "Phonk Amoroso", "artist": "Calabasa", "bpm": 126.0, "seconds": 418}
SWATCHES = {"bone": "#ffb04a", "horn": "#7452ff", "breath": "#ff1488", "hoof": "#ff1205", "spark": "#ffffff"}
KNOBS = {"antlers": Knob(1.0, 0.3, 1.3), "breath": Knob(1.0, 0, 1.5)}
PADS = {"clash": Pad("fire", "spark")}
TAU = 2 * np.pi
TINES = 1.9                                                     # tines in a metre


def _ground(cube, along, across, y, grain):
    """The frame as the two of them see it when they face each other along one axis."""
    top = np.flatnonzero((y > .98) & (np.abs(across) > .98))      # the two edges they lock on
    crown = np.flatnonzero((y > .98) & (np.abs(along) > .98))     # the edges over their heads
    post = np.flatnonzero((np.abs(along) > .98) & (np.abs(across) > .98) & (y <= .98))
    floor = np.flatnonzero(y < -.98)
    return {"top": top, "tp": along[top], "tq": across[top], "spine": y[top] > 1.2,
            "crown": crown, "cp": along[crown], "cq": across[crown],
            "post": post, "pp": along[post], "pq": across[post], "py": y[post], "pg": grain[post],
            "outer": np.abs(along[post]) > 1.22,
            "floor": floor, "angle": np.arctan2(across[floor], along[floor])}


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    grain = Place(cube).grain
    return {"hero": Hero("lead", 500, 1800), "score": Score(),
            "ground": [_ground(cube, x, z, y, grain), _ground(cube, z, x, y, grain)],
            "clock": 0.0, "here": np.array([0.0, 0.0]), "hooves": [], "turn": 0, "puffs": [], "shove": 0.0,
            "hit": 99.0, "axis": 0, "lock": 0.0, "snort": 0, "worn": np.zeros(cube.n, np.float32)}


def render(f, rgb):
    s, c, k, dt = f.state, f.colour, f.knob, f.dt
    h = s["hero"]
    sc = s["score"].follow(f, h)
    ear, beats = sc.ear, dt / sc.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        s["hooves"].clear(), s["puffs"].clear()
        s.update(clock=0.0, hit=99.0, lock=0.0, axis=0)
        s["here"][:] = 0
        s["worn"][:] = 0
    s["clock"] += beats * (alive > .2)
    clash = sc.drop or f.pad["clash"].pressed
    s["hit"] = 0.0 if clash else min(99.0, s["hit"] + beats)
    hit = s["hit"]
    fight = hit < 99 and (sc.calm < 3 or hit < 16) and sc.drops + (hit < 32) > 0
    act = sc.scene % 3
    if clash:
        s["axis"] = (max(sc.drops, 1) - 1) % 2
    elif fight and ear.beat and ear.beats % 32 == 0 and hit > 20:
        s["axis"] = (max(sc.drops, 1) - 1 + (act == 2)) % 2      # they've turned each other round
    g = s["ground"][s["axis"]]
    sides = (-1, 1)
    coat = (c["bone"], c["horn"])
    winner = max(sc.drops, 1) % 2                                # who's still standing afterwards

    # who is here: one alone at first, both for the walk, and only the winner after a fight
    both = fight or (sc.togo < 30 if sc.drops else s["clock"] > 32)
    for i in (0, 1):
        to = 1.0 if both or i == winner else 0.0
        slow = .2 if fight else 5 if to else 2.5
        s["here"][i] += (to - s["here"][i]) * (1 - np.exp(-beats / slow))
    # how far they lean in: locked, or backing off for another charge
    if fight and act == 1:
        q = ear.beats % 8
        want = 1.0 if q < 4 else .15
    else:
        want = float(fight)
    was = s["lock"]
    s["lock"] += (want - was) * (1 - np.exp(-beats / (.12 if want > was else .9)))
    lock = s["lock"]
    s["shove"] = 1.0 if ear.beat else s["shove"] * np.exp(-beats / .35)
    twist = .62 * np.sin(s["clock"] * TAU / 16) + .10 * s["shove"] * np.sign(np.sin(s["clock"] * TAU / 4))

    # --- the walk: both at the same place, to the back and round to the front again
    stroll = 1.2 * np.clip(1.7 * np.cos(s["clock"] * TAU / 32), -1, 1)
    grow = .72 + .28 * np.clip(s["clock"] / 96, 0, 1)
    lit = k["antlers"] * alive * sc.light

    tp, tq = g["tp"], g["tq"]
    meet = np.sign(tq) * twist
    for i, side in enumerate(sides):
        here = s["here"][i]
        if here < .02:
            continue
        # up the post, as tall as it's present, with blunt tines
        climb = (g["py"] + .75) * TINES
        tines = (climb % 1) < .56
        tall = np.clip((-.75 + 2.1 * here * (grow if not fight else 1) - g["py"]) / .04, 0, 1) * (g["py"] > -.75)
        close = 1.0 if fight else np.clip((.55 - np.abs(g["pq"] - stroll)) / .1, 0, 1)
        m = (g["pp"] * side > 0) * tall * close * np.where(tines, 1.0, .30 * g["outer"])
        rgb[g["post"]] += m[:, None] * coat[i] * lit * (.62 if fight else .95)
        # in along the top: the two combs fit between each other
        comb = ((tp * TINES + .5 * i + .04 * s["shove"]) % 1) < .47
        own = 1.3 + side * -tp                                    # metres in from this one's side
        far = (.62 * grow * np.clip(here * 2 - 1, 0, 1)) * (1 - lock) + lock * (1.3 + side * -meet + .42)
        near = 1.0 if fight else np.clip((.55 - np.abs(tq - stroll)) / .1, 0, 1)
        m = np.clip((far - own) / .04, 0, 1) * near * np.where(comb, 1.0, .22 * g["spine"] * (own < far - .8))
        rgb[g["top"]] += m[:, None] * coat[i] * lit * (.80 + .20 * s["shove"])
        # overhead, the crown sliding along as they walk
        if not fight:
            m = np.clip((.17 - np.abs(g["cq"] - stroll)) / .04, 0, 1) * (g["cp"] * side > 0) * np.clip(here * 2 - 1, 0, 1)
            rgb[g["crown"]] += m[:, None] * coat[i] * lit

    # --- sparks where they meet, and the shock of the first blow
    if fight:
        d = np.abs(tp - meet)
        m = np.clip((.13 - d) / .03, 0, 1) * s["shove"] * (lock > .7)
        if hit < 4:
            m = np.maximum(m, np.clip((.17 - np.abs(d - hit * 1.6)) / .04, 0, 1) * np.exp(-hit / 1.4))
            m = np.maximum(m, np.clip((.55 - d) / .05, 0, 1) * np.exp(-hit / .35))
            run = np.clip((.22 - np.abs(1.3 - g["py"] - (hit * 1.6 - .9))) / .04, 0, 1) * np.exp(-hit / 2)
            rgb[g["post"]] += run[:, None] * c["spark"] * lit
        rgb[g["top"]] += m[:, None] * c["spark"] * lit

    # --- breath: a puff off the shoulder, rising and thinning out
    if ear.snap and alive > .2 and len(s["puffs"]) < 6:
        s["snort"] += 1
        i = s["snort"] % 2
        if s["here"][i] > .5:
            s["puffs"].append([0.0, i, 1 if s["snort"] // 2 % 2 else -1])
    s["puffs"] = [[a + beats, i, q] for a, i, q in s["puffs"] if a < 2.4]
    for a, i, q in s["puffs"]:
        size = .16 + .24 * a
        cloud = np.clip((size - np.abs(g["py"] + .95 - .38 * a)) / .05, 0, 1) * (g["pp"] * sides[i] > 0)
        cloud = cloud * (g["pq"] * (q if fight else np.sign(stroll)) > 0) * (g["pg"] > a / 2.6)
        rgb[g["post"]] += cloud[:, None] * c["breath"] * (1 - a / 2.5) * k["breath"] * alive * sc.light

    # --- the cowbell: hooves
    if h.note:
        s["turn"] += 1
        i = s["turn"] % 2 if s["here"].min() > .5 else int(s["here"].argmax())
        lead = (np.clip(h.pitch, 0, 1) - .5) * 2.6
        at = (0 if sides[i] > 0 else np.pi) + lead * sides[i]
        s["hooves"] += [[0.0, at], [0.0, at + np.pi]] if fight else [[0.0, at]]     # in a fight the other one answers
        s["hooves"] = s["hooves"][-8:]
    for p in s["hooves"]:
        p[0] += beats
    s["hooves"] = [p for p in s["hooves"] if p[0] < 2.2]
    floor, worn = g["floor"], s["worn"]                           # trodden ground stays warm for a while
    worn *= np.exp(-beats / 7)
    rgb[floor] = worn[floor, None] * c["hoof"] * .42 * alive * sc.hero_light
    for a, where in s["hooves"]:
        off = np.abs((g["angle"] - where + np.pi) % TAU - np.pi)
        m = np.clip((.36 - off) / .03, 0, 1)
        worn[floor] = np.maximum(worn[floor], m)
        ripple = np.clip((.07 - np.abs(off - .36 - a * .5)) / .03, 0, 1) * np.clip(1 - a, 0, 1) * .6
        rgb[floor] += (m * (1 - a / 2.2) + ripple)[:, None] * c["hoof"] * alive * sc.hero_light
        rgb[floor] += (m * np.clip(1 - a * 4, 0, 1))[:, None] * c["bone"] * .6 * alive * sc.hero_light
    f.light("clash", c["spark"], max(.25, 1 - hit / 4))
