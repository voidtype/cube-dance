"""Damage report. The cube is a silver car body drawn in one thin line, and the song wrecks it.

1. The dents. Every bass note is a hammer blow on one corner: the paint line vanishes there, the metal
   jumps inwards to the inside strips, and a torn, molten rim marks how far in it went. Rims cool from
   yellow to dull red but the dents never heal. They only grow until the song starts again.
2. The showroom. The intro draws the car one edge at a time under a turning sheet of showroom light,
   with two amber hazard lights at opposite corners swapping on the beat.
3. The welder. In a breakdown the body goes dark and only the cooling dents glow. One violet arc crawls
   round the rim of each wound, drops sparks down the post and leaves a silver seam.
4. The crashes. Odd drops are a ram: a tilted red block punches in from one side and staves in the four
   corners it meets. Even drops are the crusher: striped yellow jaws slam shut on what is left.
   Between them the scenes are panel beating, a spin-out with headlights and tail lights, the
   crusher's slow bite, and a barrel roll.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, box, inside, skin, turned

API = 1
SONG = {"title": "Damaio", "artist": "En_Vy", "bpm": 140.0, "seconds": 239}
SWATCHES = {"silver": "#9db4cc", "molten": "#ffc040", "torn": "#ff3a08", "cold": "#6e0a06",
            "arc": "#a88cff", "hazard": "#ff9a00", "tail": "#ff0418", "lamp": "#fff0c8"}
KNOBS = {"damage": Knob(1.0, 0.4, 1.4), "sparks": Knob(1.0, 0.0, 1.5), "paint": Knob(1.0, 0.0, 1.8)}
PADS = {"hit": Pad("fire", "molten"), "repair": Pad("fire", "silver")}
TAU = 2 * np.pi
BLOWS = (1, 6, 3, 4, 7, 0, 5, 2)          # each blow lands far from the last
ACTS = ((0, 1, 2, 3), (2, 3, 0, 1), (1, 3, 0, 2), (3, 2, 1, 0))
SPARKS = 48


def setup(cube):
    at = Place(cube)
    xyz = cube.xyz.astype(np.float32)
    big = np.sort(np.abs(xyz), axis=1)
    reach = big[:, 1] + big[:, 2]
    gap = at.gaps.min(axis=1) * 2.6
    # How far round its own corner each light is, for the welder
    out = np.sign(cube.corner_xyz)[at.near] / np.sqrt(3)
    side = np.cross(out, [0.0, 1.0, 0.0])
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    up = np.cross(side, out)
    turn = np.arctan2((xyz * up).sum(1), (xyz * side).sum(1)) / TAU % 1.0
    # Torn metal: every strip gives way at its own depth
    jag = 0.85 + 0.30 * at.lane + 0.05 * np.sign(np.sin(gap * 34 + at.lane * 40))
    keep = reach > 2.5                            # sparks skate along the outer line only
    return {
        "hero": Hero("bass", 45, 260), "score": Score(), "at": at, "xyz": xyz, "gap": gap.astype(np.float32),
        "turn": turn, "jag": jag.astype(np.float32), "paint": (reach > 2.5).astype(np.float32),
        "buckled": np.where(reach < 2.3, 1.0, np.where(reach < 2.5, 0.55, 0.0)).astype(np.float32),
        "routes": [[(i[keep[i]], a[keep[i]]) for i, a in (cube.route(k, k ^ d) for d in (4, 2, 1))]
                   for k in range(8)], "wrecked": False, "rng": cube.rng,
        "deep": np.zeros(8), "want": np.zeros(8), "heat": np.zeros(8), "seam": np.zeros(8),
        "blow": 0, "last": 0, "age": 0.0, "weld": 0.0, "glint": 0.0, "yaw": 0.0, "flick": 0.0,
        "roll": 0.0, "beat": 0.0, "blink": 0, "bite": 0,
        "sp": {"corner": np.zeros(SPARKS, int), "way": np.zeros(SPARKS, int), "pos": np.zeros(SPARKS),
               "vel": np.zeros(SPARKS), "life": np.zeros(SPARKS)}, "next": 0,
    }


def _spray(st, corner, start, count, speed):
    sp, rng = st["sp"], st["rng"]
    j = (st["next"] + np.arange(count)) % SPARKS
    st["next"] = (st["next"] + count) % SPARKS
    sp["corner"][j], sp["way"][j] = corner, np.arange(count) % 3
    sp["pos"][j] = start / 2.6
    sp["vel"][j] = speed * (0.35 + 0.65 * rng.random(count))
    sp["life"][j] = 1.0


def _draw_sparks(st, rgb, beats, c, gain):
    sp = st["sp"]
    for j in np.flatnonzero(sp["life"] > 0):
        k, way = sp["corner"][j], sp["way"][j]
        fall = 0.0 if way != 1 else -0.35 if not k & 2 else 0.35    # posts: sparks fall
        sp["vel"][j] = sp["vel"][j] * np.exp(-0.9 * beats) + fall * beats
        sp["pos"][j] += sp["vel"][j] * beats
        sp["life"][j] -= beats * 0.55
        p, life = sp["pos"][j], max(0.0, sp["life"][j])
        if not 0 < p < 1:
            sp["life"][j] = 0.0
            continue
        idx, along = st["routes"][k][way]
        a, b = np.searchsorted(along, (p - 0.026, p + 0.026))
        rgb[idx[a:b]] += (c["lamp"] * life + c["hazard"] * (1 - life)) * min(1.0, 2 * life) * gain


def render(f, rgb):
    st, c, knob = f.state, f.colour, f.knob
    hero, at, xyz = st["hero"], st["at"], st["xyz"]
    s = st["score"].follow(f, hero)
    ear, beats = s.ear, f.dt / s.span
    deep, want, heat, seam = st["deep"], st["want"], st["heat"], st["seam"]
    if f.discontinuity:
        for a in (deep, want, heat, seam, st["sp"]["life"]):
            a[:] = 0
        st.update(wrecked=False, blow=0, age=0.0, weld=0.0, bite=0)
    if f.pad["repair"].pressed:
        want[:] = seam[:] = 0
    alive = min(1.0, 4 * f.energy)
    st["age"] += beats * alive
    st["glint"] += beats * 0.045
    st["beat"] = 0.0 if ear.beat else st["beat"] + beats
    st["blink"] += int(ear.beat)
    storm = s.storm
    st["wrecked"] = st["wrecked"] or s.drops > 0 or storm > 0.6
    calm = float(np.clip((s.calm - 2) / 4, 0, 1)) if st["wrecked"] else 0.0
    act = ACTS[(max(1, s.drops) - 1) % 4][s.scene % 4] if storm > 0.4 else 0
    ram = s.drops % 2 == 1

    # --- damage ---------------------------------------------------------------
    limit = min(0.78, 0.44 + 0.07 * max(1, s.drops))
    if ((hero.note or ear.kick) and calm < 0.5 and st["wrecked"] and storm > 0.3) or f.pad["hit"].pressed:
        k = st["last"] = BLOWS[st["blow"] % 8]
        st["blow"] += 1
        want[k] = min(limit, max(0.25, want[k] + 0.09))
        heat[k], seam[k] = 1.0, 0.0
        _spray(st, k, want[k], 6, 0.85)
    way = (1, 1, -1, -1)[s.drops % 4]
    if s.drop:
        struck = np.array([(1 if k & 4 else -1) == way for k in range(8)]) if ram else np.ones(8, bool)
        want[struck] = np.maximum(want[struck], limit * 0.9)
        heat[struck], seam[struck] = 1.0, 0.0
        for k in np.flatnonzero(struck):
            _spray(st, k, want[k], 6, 1.3)
    deep += (want - deep) * (1 - np.exp(-beats / 0.07))
    heat *= np.exp(-beats / 2.6)

    size = deep[at.near] * st["jag"] * knob["damage"]
    into = st["gap"] - size                       # metres outside the torn edge
    hurt = size > 0.05
    crushed = (into < 0) & hurt
    sound = np.where(crushed, 0.0, st["paint"])     # the outer line, where it's still a car

    # --- the body -------------------------------------------------------------
    sheet = turned(xyz, st["glint"] * TAU, 0.9)[:, 1]
    glint = skin(sheet, 0.42)
    drawn = 1.0
    if not st["wrecked"]:
        drawn = np.clip(st["age"] / 2.5 + 1 - at.edge, 0, 1)
    body = sound * (0.24 + 0.76 * glint) * drawn * (1 - 0.9 * calm)
    knocked = 1 - np.exp(-s.since / 3)            # the crash knocks the paint out
    shade = body * knocked * knob["paint"] * alive

    if storm > 0.02:
        if s.since < 6:                           # --- the crash itself
            gone = np.clip((s.since - 3) / 3, 0, 1)
            if ram:
                x = way * (0.62 + 0.55 * np.exp(-s.since / 0.12) + 1.5 * gone ** 2)
                p = turned(xyz, 0.35 * way, 0.0, 0.45 * way, (x, 0.1, 0.0))
                d = box(p, 0.62, 0.95, 1.0)
                rgb += (skin(d, 0.18) * (1 - gone))[:, None] * c["tail"] * 1.1
                rgb += (inside(d) * st["buckled"] * 0.6 * np.exp(-s.since / 1.2))[:, None] * c["torn"]
            else:
                _jaws(rgb, st, c, 0.22 + 1.2 * np.exp(-s.since / 0.12) + 1.2 * gone ** 2, 1, 1.0)
        elif act == 1:                            # --- spin-out
            speed = 0.10 + 0.22 * np.exp(-((s.since / 8) % 1) * 3)
            st["yaw"] += beats * speed
            a = st["yaw"] * TAU
            tip = 0.55 * np.sin(st["yaw"] * 2.1)
            ahead = np.array([np.cos(a) * np.cos(tip), np.sin(tip), np.sin(a) * np.cos(tip)], np.float32)
            wing = np.array([-np.sin(a), 0, np.cos(a)], np.float32)
            far, off = xyz @ ahead, xyz @ wing
            high = np.sqrt(np.maximum(0, np.square(xyz).sum(1) - far**2 - off**2))
            beam = np.hypot(np.abs(off) - 0.52, high)
            rgb += (inside(beam - 0.12 - 0.17 * far) * (far > 0) * storm * 0.85)[:, None] * c["lamp"]
            rgb += (inside(beam - 0.33) * (far < 0) * storm)[:, None] * c["tail"]
            shade = shade * 0.5
        elif act == 2:                            # --- the crusher's slow bite
            bar = s.since / 4
            step = np.floor(s.since % 4) + min(1.0, (s.since % 1) / 0.15)
            h = 1.25 - 0.25 * step
            if s.since % 4 < 0.4:
                h = 0.25 + 1.0 * (s.since % 4) / 0.4
            axis = (1, 0, 2)[int(bar // 2) % 3]
            _jaws(rgb, st, c, h, axis, storm * 0.9)
            shade = sound * (np.abs(xyz[:, axis]) < h - 0.15) * 0.42 * storm
        elif act == 3:                            # --- barrel roll, a quarter turn at a time
            beat2 = s.since / 2
            q = np.floor(beat2) + 1 - (1 - min(1.0, (beat2 % 1) / 0.7)) ** 3
            p = turned(xyz, 0.5, 0.0, q * TAU / 8 + 0.2)
            d = box(p, 1.22, 0.78, 1.45)
            roof = p[:, 1] > 0
            line = skin(d, 0.11) * storm
            rgb += (line * roof)[:, None] * c["tail"]
            rgb += (line * ~roof)[:, None] * c["lamp"] * 0.8
            shade = shade * 0.45
    rgb += shade[:, None] * c["silver"]

    # Hazard lights: two corners swapping, only while there's a beat and no crash
    if not st["wrecked"] or storm < 0.4 and calm < 0.5:
        on = np.exp(-max(0.0, st["beat"] - 0.35) / 0.12) * alive * (1 - storm)
        k = (3, 4)[st["blink"] % 2]
        rgb += ((at.near == k) & (st["gap"] < 0.36))[:, None] * c["hazard"] * on
    rgb *= s.light

    # --- the hero: torn metal -------------------------------------------------
    here = heat[at.near]
    live = (at.near == st["last"]) * hero.level * storm
    rim = np.clip(1.6 - 1.6 * np.abs(into) / (0.09 + 0.07 * here), 0, 1) * hurt
    glow = np.clip(0.50 + 0.7 * here + 0.6 * live, 0, 1.15)
    hot = np.clip(0.22 + 1.2 * here + 0.4 * live, 0, 1)[:, None]
    metal = np.where(hot > 0.5, c["torn"] + (c["molten"] - c["torn"]) * (2 * hot - 1),
                     c["cold"] + (c["torn"] - c["cold"]) * 2 * hot)
    gain = s.hero_light * alive
    rgb += metal * (rim * glow * gain)[:, None]
    # The metal that was the outside is now on the inside
    rgb += metal * (crushed * st["buckled"] * (0.10 + 0.65 * here + 0.40 * live) * gain)[:, None]

    # --- the welder -------------------------------------------------------------
    sealed = rim * (st["turn"] < seam[at.near])
    rgb += (sealed * 0.45 * gain)[:, None] * c["silver"]
    if calm > 0:
        st["weld"] += beats / 8
        k = BLOWS[int(st["weld"]) % 8]
        go = st["weld"] % 1.0
        seam[k] = max(seam[k], go)
        off = np.abs((st["turn"] - go + 0.5) % 1 - 0.5)
        st["flick"] += (st["rng"].random() - st["flick"]) * (1 - np.exp(-f.dt / 0.05))
        mine = at.near == k
        arc = mine * np.clip(1.5 - np.abs(into) / 0.20, 0, 1) * np.clip(1.6 - off / 0.10, 0, 1)
        halo = mine * np.clip(1 - np.abs(into) / 0.80, 0, 1) * np.clip(1.6 - off / 0.20, 0, 1)
        lit = calm * gain * (0.8 + 0.3 * st["flick"])
        rgb += (halo * 0.95 * lit)[:, None] * c["arc"] + (arc * lit)[:, None] * (c["arc"] * 0.6 + 0.4)
        if int((st["weld"] - beats / 8) * 16) != int(st["weld"] * 16):
            _spray(st, k, max(0.1, deep[k]), 3, 0.45)
    _draw_sparks(st, rgb, beats, c, gain * knob["sparks"])


def _jaws(rgb, st, c, h, axis, gain):
    """Two striped plates facing each other, h metres from the middle."""
    xyz = st["xyz"]
    v = xyz[:, axis]
    plate = np.clip(0.5 - (np.abs(np.abs(v) - h - 0.17) - 0.17) / 0.03, 0, 1)
    stripe = np.sin((xyz[:, (axis + 1) % 3] + xyz[:, (axis + 2) % 3] + 1.4 * v) * 11) > 0
    lip = np.clip(1.5 - np.abs(np.abs(v) - h) / 0.05, 0, 1)
    rgb += (plate * stripe * gain)[:, None] * c["hazard"] + (lip * gain * 0.7)[:, None] * c["lamp"]
