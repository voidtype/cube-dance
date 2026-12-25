"""Damage report. The cube is a silver car body drawn in one thin line, and the song wrecks it.

1. The dents. Every bass note is a hammer blow on one corner: it fills with white-hot metal out to a
   torn edge, and the fill swells and shrinks with the bass. It cools through yellow to dull red, but the
   dents never heal. They only grow until the song starts again.
2. The showroom. In the intro one bright pen draws the car edge by edge, and the line dims behind it. A
   hard bar of showroom light turns over what's drawn, and two hazard lights swap on the beat.
3. The welder. In a breakdown the wounds are nearly out. One violet arc crawls round the rim of each,
   drops sparks down the post and leaves a silver seam.
4. The crashes, each its own. First a ram: a tilted white-hot block takes one half of the car and throws
   silver panels off the other. Then the crusher: striped yellow jaws from above and below. Then a
   head-on: a red block and a white one meet, molten where they overlap. Last the car is cubed: jaws
   striped red and white slam from the sides, from end to end, then from above. Between them the scenes are panel beating, a spin-out with headlights
   and tail lights, the crusher's slow bite, and a barrel roll that grinds along the road.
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
    # How far along its own edge each light is, for the pen that draws the car
    free = np.abs(xyz).argmin(axis=1)
    along = np.clip(xyz[np.arange(len(xyz)), free] / 2.6 + 0.5, 0, 1)
    along = np.where(at.edge % 2, 1 - along, along)
    keep = reach > 2.5                            # sparks skate along the outer line only
    return {
        "hero": Hero("bass", 45, 260), "score": Score(), "at": at, "xyz": xyz, "gap": gap.astype(np.float32),
        "turn": turn, "jag": jag.astype(np.float32), "paint": (reach > 2.5).astype(np.float32),
        "buckled": np.where(reach < 2.3, 1.0, np.where(reach < 2.5, 0.55, 0.0)).astype(np.float32),
        "routes": [[(i[keep[i]], a[keep[i]]) for i, a in (cube.route(k, k ^ d) for d in (4, 2, 1))]
                   for k in range(8)], "wrecked": False, "rng": cube.rng,
        "along": along.astype(np.float32), "fresh": np.zeros(8), "rest": 9.0,
        "deep": np.zeros(8), "want": np.zeros(8), "heat": np.zeros(8), "seam": np.zeros(8),
        "blow": 0, "last": 0, "age": 0.0, "weld": 0.0, "glint": 0.0, "yaw": 0.0, "flick": 0.0,
        "roll": 0.0, "mend": 99.0, "beat": 0.0, "blink": 0, "bite": 0,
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
    fresh = st["fresh"]
    if f.discontinuity:
        for a in (deep, want, heat, seam, fresh, st["sp"]["life"]):
            a[:] = 0
        st.update(wrecked=False, blow=0, age=0.0, weld=0.0, bite=0, mend=99.0)
    st["mend"] += beats
    if f.pad["repair"].pressed:
        want[:] = seam[:] = 0
        st["mend"] = 0.0
    alive = min(1.0, 4 * f.energy)
    st["age"] += beats * alive
    st["glint"] += beats * 0.045
    st["beat"] = 0.0 if ear.beat else st["beat"] + beats
    st["blink"] += int(ear.beat)
    storm = s.storm
    st["wrecked"] = st["wrecked"] or s.drops > 0 or storm > 0.6
    calm = float(np.clip((s.calm - 2) / 4, 0, 1)) if st["wrecked"] else 0.0
    act = ACTS[(max(1, s.drops) - 1) % 4][s.scene % 4] if storm > 0.4 else 0
    crash = (s.drops - 1) % 4                     # ram, crusher, head-on, cubed

    # --- damage ---------------------------------------------------------------
    limit = min(0.78, 0.44 + 0.07 * max(1, s.drops))
    st["rest"] += beats
    if ((hero.note or ear.kick) and st["rest"] > 0.22 and calm < 0.5 and st["wrecked"] and storm > 0.3) or f.pad["hit"].pressed:
        k = st["last"] = BLOWS[st["blow"] % 8]
        st["blow"] += 1
        want[k] = min(limit, max(0.25, want[k] + 0.09))
        heat[k], seam[k], fresh[k], st["rest"] = 1.0, 0.0, 1.0, 0.0
        _spray(st, k, want[k], 6, 0.85)
    way = 1
    if s.drop:
        struck = np.array([(1 if k & 4 else -1) == way for k in range(8)]) if crash == 0 else np.ones(8, bool)
        want[struck] = np.maximum(want[struck], limit * 0.9)
        heat[struck], seam[struck] = 1.0, 0.0
        fresh[:] = 0
        for k in np.flatnonzero(struck):
            _spray(st, k, want[k], 6, 1.3)
    deep += (want - deep) * (1 - np.exp(-beats / 0.07))
    heat *= np.exp(-beats / 2.6)
    fresh *= np.exp(-beats / 0.8)

    size = deep[at.near] * st["jag"] * knob["damage"]
    into = st["gap"] - size                       # metres outside the torn edge
    hurt = size > 0.05
    crushed = (into < 0) & hurt
    sound = np.where(crushed, 0.0, st["paint"])     # the outer line, where it's still a car

    # --- the body -------------------------------------------------------------
    sheet = turned(xyz, st["glint"] * TAU, 0.9)[:, 1]
    glint = inside(np.abs(sheet) - 0.24)          # a bar with hard sides
    if st["wrecked"]:
        body = sound * (0.15 + 0.85 * glint) * (1 - 0.92 * calm)
    else:                                         # four beats to an edge, and the line dims behind the pen
        pen = st["age"] / 4
        behind = pen - at.edge - st["along"]
        if pen > 12:
            behind = behind % 12
        done = behind > 0
        body = sound * done * np.maximum(np.where(behind < 2, 0.55, 0.07), 0.6 * glint)
        rgb += (sound * (np.abs(behind - 0.03) < 0.035) * alive)[:, None] * c["lamp"]
    knocked = 1 - np.exp(-s.since / 3)            # the crash knocks the paint out
    shade = body * knocked * knob["paint"] * alive

    if storm > 0.02:
        if s.since < 6:                           # --- the crash itself
            gone = np.clip((s.since - 3) / 3, 0, 1)
            if crash == 0:                        # one half of the car, white hot, then red
                x = way * (0.72 + 0.12 * np.exp(-s.since / 0.12) + 1.5 * gone ** 2)
                d = box(turned(xyz, 0.30, 0.0, 0.42, (x, 0.0, 0.0)), 0.72, 1.6, 1.6)
                hot = np.exp(-max(0.0, s.since - 0.6) / 0.5)
                block = inside(d)
                rgb += (block * hot)[:, None] * (0.5 * c["lamp"] + 0.5 * c["molten"])
                rgb += (skin(d, 0.18) * (1 - hot) * (1 - gone))[:, None] * c["tail"] * 1.1
                rgb += (block * st["buckled"] * (1 - hot) * np.exp(-s.since / 2))[:, None] * c["torn"]
                # Panels thrown off the far side, slowing down
                fly = 2.2 * (1 - np.exp(-s.since / 1.5))
                panel = (-way * xyz[:, 0] * 1.5 + 0.8 * xyz[:, 1] - fly) % 1.0 < 0.30
                rgb += (panel * (1 - block) * st["paint"] * 0.85 * (1 - gone))[:, None] * c["silver"]
            elif crash == 2:                      # head-on: molten where the two overlap
                z = 0.52 + 0.55 * (1 - np.exp(-max(0.0, s.since - 1) / 0.8)) + 1.2 * gone ** 2
                one = inside(box(turned(xyz, 0.35, 0.0, 0.25, (0.25, 0.0, z)), 1.25, 1.15, 0.80))
                two = inside(box(turned(xyz, 0.35, 0.0, -0.25, (-0.25, 0.0, -z)), 1.25, 1.15, 0.80))
                fade = (0.30 + 0.70 * np.exp(-max(0.0, s.since - 1) / 0.9)) * (1 - gone)
                both = one * two
                rgb += ((one - both) * fade)[:, None] * c["tail"]
                rgb += ((two - both) * fade)[:, None] * c["lamp"]
                rgb += (both * (1 - gone))[:, None] * c["molten"]
            else:
                hit, axis = s.since, 1
                if crash == 3:                    # cubed: sideways, end to end, down
                    axis, hit = (0, 2, 1)[min(2, int(s.since / 2))], s.since % 2
                    gone = 0.0
                    heat[:] = np.maximum(heat, np.exp(-hit))
                _jaws(rgb, st, c, 0.24 + 0.72 * np.exp(-hit / 0.16) + 1.2 * gone ** 2, axis, 1.0,
                      0.17 + 0.5 * np.exp(-hit / 0.7), crash == 3)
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
            h = 1.16 - 0.24 * step
            if s.since % 4 < 0.4:
                h = 0.2 + 0.96 * (s.since % 4) / 0.4
            axis = (1, 0, 2)[int(bar // 2) % 3]
            _jaws(rgb, st, c, h, axis, storm * 0.9)
            shade = sound * (np.abs(xyz[:, axis]) < h - 0.15) * 0.42 * storm
        elif act == 3:                            # --- barrel roll, a quarter turn at a time
            beat2 = s.since / 2
            q = np.floor(beat2) + 1 - (1 - min(1.0, (beat2 % 1) / 0.7)) ** 3
            p = turned(xyz, 0.5, 0.0, q * TAU / 8 + 0.2)
            d = box(p, 1.22, 0.78, 1.45)
            roof = p[:, 1] > 0
            line = skin(d, 0.16) * storm
            road = inside(d) * (xyz[:, 1] < -1.0) * storm      # the side that's grinding along the road
            rgb += road[:, None] * c["molten"]
            line = line * (1 - road)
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
    glow = np.clip(0.42 + 0.7 * here + 0.6 * live, 0, 1.15) * (1 - 0.65 * calm)
    hot = np.clip(0.22 + 1.2 * here + 0.4 * live, 0, 1)[:, None]
    metal = np.where(hot > 0.5, c["torn"] + (c["molten"] - c["torn"]) * (2 * hot - 1),
                     c["cold"] + (c["torn"] - c["cold"]) * 2 * hot)
    gain = s.hero_light * alive
    if storm > 0.4 and s.drops and crash % 2 == 0:       # the blocks stand alone for a beat, then the wounds show
        rim = rim * np.clip(2 * s.since - 1.6, 0, 1)
    rgb += metal * (rim * glow * gain)[:, None]
    # The metal that was the outside is now on the inside
    rgb += metal * (crushed * st["buckled"] * (0.06 * (1 - calm) + 0.65 * here) * gain)[:, None]
    # and the shock runs down the three edges to the next corners
    if storm > 0.1 and s.since > 1.5 and st["rest"] < 1.3:
        front = 0.35 + 2.0 * st["rest"]
        shock = np.abs(at.gaps[:, st["last"]] * 2.6 - front) < 0.09
        rgb += (shock * st["paint"] * storm * gain * min(1.0, 3.9 - 3 * st["rest"]))[:, None] * c["lamp"]
    # The blow itself: the whole corner solid, as deep as the bass is loud
    full = at.near == st["last"]
    blow = np.clip(1.6 * fresh, 0, 1)[at.near]
    fill = hurt * (st["gap"] < size * np.where(full, 0.45 + 0.55 * max(hero.level, fresh[st["last"]]), 1.0))
    fill = fill * np.maximum(blow, 0.8 * full * (hero.level > 0.45) * storm) * gain * (s.since > 1.5)
    white = np.clip(1.4 * fresh - 0.4, 0, 1)[at.near][:, None]
    rgb *= (1 - fill)[:, None]
    rgb += fill[:, None] * (c["molten"] + (c["lamp"] - c["molten"]) * white)

    # --- the welder -------------------------------------------------------------
    sealed = rim * (st["turn"] < seam[at.near])
    rgb += (sealed * (0.45 - 0.15 * calm) * gain)[:, None] * c["silver"]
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
    if st["mend"] < 4:
        _repair(st, rgb, c)


def _repair(st, rgb, c):
    """The repair pad: new silver panel rolls out of every corner behind a violet arc and meets mid-edge."""
    age = st["mend"]
    front = 0.50 + 0.90 * min(1.0, age / 1.5)       # metres from the corner
    fade = min(1.0, (4 - age) / 2)
    new = st["paint"] * (st["gap"] < front) * fade  # it covers whatever was there
    rgb *= (1 - new)[:, None]
    rgb += (new * 0.85)[:, None] * c["silver"]
    if age < 1.7:
        rgb += (st["paint"] * (np.abs(st["gap"] - front) < 0.06))[:, None] * c["arc"]


def _jaws(rgb, st, c, h, axis, gain, half=0.17, red=False):
    """Two striped plates facing each other, h metres from the middle and twice half thick."""
    xyz = st["xyz"]
    v = xyz[:, axis]
    plate = np.clip(0.5 - (np.abs(np.abs(v) - h - half) - half) / 0.03, 0, 1)
    stripe = np.sin((xyz[:, (axis + 1) % 3] + xyz[:, (axis + 2) % 3] + 1.4 * v) * 11) > 0
    lip = np.clip(1.5 - np.abs(np.abs(v) - h) / 0.05, 0, 1)
    if red:
        rgb += (plate * ~stripe * gain)[:, None] * c["tail"]
    rgb += (plate * stripe * gain)[:, None] * c["lamp" if red else "hazard"] + (lip * gain * 0.7)[:, None] * c["lamp"]
