"""A spring toy on stairs without end. A stack of eleven copper hoops sits at the foot of a post on a teal
step. It leans, pours its top up, over and down the next post in a fat arch, gathers itself, is lifted by the
stair, and goes again round the frame, downhill for ever. Every growl of the bass runs along it as a magenta
ripple that squeezes the hoops together. At the drop it stretches the whole height of the cube and its coils
slap down on the floor and up at the ceiling. Later scenes have two toys walking after each other, the big
spring on its side, and two springs that clap in the middle. A breakdown pours one arch in slow motion.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, TAU

API = 1
SONG = {"title": "Infinite Funk", "artist": "KOAN Sound", "bpm": 113.0, "seconds": 233}
SWATCHES = {"rust": "#d63a08", "copper": "#ff8a2b", "magenta": "#ff1490", "cream": "#ffe9c9", "stair": "#0c9c94"}
COILS, TIGHT, LIFT, LOW = 11, 0.046, 0.30, 0.03  # the last three in edges
FEET = (0, 1, 5, 4)  # the floor corners, in order round the cube


def setup(cube):
    legs = []
    for k in range(4):
        a, b = FEET[k], FEET[(k + 1) % 4]
        way = []
        for j, (p, q) in enumerate(((a, a ^ 2), (a ^ 2, b ^ 2), (b ^ 2, b))):
            idx, along = cube.route(p, q)
            way.append((idx, (along + j).astype(np.float32)))
        legs.append(way)
    axis = []
    for a in range(3):
        side = [j for j in range(3) if j != a]
        lean = (cube.xyz[:, side[0]] * 0.045 + cube.xyz[:, side[1]] * 0.03).astype(np.float32)
        along_it = np.abs(cube.xyz[:, side]).min(axis=1) > 0.94
        end = np.abs(cube.xyz[:, a]) > 1.24
        # the big spring shows on the four edges it runs along, and its last hoops on the squares at the ends
        idx = np.flatnonzero(along_it | end)
        axis.append((idx, (cube.xyz[idx, a] + lean[idx] * along_it[idx]).astype(np.float32)))
    return {"hero": Hero("bass", 60, 300), "score": Score(), "legs": legs, "axis": axis,
            "foot": 0, "step": 0.0, "ripples": [], "jolt": 0.0, "slap": 0.0, "swing": 0.0, "pace": 0.25}


def smooth(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def nearest(where, coils):
    """Which hoop each light is closest to, and how far off it is."""
    k = np.searchsorted((coils[1:] + coils[:-1]) / 2, where)
    return k, np.abs(where - coils[k])


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    db = 0.0 if f.freeze else f.dt / s.span
    if f.discontinuity:
        st.update(ripples=[], step=0.0, slap=0.0, jolt=0.0)
    alive = min(1.0, 0.3 + 3 * f.energy)
    calm = s.drive < 0.5
    storm = s.storm > 0.42 and not calm
    # each bass note is a ripple from the tail to the head
    if h.note:
        st["ripples"] = st["ripples"][-3:] + [[0.0, 0.6 + 0.4 * h.pitch]]
    for one in st["ripples"]:
        one[0] += db * 1.1
    st["ripples"] = [one for one in st["ripples"] if one[0] < 1.25]
    st["jolt"] = 1.0 if ear.beat and not calm else st["jolt"] * np.exp(-db / 0.3)

    u = np.linspace(0, 1, COILS)
    hot, push = np.zeros(COILS), np.zeros(COILS)
    for age, power in st["ripples"]:
        off = (u - (age * 1.35 - 0.15)) / 0.13
        bump = np.exp(-off * off) * power
        hot += bump
        push -= off * bump  # squeezed from both sides
    hot = np.minimum(hot, 1)[:, None]
    tone = c["rust"] + (c["copper"] - c["rust"]) * (np.arange(COILS) % 2 * 0.55 + 0.45 * u)[:, None]
    tone = tone * (0.62 + 0.25 * st["jolt"])
    tone = tone + ((c["magenta"] * 0.85 + c["cream"] * 0.25) - tone) * hot
    tone = (np.clip(tone, 0, 1) * alive * s.hero_light).astype(np.float32)

    # what the toy does: 0 stands tall, 1 two walkers, 2 lies on its side, 3 two that clap
    act = -1
    if storm:
        act = ((0, 1, 2, 1), (3, 1, 0, 2), (2, 3, 1, 0))[(max(1, s.drops) - 1) % 3][s.scene % 4]

    if act in (0, 2, 3):
        # --- the big spring ----------------------------------------------------------
        way = {0: 1, 2: 0, 3: 2 if s.drops % 2 else 0}[act]
        idx, where = st["axis"][way]
        grow = 1 - np.exp(-2.2 * s.since) * np.cos(3.0 * min(s.since, 9.0)) if s.scene == 0 and s.since < 900 else 1.0
        # hangs at one end, then goes over quickly: slaps on the first and third beats
        turn = (st["swing"] % 4) / 4
        st["swing"] += db
        if ear.beat:  # keep the slaps on the beat
            near = np.round(st["swing"])
            st["swing"] += (near - st["swing"]) * 0.6
        lean = np.sin(TAU * turn + 0.5 * np.sin(TAU * turn))
        k = np.exp(1.35 * lean)
        if act == 3:
            v = np.abs(where)
            coils = 0.04 + 1.26 * u ** k * grow
            place = coils + push * 0.05
            slap_at, far = (lean > 0.93), v < 0.2
        else:
            v = where
            coils = -1.30 + 2.60 * u ** k * grow
            place = coils + push * 0.09
            slap_at, far = abs(lean) > 0.93, None
        place = np.maximum.accumulate(np.clip(place, -1.3, 1.3))
        n, off = nearest(v, place)
        on = np.flatnonzero(off < 0.052 * f.size)
        rgb[idx[on]] = tone[n[on]]
        st["slap"] = 1.0 if slap_at and st["slap"] < 0.05 else st["slap"] * np.exp(-db / 0.35)
        if st["slap"] > 0.05:
            if far is None:
                far = v * np.sign(-lean) > 1.17
            rgb[idx[far]] = np.maximum(rgb[idx[far]], (c["magenta"] * st["slap"] * alive * s.hero_light).astype(np.float32))
        np.clip(rgb, 0, 1, out=rgb)
        return

    # --- the toy that walks --------------------------------------------------------------
    # one step a bar, or two bars when it's sparse, or a slow four in a breakdown
    want = 0.0625 if calm and s.drops else 0.125 if s.drive < 0.5 or s.opened < 16 else 0.25
    st["pace"] += (want - st["pace"]) * (1 - np.exp(-db / 1.0))
    st["step"] += db * st["pace"]
    if ear.beat and st["pace"] > 0.24:  # landings stay on the beat
        st["step"] += (np.round(st["step"] * 4) / 4 - st["step"]) * 0.3
    if st["step"] >= 1:
        st["step"] -= 1
        st["foot"] = (st["foot"] + 1) % 4
    t = st["step"]
    # first the stair lifts it, then the top hoop goes, and the last one lands as the bar ends
    base = LOW + (LIFT - LOW) * smooth(t / 0.22)
    go = smooth(((t - 0.12) / 0.80 * 1.75) - 0.75 * (1 - u))
    tight = TIGHT * (1 - 0.35 * st["jolt"] * (1 - np.abs(2 * go - 1)))
    before = base + tight * np.arange(COILS)
    after = 3 - LOW - TIGHT * np.arange(COILS)[::-1]
    place = before + (after - before) * go + push * 0.035 * (0.4 + 0.6 * np.sin(np.pi * go))
    place = np.maximum.accumulate(place)
    half = 0.0175 * f.size
    # alone, it still has a dim teal reflection on the far side
    ghost = (c["stair"] * (0.5 * alive * s.light) + tone * hot * 0.4).astype(np.float32)
    ghost = np.broadcast_to(ghost, tone.shape)
    toys = ((st["foot"], tone), ((st["foot"] + 2) % 4, tone[::-1])) if act == 1 else (
        (st["foot"], tone), ((st["foot"] + 2) % 4, ghost))
    for who, (foot, shade) in enumerate(toys):
        way = st["legs"][foot]
        # the stairs: the one it stands on, and the one it's going to
        for (idx, along), top in ((way[0], base), (way[2], None)):
            v = along if top is not None else 3 - along
            top = LOW if top is None else top
            tread = (v < top - 0.02) if top > LOW + 0.03 else v < 0.02
            rgb[idx[tread]] = c["stair"] * (0.55 * alive * s.light)
        for idx, along in way:
            n, off = nearest(along, place)
            on = np.flatnonzero(off < half)
            rgb[idx[on]] = np.maximum(rgb[idx[on]], shade[n[on]])
        # the hoop in front is always cream, so you can follow it
        head = place[-1]
        for idx, along in way:
            on = np.abs(along - head) < half * 1.7
            rgb[idx[on]] = c["cream"] * (alive * s.hero_light * (1.0 if not who or act == 1 else 0.45))
    np.clip(rgb, 0, 1, out=rgb)
