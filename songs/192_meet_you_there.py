"""Two lanterns, amber and sea-green, stand on opposite hills: two far corners of the cube.
They signal. Each clear note opens one shutter, a hard burst at that lamp and a shell of its light
flying across to the other, which answers on the next note. On the drop both throw their beams at
each other, rose where the two cross, and they set off, a footfall on each kick, leaving
stepping stones along the edges. Every eight bars the night puts them on new hills and they get
closer, but never touch. In the breakdown they've lost each other: one lamp at a time
sweeps a thin searchlight. On the second drop they meet. Both colours close on one point, a sun
opens out of it, and from then on they walk as one gold lantern with a two-coloured trail
under a dawn line that climbs the frame.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, inside, skin

API = 1
SONG = {"title": "Meet You There", "artist": "Ta-ku", "bpm": 178, "seconds": 177}
SWATCHES = {"amber": "#ff7a12", "sea": "#00d9a0", "rose": "#ff3f78", "sun": "#ffd27a", "night": "#2418a8"}
KNOBS = {"beams": Knob(1.0, 0, 1.5), "trail": Knob(0.8, 0, 1.3)}
PADS = {"signal": Pad("fire", "amber"), "meet": Pad("fire", "sun")}
# The first hill and the order of directions walked (x 4, y 2, z 1). The other hill is opposite.
WALKS = ((2, (4, 2, 1)), (7, (1, 2, 4)), (3, (4, 1, 2)), (6, (2, 1, 4)))


def setup(cube):
    walks = []
    for first, turns in WALKS:
        stops = [first]
        for way in turns:
            stops.append(stops[-1] ^ way)
        along = np.full(cube.n, -9.0, np.float32)
        for k in range(3):
            lights, part = cube.route(stops[k], stops[k + 1])
            free = along[lights] < 0
            along[lights[free]] = k + part[free]
        walks.append((along, np.asarray(cube.corner_xyz)[stops]))
    return {"hero": Hero("lead", 330, 900), "score": Score(), "walks": walks, "xyz": np.asarray(cube.xyz, np.float32),
            "y": cube.xyz01[:, 1], "gone": 0.0, "go": 0.0, "scene": 0, "walk": 0, "turn": 0, "open": [0.0, 0.0],
            "shells": [], "clock": 0.0, "met": 99.0, "step": 0.0, "lap": 0.0, "dawn": 0.0, "one": False, "off": False, "still": 0.0, "since": 0.0, "apart": 0.0}


def add(rgb, much, tint):
    """Add light only where there is some. Most of the cube is dark."""
    on = np.flatnonzero(much > 0.003)
    rgb[on] += much[on, None].astype(np.float32) * tint


def far(xyz, there):
    p = xyz - there.astype(np.float32)
    return np.sqrt(np.einsum("ij,ij->i", p, p))


def where(stops, u):
    k = int(np.clip(u, 0, 2.999))
    return stops[k] + (stops[k + 1] - stops[k]) * (u - k)


def beam(xyz, start, to, spread):
    """A solid cone from a lamp towards a point."""
    d = to - start
    d = d / (np.linalg.norm(d) + 1e-6)
    p = xyz - start.astype(np.float32)
    deep = p @ d.astype(np.float32)
    wide = np.sqrt(np.maximum(np.einsum("ij,ij->i", p, p) - deep * deep, 0))
    return inside(np.where(deep > 0, wide - float(spread) * deep, np.float32(9)), 0.03)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, xyz = s.ear, st["xyz"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["shells"], st["open"] = [], [0.0, 0.0]
        st.update(gone=0.0, go=0.0, met=99.0, dawn=0.0, lap=0.0, one=False, off=False, still=0.0, since=0.0, apart=0.0, scene=0)
    st["clock"] += beats
    st["met"] += beats
    # Apart: a verse if the deck knows, or no beat for a while. A long time apart earns the meeting.
    song = f.track if f.track and f.track.phrase else None
    st["still"] = 0.0 if s.drive > 0.4 else st["still"] + beats
    lost = song.phrase.kind not in ("chorus", "intro") if song else st["off"] and st["still"] > 12
    st["since"] += beats
    st["apart"] += beats * lost
    met = s.drop and st["apart"] > 40 and not st["one"]
    away = s.drop and not st["off"]
    if met or f.pad["meet"].pressed:
        st["met"] = 0.0
    if met or away:
        st["one"], st["off"], st["since"], st["apart"] = st["one"] or met, True, 0.0, 0.0
    together, raging = st["one"], st["off"] and not lost
    # New hills every eight bars
    scene = int(st["since"] // 32)
    if scene != st["scene"] or met or away:
        st["scene"] = scene
        st["walk"] = (st["walk"] + 1) % len(WALKS)
        st["go"] = st["gone"] = 0.0
    along, stops = st["walks"][st["walk"]]
    # A footfall on each kick. They get closer in each scene, never quite there.
    reach = min(0.92, 0.45 + 0.07 * scene)
    if ear.beat and raging:
        st["go"] = min(reach, st["go"] + reach / 26)
        st["lap"] += 0.125
        st["step"] = 1.0
    st["step"] *= np.exp(-beats / 0.6)
    st["gone"] += (st["go"] - st["gone"]) * (1 - np.exp(-beats / 0.25))
    ua, ub = 1.5 * st["gone"], 3 - 1.5 * st["gone"]
    a, b = where(stops, ua), where(stops, ub)
    lamps = ((a, c["amber"]), (b, c["sea"]))

    # Notes: one calls, the other answers
    if h.note or f.pad["signal"].pressed:
        st["turn"] ^= 1
        st["open"][st["turn"]] = 1.0
        st["shells"] = st["shells"][-3:] + [[0.0, st["turn"], (a, b)[st["turn"]].copy()]]
    for i in (0, 1):
        st["open"][i] *= np.exp(-beats / (3.0 if h.on and i == st["turn"] else 0.9))
    for shell in st["shells"]:
        shell[0] += beats / 5
    st["shells"] = [q for q in st["shells"] if q[0] < 1]
    alive = min(1.0, 4 * f.energy)

    st["dawn"] += ((1.0 if together else 0.0) - st["dawn"]) * (1 - np.exp(-beats / 24))
    if not together:
        # Stepping stones behind each of them
        stones = ((along * 9) % 1 < 0.5) & (along >= 0)
        if raging:
            for on, tint, back in ((along < ua, c["amber"], ua - along), (along > ub, c["sea"], along - ub)):
                add(rgb, (stones & on) * f.knob["trail"] * (0.3 + 0.7 * np.exp(-3 * np.abs(back))), tint)
        if raging:
            # Beams. Wide open on the drop, then in alternate scenes, and rose where they cross.
            burst = np.exp(-max(0.0, st["since"] - 4) / 4) if st["since"] < 32 else 0.0
            show = max(burst, 0.55 * (scene % 2) * (0.6 + 0.4 * st["step"])) * f.knob["beams"]
            if show > 0.02:
                sway = 0.9 * np.sin(st["clock"] * np.pi / 8) * np.array([1.0, 0.0, -1.0])
                spread = 0.12 + 0.34 * burst * min(1.0, st["since"] / 2)
                one, two = beam(xyz, a, b + sway, spread), beam(xyz, b, a - sway, spread)
                both = one * two
                add(rgb, show * (one - both), c["amber"])
                add(rgb, show * (two - both), c["sea"])
                add(rgb, 1.2 * show * both, c["rose"])
        elif lost:
            # Lost: one thin searchlight at a time, swapping every eight beats
            who = int(st["clock"] // 8) % 2
            start, tint = lamps[who]
            turn = st["clock"] * np.pi / 16
            aim = np.array([1.5 * np.cos(turn), 0.9 * np.sin(turn * 0.7), 1.5 * np.sin(turn)])
            fade = np.sin(np.pi * (st["clock"] % 8) / 8) ** 0.5
            add(rgb, alive * fade * beam(xyz, start, aim, 0.27), tint)
            # Their tracks have gone cold
            add(rgb, 0.5 * alive * (stones & (np.abs(along - (0 if who == 0 else 3)) < 1.3)), c["night"])
    else:
        # Dawn: a hard line climbs the frame, night left above it as a thin edge
        line = 0.05 + 0.9 * ((st["clock"] / 64) % 1)
        add(rgb, st["dawn"] * alive * inside(np.abs(st["y"] - line) - 0.05, 0.01), c["rose"])
        # One gold lantern, going round the walk with amber on one side of it and sea on the other
        u = 1.5 + 1.5 * np.sin(st["lap"] * 0.7)
        one = where(stops, u)
        gap = along - u
        path = along >= 0
        weave = (along * 6 + st["clock"] / 4) % 1 < 0.5
        near = np.exp(-1.1 * np.abs(gap)) * (path & (np.abs(gap) < 1.0)) * f.knob["trail"]
        add(rgb, near * weave, c["amber"])
        add(rgb, near * ~weave, c["sea"])
        lamps = ((one, c["sun"]),)

    # The meeting: a sun opens from one point, amber skin outside, sea-green inside it
    if st["met"] < 24:
        m = st["met"]
        middle = where(stops, 1.5)
        d = far(xyz, middle)
        size = 3.9 * (1 - np.exp(-m / 5))
        fade = np.exp(-max(0.0, m - 8) / 5)
        add(rgb, 1.1 * fade * skin(d - size, 0.34), c["sun"])
        add(rgb, fade * skin(d - size * 0.68, 0.28), c["amber"])
        add(rgb, fade * skin(d - size * 0.4, 0.24), c["sea"])
    rgb *= s.light

    # The signals and the lamps themselves come last
    mute = s.hero_light * alive
    speak = max(st["open"])
    rgb *= 1 - 0.45 * speak
    for age, who, start in st["shells"]:
        d = far(xyz, start) - 0.3 - 4.4 * age
        tint = c["sun"] if together else (c["amber"], c["sea"])[who]
        add(rgb, mute * 0.8 * (1 - age) * skin(d, 0.13), tint)
    for i, (there, tint) in enumerate(lamps):
        shut = speak if together else st["open"][i]
        d = far(xyz, there)
        glow = 0.45 + 0.35 * st["step"] + 0.6 * shut
        add(rgb, mute * glow * inside(d - 0.45 - 0.45 * shut, 0.03), tint)
        add(rgb, mute * (0.35 + 0.65 * shut) * inside(d - 0.25, 0.03), c["sun"])
    np.clip(rgb, 0, 1, out=rgb)
