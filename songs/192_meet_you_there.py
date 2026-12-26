"""Two lanterns, amber and sea-green, stand on opposite hills: two far corners of the cube.
They signal. Each clear note opens one shutter and sends a runner of its light along the frame to
the other, which lights up as it arrives and answers on the next note. On the drop both throw
their beams at once, each lighting the other's hill, and the beams widen until they cross in rose.
Then they set off, a footfall on each kick, leaving stepping stones. Every eight bars they are on
new hills and a little closer, and they look for each other another way: turning sheets of light,
only runners in the dark, rings that step outwards on the beat and cross in rose, beams again.
In the breakdown they've lost each other: one lamp at a time sweeps a searchlight, the other is an
ember, and calls go out as bare rings that nobody answers. On the second drop they meet: a solid
gold sun lands on one point, half the cube still black, amber on one flank and sea-green on the
other. It hollows out into rings, and from then on they walk as one gold lantern with a
two-coloured trail that gets longer, under a hard dawn line that climbs the frame.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, inside

API = 1
CROWD_TURN = 1  # its best side faces the crowd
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
            "shells": [], "runs": [], "clock": 0.0, "met": 99.0, "step": 0.0, "lap": 0.0, "dawn": 0.0, "one": False, "off": False, "still": 0.0, "since": 0.0, "apart": 0.0}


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
        st["shells"], st["runs"], st["open"] = [], [], [0.0, 0.0]
        st.update(gone=0.0, go=0.0, met=99.0, dawn=0.0, lap=0.0, one=False, off=False, still=0.0, since=0.0, apart=0.0, scene=0)
    st["clock"] += beats
    st["met"] += beats
    # Apart: a verse if the deck knows, or no beat for a while. A long time apart earns the meeting.
    song = f.track if f.track and f.track.phrase else None
    st["still"] = 0.0 if s.drive > 0.4 else st["still"] + beats
    lost = song.phrase.kind not in ("chorus", "intro") if song else st["off"] and st["still"] > 12
    st["since"] += beats
    st["apart"] += beats * lost
    met = s.drop and (st["one"] or st["apart"] > 40)
    away = s.drop and not met
    if met or f.pad["meet"].pressed:
        st["met"] = 0.0
    if s.drop:
        st["runs"], st["shells"] = [], []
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
    path = along >= 0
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

    # Notes: one calls, the other answers. Runners go along the frame, or bare rings when nobody's there.
    if h.note or f.pad["signal"].pressed:
        st["turn"] ^= 1
        who = int(st["clock"] // 8) % 2 if lost and not together else st["turn"]
        st["open"][who] = 1.0
        if raging or together:
            st["runs"] = st["runs"][-5:] + [[0.0, st["turn"]]]
        else:
            st["shells"] = st["shells"][-1:] + [[0.0, who, (a, b)[who].copy()]]
    for i in (0, 1):
        st["open"][i] *= np.exp(-beats / (3.0 if h.on and i == st["turn"] else 0.9))
    for shell in st["shells"]:
        shell[0] += beats / 6
    st["shells"] = [q for q in st["shells"] if q[0] < 1]
    for run in st["runs"]:
        run[0] += beats / 4
        if run[0] >= 1 and not together:
            st["open"][1 - run[1]] = max(st["open"][1 - run[1]], 0.7)
    st["runs"] = [q for q in st["runs"] if q[0] < 1]
    alive = min(1.0, 4 * f.energy)

    st["dawn"] += ((1.0 if together else 0.0) - st["dawn"]) * (1 - np.exp(-beats / 24))
    if not together:
        # Stepping stones behind each of them
        stones = ((along * 9) % 1 < 0.5) & (along >= 0)
        if raging:
            for on, tint, back in ((along < ua, c["amber"], ua - along), (along > ub, c["sea"], along - ub)):
                add(rgb, (stones & on) * f.knob["trail"] * (0.3 + 0.7 * np.exp(-3 * np.abs(back))), tint)
        if raging:
            # Each eight bars they look for each other another way
            since, look = st["since"], scene % 4
            sway = np.array([1.0, 0.0, -1.0]) * np.sin(st["clock"] * np.pi / 8)
            one = None
            if look == 0:
                # Beams: at once on the drop, each lighting the other's hill, then wider until they cross
                first = np.exp(-max(0.0, since - 6) / 4) if scene == 0 else 0.0
                show = max(first, 0.5 + 0.2 * st["step"])
                spread = 0.52 + 0.24 * np.clip((since - 2) / 5, 0, 1) if first > 0.5 else 0.4
                sway *= 0.9 * min(1.0, since / 8)
                one, two = beam(xyz, a, b + sway, spread), beam(xyz, b, a - sway, spread)
            elif look == 1:
                # Sheets of light turning about each lamp
                show, way = 0.75 + 0.25 * st["step"], st["clock"] * np.pi / 16
                n = np.array([np.cos(way), 0.55, np.sin(way)], np.float32) / 1.14
                m = np.array([np.sin(way), -0.55, np.cos(way)], np.float32) / 1.14
                one = inside(np.abs((xyz - a.astype(np.float32)) @ n) - 0.17, 0.02)
                two = inside(np.abs((xyz - b.astype(np.float32)) @ m) - 0.17, 0.02)
            elif look == 3:
                # Rings that step outwards on the beat
                show, size = 0.65 + 0.35 * st["step"], 0.9 + 0.32 * int(since % 8)
                one, two = (inside(np.abs(far(xyz, q) - size) - 0.17, 0.02) for q in (a, b))
            if one is not None:
                show *= f.knob["beams"]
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
            add(rgb, 0.4 * alive * (stones & (np.abs(along - (0 if who == 0 else 3)) < 1.3)), c["night"])
    else:
        # Dawn: a hard line climbs the frame, night left above it as a thin edge
        line = 0.05 + 0.9 * ((st["clock"] / 64) % 1)
        add(rgb, st["dawn"] * alive * inside(np.abs(st["y"] - line) - 0.035 - 0.02 * st["step"], 0.004), c["rose"])
        # One gold lantern, going round the walk with amber on one side of it and sea on the other
        u = 1.5 + 1.5 * np.sin(st["lap"] * 0.7)
        one = where(stops, u)
        gap = along - u
        weave = (along * 6 + st["clock"] / 4) % 1 < 0.5
        reach = min(2.4, 0.8 + 0.5 * scene)  # the longer they walk together, the longer the trail
        near = np.exp(-0.7 * np.abs(gap)) * (path & (np.abs(gap) < reach)) * f.knob["trail"]
        add(rgb, near * weave, c["amber"])
        add(rgb, near * ~weave, c["sea"])
        lamps = ((one, c["sun"]),)
        if scene >= 1:
            # Their two rings are still there, stepping out of one lamp now, gold where they cross
            low = one * np.array([1.0, -1.0, 1.0])
            size, show = 0.9 + 0.3 * int(st["since"] % 8), 0.45 + 0.4 * st["step"]
            first, second = (inside(np.abs(far(xyz, q) - size) - 0.13, 0.02) for q in (one, low))
            both = first * second
            add(rgb, show * (first - both), c["amber"])
            add(rgb, show * (second - both), c["sea"])
            add(rgb, 1.2 * show * both, c["sun"])

    # The meeting: a solid sun lands on one point, a flank of each colour, then hollows into rings
    if st["met"] < 24:
        m = st["met"]
        middle = where(stops, 1.5)
        d = far(xyz, middle)
        size = 1.9 + 2.8 * (1 - np.exp(-max(0.0, m - 1) / 6))
        hole = size * (1 - np.exp(-max(0.0, m - 1) / 1.6)) * 0.88
        fade = np.exp(-max(0.0, m - 8) / 4)
        side = (xyz - middle.astype(np.float32)) @ (stops[1] - stops[2]).astype(np.float32) > 0
        rgb *= 1 - fade  # nothing else while it lands
        add(rgb, 1.1 * fade * inside(np.maximum(d - size, hole - d), 0.02), c["sun"])
        flank = fade * inside(np.abs(d - size - 0.3) - 0.2, 0.02)
        add(rgb, flank * side, c["amber"])
        add(rgb, flank * ~side, c["sea"])
        if m > 4:
            inner = fade * inside(np.abs(d - hole * 0.6) - 0.15, 0.02)
            add(rgb, inner * side, c["amber"])
            add(rgb, inner * ~side, c["sea"])
    rgb *= s.light

    # The signals and the lamps themselves come last
    mute = s.hero_light * alive
    speak = max(st["open"])
    rgb *= 1 - 0.45 * speak
    for age, who, start in st["shells"]:
        d = far(xyz, start) - 0.5 - 4.0 * age
        add(rgb, mute * 0.75 * (1 - age) * inside(np.abs(d) - 0.1, 0.02), (c["amber"], c["sea"])[who])
    for age, who in st["runs"]:
        # A runner: a hard dash with a white-hot head, from one lamp to the other
        if together:
            head, ahead = u + (1 - 2 * who) * 2.2 * age, 1 - 2 * who
        else:
            head, ahead = (ua + (ub - ua) * age, 1) if who == 0 else (ub - (ub - ua) * age, -1)
        back = (head - along) * ahead
        dash = path & (back > 0) & (back < 0.34)
        rgb[dash] *= 0.15
        add(rgb, mute * (dash & (back > 0.12)), (c["amber"], c["sea"])[who])
        add(rgb, mute * (dash & (back <= 0.12)), c["sun"])
    hunter = int(st["clock"] // 8) % 2
    for i, (there, tint) in enumerate(lamps):
        shut = speak if together else st["open"][i]
        d = far(xyz, there)
        ember = 0.3 if lost and not together and i != hunter else 1.0
        glow = ember * (0.45 + 0.35 * st["step"] + 0.6 * shut)
        add(rgb, mute * glow * inside(d - (0.45 + 0.45 * shut) * (0.4 + 0.6 * ember), 0.03), tint)
        add(rgb, mute * ember * (0.35 + 0.65 * shut) * inside(d - 0.25, 0.03), c["sun"])
    np.clip(rgb, 0, 1, out=rgb)
