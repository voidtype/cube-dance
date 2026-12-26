"""Kronos eating the hours. Twelve bone slabs stand round an upright clock face, front to back
through the cube. A round shadow with a red-hot rim takes a bite out of the next one every
two bars, and a red second hand ticks over what's left. When the last hour has gone it's black.
The drop spits them back in furnace red, running anticlockwise: every stab wrenches the
wheel back a notch. Then the wheel tips over on its side, then splits into two halves that
grind against each other. The breakdown is one pale moon being gnawed down to a crescent,
and the second drop has a bone wheel and a red one crossed, only white where they cut.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Kronos", "artist": "HI-LO", "bpm": 126.0, "seconds": 287}
SWATCHES = {"bone": "#ffe6c0", "furnace": "#ff2200", "coal": "#8a0500", "molten": "#ff8a28"}
TAU = 2 * np.pi


def setup(cube):
    p = cube.xyz.astype(np.float32) / 1.3
    # Hours from 0 to 12 round each axis, with the cube's edges in the middle of an hour
    turn = [((np.arctan2(p[:, a], p[:, b]) / TAU * 12 + 0.5) % 12).astype(np.float32)
            for a, b in ((0, 1), (2, 0), (1, 2))]
    return {"hero": Hero("stab"), "score": Score(), "at": Place(cube), "p": p, "turn": turn, "ends": np.clip((np.abs(p[:, 2]) - 0.6) * 16, 0, 1), "gone": 0.0,
            "spin": 0.0, "goal": 0.0, "hit": 0.0, "eaten": 0.0, "ticks": 0, "roll": 0.0, "gulp": 0.0}


def teeth(hour, spin, width, every=1):
    """The hours as hard blocks. ``width`` is the lit part of each."""
    q = ((hour - spin) / every + 0.5) % 1.0 - 0.5
    return np.clip((width / 2 - np.abs(q)) * every * 14 + 0.5, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h, g, p = st["hero"], st["at"], st["p"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    hour, side, tip = st["turn"]
    if f.discontinuity:
        st.update(eaten=0.0, gone=0.0, ticks=0, hit=0.0, gulp=0.0)
    storm = s.storm if s.drops else 0.0
    calm = 0.0 if s.since < 24 else 1.0 - min(1.0, s.drive * 1.3)
    quiet = 1 - np.clip(1.6 * storm - 0.3, 0, 1)
    st["hit"] = 1.0 if h.note else st["hit"] * np.exp(-beats / 0.45)
    if ear.beat:
        st["ticks"] += 1
    if storm > 0.5 or calm > 0.4:
        st["gone"] = 0.0
    elif ear.beat:
        st["gone"] += 0.125 if not s.drops else 0.19

    if quiet > 0.01:
        moon = s.drops > 0 and calm > 0.4
        if moon:
            # The breakdown: a pale disc through the cube, gnawed from one side
            st["roll"] += beats / 32
            bite = min(1.0, s.calm / 118)
            a = st["roll"] * TAU * 0.5
            u, v = p[:, 0] * np.cos(a) + p[:, 2] * np.sin(a), p[:, 1]
            r = np.hypot(u, v)
            thick = np.abs(p[:, 2] * np.cos(a) - p[:, 0] * np.sin(a))  # a coin, not a tunnel
            disc = np.clip((1.10 - r) * 14, 0, 1) * np.clip((1.2 - thick) * 14, 0, 1)
            gap = np.hypot(u - 2.5 * (1 - bite) - 0.12, v - 0.35 * (1 - bite)) - 1.2
            left = disc * np.clip(gap * 14, 0, 1)
            rim = disc * np.clip(1.4 - np.abs(gap) / 0.055, 0, 1)
            rgb += c["bone"] * (left * quiet * alive * (0.34 + 0.45 * st["hit"] * h.level))[:, None]
            rgb += c["furnace"] * (rim * quiet * alive * 1.1)[:, None]
        else:
            # The clock: one hour gone every two bars of kick
            goal = min(11.6, st["gone"])
            if s.togo < 6:
                goal = 12.0
            st["eaten"] = min(st["eaten"], goal + 1)
            st["eaten"] += (goal - st["eaten"]) * (1 - np.exp(-beats / 0.35))
            e = st["eaten"]
            n = (np.floor(hour + 0.5) % 12)
            slab = teeth(hour, 0.0, 0.36) * st["ends"]
            now, part = int(e), e % 1.0
            slab *= n >= now
            # the bite comes in on the next one along the rim, round-mouthed
            q = (hour - now + 6) % 12 - 6
            deep = 1.0 - 0.5 * np.abs(p[:, 2])
            gap = q - (-0.55 + 0.95 * part) - 0.28 * deep
            here = n == now
            slab = np.where(here, slab * np.clip(gap * 14, 0, 1), slab)
            mouth = here * np.clip(1.5 - np.abs(gap) / 0.09, 0, 1) * (e < 11.9)
            beat = 0.30 + 0.55 * ear.thump
            rgb += c["bone"] * (slab * quiet * alive * beat)[:, None]
            rgb += c["furnace"] * (mouth * quiet * alive * 1.2)[:, None]
            # the second hand, and the mark it leaves on hours that are gone
            hand = (st["ticks"] % 12)
            q = np.abs((hour - hand + 6) % 12 - 6)
            tick = np.clip((0.13 - q) * 20, 0, 1) * (np.abs(p[:, 2]) > 0.86)
            rgb += c["furnace"] * (tick * quiet * alive * (0.25 + 0.95 * ear.thump))[:, None]
            # the stab lights the stumps of the hours already swallowed
            if now:
                stump = (n < now) * np.clip((0.09 - np.abs((hour + 0.5) % 1 - 0.5)) * 20, 0, 1)
                rgb += c["molten"] * (stump * st["hit"] * h.level * quiet * alive * 0.8)[:, None]

    if storm > 0.02:
        # Anticlockwise, dragged back by each stab
        if h.note:
            st["goal"] -= 1.0
        # The escaping tooth jumps on a backbeat. The other wheel keeps
        # turning under it as the low end pushes the gears out of mesh.
        if ear.snap:
            st["goal"] -= .48 if ear.beats // 8 % 2 else -.48
        st["goal"] -= beats * (0.16 + .22 * ear.rumble)
        st["spin"] += (st["goal"] - st["spin"]) * (1 - np.exp(-beats / 0.12))
        if st["goal"] < -120:
            st["goal"] += 120
            st["spin"] += 120
        k, spin = min(1.0, storm * 1.2) * alive, st["spin"]
        force = 0.62 + 0.40 * ear.thump + 0.45 * st["hit"]
        scene = int(s.scene) % 4
        second = s.drops >= 2
        # The first beat: spat back out one after the other, anticlockwise
        out = ((12 - hour) % 12 < 4 + 9 * s.since) if s.since < 1 else 1.0
        force = force + 0.5 * np.exp(-s.since / 1.5)
        if second and scene in (0, 2):
            a, b = teeth(hour, spin, 0.36, 2), teeth(side if scene == 0 else tip, -spin, 0.30, 3)
            both = a * b
            rgb += c["furnace"] * ((a - both) * out * force * k)[:, None]
            rgb += c["coal"] * ((b - both) * out * 0.8 * k)[:, None]
            rgb += c["bone"] * (both * out * k * (0.75 + 0.5 * st["hit"]))[:, None]
        elif scene == 0:
            a = teeth(hour, spin, 0.21 + .21 * ear.rumble, 2) * st["ends"]
            hot = teeth(hour, spin - .22 * ear.air, 0.10, 2) * st["ends"]
            rgb += c["furnace"] * (a * out * force * k)[:, None]
            rgb += c["molten"] * (hot * out * k * (0.3 + 0.9 * st["hit"]))[:, None]
        elif scene == 1:
            # over on its side: three great blocks, one of them bone
            a, one = teeth(side, spin, 0.42, 4), teeth(side, spin, 0.42 / 3, 12)
            rgb += c["furnace"] * (a * (1 - one) * force * k)[:, None]
            rgb += c["bone"] * (one * k * (0.55 + 0.5 * st["hit"]))[:, None]
        elif scene == 2:
            # two halves grinding: the front runs back, the back runs on
            face = p[:, 2] > 0
            a = np.where(face, teeth(hour, spin, 0.42, 3), teeth(hour, -spin, 0.42, 3)) * (np.abs(p[:, 2]) > 0.3)
            rgb += (np.where(face[:, None], c["furnace"], c["coal"])) * (a * force * 1.1 * k)[:, None]
        else:
            # the mouth shuts: a black sickle runs round a red face, against the wheel
            a = teeth(tip, spin, 0.5, 2)
            jaw = np.abs((tip + spin * 0.5) % 12 - 6)
            rgb += c["furnace"] * (a * np.clip((jaw - 2.6) * 6, 0, 1) * force * k)[:, None]
            rgb += c["bone"] * (np.clip(1.5 - np.abs(jaw - 2.5) / 0.09, 0, 1) * k * 0.9)[:, None]
    rgb *= max(s.light, 0.0)
