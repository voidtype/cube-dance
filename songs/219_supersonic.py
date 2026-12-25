"""A jet that breaks the sound barrier.

On the ground it's instruments: an amber horizon that banks round the frame, a needle that
steps up two opposite posts as solid blue bars, runway lamps running away in pairs, red and green lamps on the wingtips.
In the breakdown it climbs, thin blue cloud decks falling past while the shock squeezes in.
At the barrier there's silence. Then the boom, which is always two bangs: a white cone-shaped
shock and a hot one behind it, with black between them, crossing from the corner the jet is in.
The bass is the afterburner. It burns out of one corner down the three edges that meet there,
as long as the bass is loud, broken into shock diamonds. The first drop has one engine, which
jinks to a new corner every bar, flames out when the bass stops, and relights with another bang.
The second has two, on opposite corners, firing in turn, and their shocks turn violet where they
cross. The third is the aircraft itself: a thick white delta slams through the black, the burners
run blue, and they jink twice as fast. Every bass note throws a hard white shock diamond down
the edges, and wherever the wing cuts a flame the metal goes white.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, skin, slab, turned

API = 1
SONG = {"title": "Supersonic", "artist": "Friction", "bpm": 174, "seconds": 224}
SWATCHES = {"shock": "#dcecff", "blue": "#2456ff", "violet": "#7a30ff", "burn": "#ff5a08",
            "red": "#ff0a14", "green": "#00ff50", "amber": "#ff9a10"}
KNOBS = {"burner": Knob(1.0, 0.0, 1.5), "bank": Knob(1.0, 0.2, 2.0)}
PADS = {"boom": Pad("fire", "shock"), "afterburner": Pad("hold", "burn")}
JINKS = (0, 3, 5, 6, 1, 7, 2, 4)  # the corner the engine is in, bar by bar


def setup(cube):
    at = Place(cube)
    shock = []
    for c in np.asarray(cube.corner_xyz):
        axis = -c / np.linalg.norm(c)
        p = cube.xyz - c
        a = p @ axis
        r = np.linalg.norm(p - a[:, None] * axis, axis=1)
        way = a + 0.9 * r  # a cone swept back from the nose
        shock.append((way / way.max()).astype(np.float32))
    runway = [cube.route(a, b) for a, b in ((0, 1), (4, 5))]
    return {"hero": Hero("bass"), "score": Score(), "at": at, "shock": shock, "runway": runway,
            "xyz": cube.xyz.astype(np.float32), "booms": [], "roll": 0.0, "flow": 0.0, "climb": 0.0,
            "darts": [], "lull": 0.0, "relit": 99.0, "needle": 0.1, "aim": 0.1, "long": 0.0, "fire": 0.0, "side": 0, "wing": 0.0, "lamp": 0, "count": 0, "hush": 1.0, "run": 9.0}


def plume(gap, length, flow, full=0.0):
    """The burner along the edges out of a corner: how bright, and how hot."""
    core = np.clip((length - gap) * 14, 0, 1)
    d = np.abs((gap * 5.5 - flow) % 1.0 - 0.5) * 2
    knots = np.maximum(0.10 + 0.90 * np.clip((d - 0.28) * 5, 0, 1), full)  # full: one unbroken flame
    return core * knots, np.clip(1 - gap / max(length, 0.05), 0, 1)


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["booms"].clear()
        st["darts"].clear()
        st.update(lull=0.0, relit=99.0, needle=0.1, aim=0.1, run=9.0, long=0.0)
    alive = min(1.0, 3 * f.energy)
    twin = s.drops >= 2
    storm, calm = s.storm, 1 - s.drive
    ground = (1 - storm) * alive
    mach = s.drops >= 3 and storm > 0.3  # the last flight: blue burners, faster turns
    # each drop starts from its own corner
    corner = JINKS[(max(0, ear.beats - s._began) // (2 if mach else 4) + 3 * s.drops) % 8]
    # The bass can stop inside a chorus. That's a flameout, and it relights with a bang.
    relight = st["lull"] > 4 and ear.beat and ear.rumble > 0.45 and storm > 0.2 and 8 < s.since < 48
    st["lull"] = st["lull"] + beats if ear.drive < 0.4 and ear.rumble < 0.3 else 0.0 if ear.beat and ear.rumble > 0.3 else st["lull"]
    st["relit"] = 0.0 if relight else min(99.0, st["relit"] + beats)
    # 0 on the ground, 1 when the climb has left it behind
    up = alive * min(1.0, max(0.0, s.calm - 4) / 8) * (1 - storm)
    near = np.clip(1 - s.togo / 32, 0, 1) if s.togo < 90 else 0.5 + 0.5 * np.sin(st["climb"] * 0.8)
    st["roll"] += beats * f.knob["bank"] * (0.05 + 0.05 * storm)
    st["flow"] += beats * (0.35 + 1.3 * h.level)
    st["climb"] += beats / 8 * (1 + 2 * (near if s.togo < 90 else 0))

    # --- instruments ---------------------------------------------------------
    if ground > 0.02:
        tilt = 0.55 * np.sin(st["roll"] * 1.3)
        p = turned(st["xyz"], yaw=0.6 * st["roll"], roll=tilt, at=(0, 0.45 * np.sin(0.7 * st["roll"]), 0))
        rgb += c["amber"] * (inside(slab(p, 0.09)) * ground * (1 - up))[:, None]
        # the altimeter needle climbs one post, a notch at every snare
        if ear.snap:
            st["aim"] = st["aim"] + 0.125 if st["aim"] < 0.9 else 0.4 if s.drive > 0.4 else 0.1
        st["needle"] += (st["aim"] - st["needle"]) * (1 - np.exp(-beats / 0.12))
        post = g.post & (g.quarter % 2 == 0)  # opposite posts, so every side sees one
        rgb += c["shock"] * (post * (np.abs(g.up - st["needle"]) < 0.05) * ground)[:, None]
        rgb += c["blue"] * (post * (g.up < st["needle"] - 0.08) * 0.8 * ground)[:, None]
        # runway lamps
        if ear.beat and s.drive > 0.4:
            st["run"] = 0.0
        st["run"] += beats
        for idx, along in st["runway"]:
            lamp = (np.abs(along - st["run"] * 1.1) < 0.09) * ground * s.drive * (1 - up)
            rgb[idx] += c["shock"] * lamp[:, None]
    # --- the climb: cloud decks falling, and the shock closing in ----------------
    if calm > 0.3 and s.calm > 4:
        deck = (g.up + st["climb"] + 0.05 * np.sin(3 * g.x + st["climb"])) % 1.0
        rgb += c["blue"] * ((deck < 0.10) * 0.85 * up)[:, None]
        rgb += c["violet"] * ((np.abs(deck - 0.5) < 0.02) * 0.6 * up)[:, None]
        wall = 0.95 - 0.75 * near
        rgb += c["shock"] * (np.clip(1.5 - np.abs(st["shock"][6] - wall) / 0.02, 0, 1) * up * (0.25 + 0.6 * near))[:, None]

    # --- wingtips, red to port and green to starboard ----------------------------
    if ear.snap:
        st["lamp"] ^= 1
    blink = max(ear.crack, 0.12) * alive
    for k, (tip, name) in enumerate((((corner ^ 4), "red"), ((corner ^ 3), "green"))):
        rgb += c[name] * ((g.gaps[:, tip] < 0.10) * blink * (1.0 if k == st["lamp"] else 0.15))[:, None]

    # --- the delta wing ----------------------------------------------------------
    wing = None
    slam = float(np.exp(-s.since / 3)) if mach else 0.0
    if storm > 0.2 and (mach or s.scene % 2 == 1 or twin and s.scene % 4 != 0):
        st["wing"] = 0.35 if mach and s.drop else st["wing"] + beats * f.knob["bank"] * (np.pi / 8)
        p = turned(st["xyz"], yaw=0.4 * st["wing"], roll=st["wing"])
        sheet = np.maximum(np.abs(p[:, 1]) - 0.11 - 0.26 * slam, np.abs(p[:, 0]) - 0.62 * (p[:, 2] + 1.9))
        wing = inside(sheet)
        rgb += (c["blue"] if mach or not twin else c["violet"]) * (wing * storm * 0.9)[:, None]

    st["count"] = 0 if s.drop else st["count"] + ear.beat
    # --- the boom ------------------------------------------------------------------
    if s.drop or relight or f.pad["boom"].pressed:
        st["booms"] = [[0.0, corner, 1.0]] + ([[0.0, corner ^ 7, 1.0]] if twin else [])
        st["darts"].clear()
    elif storm > 0.5 and ear.beat and s.since > 3 and st["count"] % (4 if s.since < 14 else 8 if twin else 16) == 0:
        st["booms"] = st["booms"][-1:] + [[0.0, corner, 0.6]]
    # At the barrier the sound goes: two beats of black, with only the needle hard against its stop
    hush = 0.0 if s.togo < 2 and s.since > 8 else 1.0
    st["hush"] += (hush - st["hush"]) * (1 - np.exp(-beats / (0.08 if hush < st["hush"] or s.since < 2 else 0.6)))
    rgb *= s.light * st["hush"]
    if s.togo < 2 and s.since > 8:
        rgb += c["shock"] * (g.post * (g.quarter % 2 == 0) * (g.up > 0.76) * alive)[:, None]
    ahead, behind, between, met = 0.0, 0.0, 1.0, 0.0
    for boom in st["booms"]:
        boom[0] += beats
        way, age = st["shock"][boom[1]], boom[0]
        first, second = age / 3.2 + 0.20, age / 3.2 - 0.16
        if boom[2] == 1.0:
            between = between * (way < second)  # nothing but the shock
        w = 0.03 + (0.06 + 0.09 * np.exp(-2 * age)) * boom[2]  # it lands wide and sharpens
        one, two = np.abs(way - first) < w, np.abs(way - second) < w
        ahead = np.maximum(ahead, one * boom[2])
        behind = np.maximum(behind, two * boom[2])
        met = met + (one | two)
    if st["booms"]:
        rgb *= np.asarray(between, np.float32).reshape(-1, 1)
        cross = (np.asarray(met) > 1)[:, None]  # two shocks meeting
        rgb += np.where(cross, c["violet"] * 1.3, ahead[:, None] * c["shock"] * 1.2 + behind[:, None] * c["burn"] * 1.2)
    if slam > 0.05 and wing is not None:  # the aircraft, straight through the black
        rgb += c["shock"] * (wing * min(1.0, 2.2 * slam))[:, None]
    st["booms"] = [b for b in st["booms"] if b[0] < 4.2]

    # --- the afterburner -------------------------------------------------------------
    if h.note:
        st["fire"] = 1.0
        st["side"] ^= 1
        if storm > 0.4 and min(s.since, st["relit"]) > 2:
            st["darts"] = st["darts"][-2:] + [[0.0, corner ^ 7 if twin and st["side"] else corner]]
    st["fire"] *= np.exp(-beats / 0.35)
    held = f.pad["afterburner"].held
    push = max(h.level * (0.25 + 0.75 * storm) * (1 if s.drive > 0.4 or storm > 0.3 else 0.5), 1.2 * held)
    goal = push * (1 + 0.35 * max(storm, held)) * (0.55 + 0.40 * h.pitch + 0.2 * st["fire"])
    st["long"] += (goal - st["long"]) * (1 - np.exp(-beats / (0.06 if goal > st["long"] else 0.3)))
    engines = [(corner, 1.0)]
    if twin and storm > 0.3:
        engines = [(corner, 1.0 if st["side"] else 0.6), (corner ^ 7, 0.6 if st["side"] else 1.0)]
    if held > 0.02:  # the pad opens both engines, whatever the song is doing
        engines = [(corner, 1.0), (corner ^ 7, 1.0)]
    for at, share in engines:
        reach = st["long"] * share * min(1.0, max(held, 0.12 + 0.3 * min(s.since, st["relit"])))  # it lights up behind the shock
        if held:
            reach = min(reach, 0.82)  # only the three edges at each engine, the other six stay dark
        idx = np.flatnonzero(g.gaps[:, at] < reach + 0.05)
        lit, hot = plume(g.gaps[idx, at], reach, st["flow"], held)
        blend = np.clip(hot * 2.2 - 1.1, 0, 1)[:, None]
        tip, body = (c["violet"], c["blue"]) if mach and s.scene % 2 == 0 else (c["red"], c["burn"])
        cool = body + (tip - body) * np.clip(1 - 3.5 * hot, 0, 1)[:, None]
        tone = cool * (1 - blend) + (0.6 * c["shock"] + 0.4 * c["violet"]) * blend
        if wing is not None:  # the wing cuts the flame: white metal
            blend = np.maximum(blend, wing[idx, None])
            lit = np.maximum(lit, 0.8 * wing[idx] * (g.gaps[idx, at] < reach))
        power = (0.9 + 0.5 * st["fire"]) * f.knob["burner"] * max(alive * s.hero_light * st["hush"], held)
        rgb[idx] = rgb[idx] * (1 - 0.8 * max(st["hush"], held)) + tone * (lit * power)[:, None]
    # each bass note throws a shock diamond down the edges, on the last flight right across the cube
    far = 1.75 if mach else 1.0
    for dart in st["darts"]:
        dart[0] += beats / 1.6
        band = (np.abs(g.gaps[:, dart[1]] - dart[0]) < 0.04) & (g.gaps[:, dart[1]] < far)
        rgb[band] = c["shock"] * 1.1 * alive * s.hero_light * st["hush"]
    st["darts"] = [d for d in st["darts"] if d[0] < far + 0.05]
    f.light("afterburner", c["burn"], 0.2 + 0.8 * h.level)
