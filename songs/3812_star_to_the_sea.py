"""Bringing a star down to the sea. A brilliant champagne star hangs on a top corner over a broken line of
midnight blue water. A brass sextant arm, hinged on the far waterline, clicks round one notch a beat: it stands
up as two posts, tips over as two points on the roof, finds the star, and lowers it down its post while its
glitter path grows across the water. Each time it touches, the ring lights once and the next star is on another
side. At the drop the star kisses the horizon and its light runs round all four sides in one bright waterline.
Then the sea keeps the light: pillars, a rolling ship's horizon, two arms sweeping, a fix taken at each corner.
At the second drop the light also goes back up, one star for each post."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 2  # its best side faces the crowd
SONG = {"title": "Starlight (Original Version)", "artist": "The Supermen Lovers, Mani Hoffman", "bpm": 127.5,
        "seconds": 364}
SWATCHES = {"star": "#ffe9b8", "brass": "#e07a10", "sea": "#0c2cd0", "deep": "#1a1070"}
KNOBS = {"sea": Knob(1.0, 0.2, 1.5), "arm": Knob(1.0, 0.2, 1.5)}
PADS = {"kiss": Pad("fire", "star")}
H = 1.3


def setup(cube):
    x, y, z = cube.xyz.astype(np.float32).T
    g = Place(cube)
    sides = []
    # Four bearings: the hinge is on one bottom side, the star on a post of the side across
    for ax, az in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        away = H - (x * ax + z * az)          # metres from the hinge side
        r = np.hypot(away, y + H)
        aside = x * az - z * ax               # along the hinge
        sides.append({"r": r, "elev": np.arctan2(y + H, away), "away": away, "aside": aside,
                      "hinge": r < 0.16, "corner": (-H * ax + H * az, -H * az - H * ax)})
    low = y < -H + 0.16
    # Once round the bottom, 0 to 4 edges
    a, b = np.clip(x, -H, H) / 2.6 + 0.5, np.clip(z, -H, H) / 2.6 + 0.5
    gap = np.stack((1 - b, 1 - a, b, a))      # to the sides z+, x+, z-, x-
    side = gap.argmin(axis=0)
    ring = side + np.choose(side, (a, 1 - b, 1 - a, b))
    rng = cube.rng
    spots = cube.xyz[rng.choice(np.flatnonzero(y > 0.1), 9, replace=False)]
    small = np.stack([np.linalg.norm(cube.xyz - p, axis=1) < 0.07 for p in spots])
    return {"hero": Hero("voice", 350, 1300), "score": Score(), "at": g, "x": x, "y": y, "z": z, "sides": sides,
            "low": low, "ring": ring.astype(np.float32), "small": small, "twinkle": np.zeros(9),
            "elev": np.pi / 2, "goal": np.pi / 2, "clicks": 0, "turn": 0, "rest": 0.0, "kiss": 99.0, "from": 0.0,
            "flare": 0.0, "found": 0.0, "wave": 0.0, "sway": 0.0, "pump": 0.0, "tick": 0.0, "two": 0, "was": 0.0}


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(elev=np.pi / 2, goal=np.pi / 2, clicks=0, rest=0.0, kiss=99.0, flare=0.0, was=0.0)
    alive = min(1.0, 3.5 * f.energy)
    big = float(np.clip((s.storm - 0.6) / 0.25, 0, 1)) if s.drops else 0.0
    x, y, z = st["x"], st["y"], st["z"]

    def add(name, amount, where=None):
        if where is None:
            rgb[:] += c[name] * amount[:, None]
        else:
            rgb[where] += c[name] * amount[:, None]

    def ease(name, to, slow):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / slow))

    st["pump"] = 1.0 if ear.beat else st["pump"] * np.exp(-beats / 0.4)
    st["flare"] = 1.0 if h.note else st["flare"] * np.exp(-beats / 0.5)
    st["found"] *= np.exp(-beats / 0.8)
    st["tick"] *= np.exp(-beats / 0.25)
    st["kiss"] += beats
    st["wave"] += beats * (0.25 + 0.35 * big)
    st["sway"] += beats / 8

    # --- the sextant: one notch a beat, 32 from upright to the horizon ---------------
    if st["was"] > 0.5 and big <= 0.5:        # out of a chorus: a new sight
        st.update(turn=st["turn"] + 1, clicks=0, elev=np.pi / 2, rest=0.0)
    st["was"] = big
    if s.drop or f.pad["kiss"].pressed:
        st.update(kiss=0.0, clicks=32, elev=0.0)
        st["from"] = 0.0
    if ear.beat and alive > 0.2 and big < 0.5:
        st["two"] += 1
        if st["clicks"] >= 32:
            st["rest"] += 1
            if st["rest"] >= 6 and s.togo > 8:
                st.update(turn=st["turn"] + 1, clicks=0, elev=np.pi / 2, rest=0.0)
        else:
            st["clicks"] += 1
            st["tick"] = 1.0
            if st["clicks"] == 16:
                st["found"] = 1.0
            if st["clicks"] == 32 and s.togo > 8:
                st["kiss"] = 0.0
                st["rest"] = 0.0
    if s.togo < 16.5 and big < 0.5:           # the deck says when: touch exactly on the drop
        st["clicks"] = int(np.clip(32 - np.ceil(s.togo - 0.1), 16, 31))
    st["goal"] = np.pi / 2 * (1 - st["clicks"] / 32)
    ease("elev", st["goal"], 0.07)
    view = st["sides"][st["turn"] % 4]
    elev, near_drop = st["elev"], float(np.clip(s.togo / 16, 0, 1)) if s.togo < 16 else 1.0
    calm = (1 - big) * alive
    world = calm * (0.35 + 0.65 * near_drop)

    # --- the sea: a broken level line, never a wash ------------------------------------
    low, ring = st["low"], st["ring"]
    ripple = np.sin(np.pi * 4 * ring[low] + 2.2 * np.sin(st["wave"] * 2)) + 0.6 * np.sin(np.pi * 6 * ring[low] - 5 * st["wave"])
    dash = np.clip((ripple - 0.25) * 5, 0, 1)
    add("sea", dash * k["sea"] * world * (0.35 + 0.5 * st["pump"] * s.drive), low)

    if calm > 0.02:
        # The arm: a sheet from the hinge, seen where it cuts the frame
        off = np.abs(view["elev"] - elev) * view["r"]
        arm = np.clip(2.2 - off / 0.045, 0, 1) * (view["r"] > 0.3)
        add("brass", arm * k["arm"] * world * (0.6 + 0.6 * st["tick"]))
        add("brass", np.full(int(view["hinge"].sum()), 0.28 * world), view["hinge"])
        # The scale it has passed, a mark every four notches, winking on the backbeat
        if st["two"] > 32:
            mark = np.abs((view["elev"] / (np.pi / 16) + 0.5) % 1.0 - 0.5) * (np.pi / 16) * view["r"] < 0.03
            mark &= (view["elev"] > elev + 0.03) & (view["r"] > 0.5)
            add("brass", mark * world * (0.13 + 0.6 * ear.crack))
        # Faint stars answer the snares, more with each sight taken
        many = min(9, 3 * (st["turn"] % 4))
        if ear.snap and many:
            st["twinkle"][int(f.cube.rng.integers(many))] = 1.0
    st["twinkle"] *= np.exp(-beats / 1.2)
    if calm > 0.02 and st["twinkle"].max() > 0.05:
        add("star", (st["twinkle"] @ st["small"]) * 0.7 * world)

    # --- the light runs round the water --------------------------------------------------
    kiss = st["kiss"]
    if kiss < 7 or big > 0.02:
        here = (ring[low] - st["from"]) % 4
        front = kiss * 2.0
        lit = np.clip((front - here) * 8, 0, 1)
        head = np.clip(1 - np.abs(front - here) / 0.35, 0, 1)
        after = np.exp(-max(0.0, kiss - 2) / 1.5)
        glow = big * (0.75 + 0.35 * st["pump"]) + (1 - big) * 0.7 * after * alive
        # Crests lap the ring, two of them, a side a beat
        crest = np.clip(1 - np.abs((here - 1.0 * s.since if s.since < 900 else here) % 2.0 - 1.0) / 0.35, 0, 1)
        add("star", lit * glow * (0.55 + 0.6 * crest * big) + 1.3 * head * (kiss < 2.4), low)

    # --- after the drop -----------------------------------------------------------------------
    if big > 0.02:
        scene = (s.scene + (s.drops > 1)) % 4
        t = s.since
        if t < 4 and s.drops > 1:             # the second time every post sends one up
            star = np.clip(1.6 - np.abs(y - (-H + 2.6 * min(1.0, t / 2))) / 0.16, 0, 1) * g.post
            add("star", star * 1.3 * big)
        if scene == 0:                        # light standing on the water, a post at a time
            turn = (ear.beats % 4 == g.quarter) | ((ear.beats + 2) % 4 == g.quarter)
            top = -H + 2.5 * (0.25 + 0.75 * st["pump"])
            pillar = np.clip((top - y) / 0.06, 0, 1) * (g.post | g.corner) * turn * (y > -H + 0.16)
            add("star", pillar * big * (0.55 + 0.55 * st["pump"]))
            tip = np.clip(1.5 - np.abs(y - top) / 0.07, 0, 1) * g.post * ~turn
            add("sea", tip * big)
        elif scene == 1:                      # the ship rolls and the horizon tips
            tilt = 0.75 * np.sin(2 * np.pi * st["sway"])
            level = y - tilt * x - 0.5 * np.cos(2 * np.pi * st["sway"]) * z
            line = np.clip(1.6 - np.abs(level) / 0.14, 0, 1)
            add("star", line * big * (0.8 + 0.4 * st["pump"]))
            add("sea", ((level < -0.1) & (level > -0.75) & ~low) * big * (0.55 + 0.45 * ear.rumble))
        elif scene == 2:                      # two arms, hinged on opposite sides
            step = (ear.beats % 8 + 1) / 8 * np.pi / 2
            ease("goal", step, 0.08)
            sweep = step if ear.beats // 8 % 2 else np.pi / 2 - step
            ease("elev", sweep, 0.08)
            for i in (0, 2):
                v = st["sides"][(st["turn"] + i) % 4]
                arm = np.clip(2.2 - np.abs(v["elev"] - st["elev"]) * v["r"] / 0.09, 0, 1) * (v["r"] > 0.3)
                add("brass", arm * big * (0.8 + 0.5 * st["pump"]))
        else:                                 # a fix: three lines cross where we are
            at = (0, 3, 5, 6, 7, 4, 2, 1)[ear.beats // 2 % 8]
            far = g.gaps[:, at]
            here = np.minimum.reduce([np.abs(f.cube.xyz - f.cube.corner_xyz[at])[:, [i, j]].max(axis=1)
                                      for i, j in ((0, 1), (0, 2), (1, 2))])
            out = 0.25 + 0.75 * min(1.0, (ear.beats % 2 + 1 - st["pump"]) / 1.2)
            add("brass", ((here < 0.17) & (far < out)) * big * 0.85)
            add("star", np.clip(1.5 - far / 0.13, 0, 1) * big * (0.6 + 0.7 * st["pump"]))
    rgb *= s.light if big < 0.5 else max(s.light, 0.0)

    # --- the star, last and brightest -------------------------------------------------------
    if calm > 0.02:
        hang = min(np.pi / 4, max(elev, 0.0))
        up = -H + 2.6 * np.tan(hang)
        cx, cz = view["corner"]
        dx, dy, dz = x - cx, y - up, z - cz
        gap = np.sqrt(dx * dx + dy * dy + dz * dz)
        shake = 1 + 0.12 * np.sin(23 * f.t) * np.sin(7.3 * f.t)
        loud = 0.5 + 0.5 * h.level
        size = (0.24 + 0.07 * st["flare"] + 0.10 * st["found"]) * shake
        core = np.clip(1.6 - gap / size, 0, 1)
        # Four spikes that lengthen with each note
        reach = 0.55 + 0.75 * st["flare"] * loud + 0.8 * st["found"]
        spike = np.clip(1 - gap / reach, 0, 1) ** 1.5
        show = max(s.hero_light, 0.45) * alive * (1 - big)
        if st["clicks"] >= 32 and kiss > 2:
            show *= np.exp(-(kiss - 2) / 1.5)
        rgb *= (1 - 0.85 * np.clip(core + spike, 0, 1) * show)[:, None]
        add("star", (1.25 * core + (0.55 + 0.35 * loud) * spike) * 1.15 * show)
        # Its path across the water, longer the lower it is
        long = 0.35 + 2.2 * (1 - hang / (np.pi / 4))
        path = low & (np.abs(view["aside"] - H) < 0.2) & (2.6 - view["away"] < long)
        bits = np.sin(38 * view["away"][path] + 9 * np.sin(1.3 * f.t)) > 0.1 - 0.6 * st["flare"]
        add("star", bits * show * (0.35 + 0.45 * loud), path)
    f.light("kiss", c["star"], 0.3 + 0.7 * st["pump"])
