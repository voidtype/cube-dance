"""A brown envelope going under the table. The frame is cut dead level at the waist by a heavy black tabletop.
Above it, very polite, two bottle-green glasses stand on the front corners. Below it fat manila wedges drag
along the floor on the half-time beat, stop, and slide a bit more. The drop slits them open: oily gold
between banknote edges oozes up the table legs with every growl of the bass, slams on the kick, and the glasses lean
over to look. Later the notes get counted along the floor, the gold spills over the top, and at last
the whole table tips and everything on it runs to one side.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "02 Sleaze (feat Ivy Lab)", "artist": "", "bpm": 88, "seconds": 226}
SWATCHES = {"bottle": "#0b6b3a", "rim": "#a8ffc4", "manila": "#d9963f", "oil": "#8a3c00", "gold": "#ff9800",
            "note": "#ffdf90"}


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    # Once round the floor, 0-4, with the front side 0 to 1 from left to right
    ax, az, sx = np.abs(x), np.abs(z), np.sign(x)
    lap = np.where(az >= ax, np.where(z > 0, 0.5 + x / 2, 2.5 - x / 2), np.where(x > 0, 1.5 - z / 2, 3.5 + z / 2))
    return {
        "hero": Hero("bass", 45, 300), "score": Score(fade=False), "at": at, "lap": (lap % 4).astype(np.float32),
        "floor": (y < -0.76).astype(np.float32), "roof": (y > 0.76).astype(np.float32),
        "front": (z > 0.74).astype(np.float32), "wing": (ax > 0.74).astype(np.float32),
        "x": x.astype(np.float32), "y": y.astype(np.float32), "ax": ax.astype(np.float32), "sx": sx.astype(np.float32),
        "wave": [w.astype(np.float32) for a in (2.3 * x + 1.7 * z, 4.1 * z - 2.9 * x) for w in (np.sin(a), np.cos(a))],
        "peak": 0.0, "fast": 0.0, "slow": 0.0, "opens": 0, "is_open": False,
        "along": np.where(at.post | (np.abs(y) < 0.76), y, np.where(az >= ax, x, z)).astype(np.float32),
        "slide": 0.0, "goal": 0.0, "lean": 0.0, "side": 1.0, "ooze": 0.0, "slam": 0.0, "clink": 0.0, "roll": 0.0,
        "tip": 0.0, "open": 0.0, "count": 0.0, "slit": 0.0, "beats": 0, "bars": 0, "hot": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st.update(ooze=0.0, tip=0.0, open=0.0, slit=0.0, beats=0, peak=0.0, fast=0.0, slow=0.0, opens=0, is_open=False)
    x, y, front, sx = st["x"], st["y"], st["front"], st["sx"]
    ink = {}  # how much of each colour every light gets, mixed once at the end

    def add(name, much):
        ink[name] = ink[name] + much if name in ink else much

    def ease(name, to, up, down=None):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up)))

    alive = min(1.0, 0.3 + 3 * f.energy)
    full = s.drive * min(1.0, 3 * f.energy)
    # The envelope opens when the full weight lands, whatever the section is called, and only a real gap shuts it
    wave = f.audio.wave
    loud = float(np.sqrt(np.square(np.asarray(wave).mean(axis=1)).mean())) if wave is not None and len(wave) else 0.4 * full
    ease("fast", loud, 0.12, 0.25)
    ease("slow", loud, 1.5, 2.0)
    st["peak"] = max(st["fast"], st["peak"] * np.exp(-beats / 600))
    if not st["is_open"] and (st["fast"] > max(0.36, 0.74 * st["peak"]) or s.drive > 0.8 and s.opened > 110):
        st["is_open"], st["slit"], st["beats"] = True, 1.0, 0
        st["opens"] += 1
    elif st["is_open"] and st["slow"] < 0.36 * st["peak"]:
        st["is_open"] = False
    ease("open", float(st["is_open"]), 0.06, 0.8)
    wide = st["open"]
    grow = min(1.0, st["slow"] / 0.25)  # the intro creeps up on you
    hush = 1.0 if wide > 0.3 else float(np.clip(1.6 * st["fast"] / (st["slow"] + 1e-3) - 0.35, 0.1, 1))
    if ear.beat:
        st["beats"] += 1
        if st["beats"] % 2 == 1:
            st["goal"] += (0.31, 0.12, 0.38, 0.19)[st["beats"] // 2 % 4]
    if ear.kick:
        st["slam"] = 1.0
    if ear.snap:
        st["clink"], st["side"] = 1.0, -st["side"]
    scene = (st["beats"] // 32 + (0, 2, 3, 1)[max(0, st["opens"] - 1) % 4]) % 4
    st["slam"] *= np.exp(-beats / 0.35)
    st["clink"] *= np.exp(-beats / 0.3)
    st["slit"] *= np.exp(-beats / 0.9)
    if h.note:
        st["hot"] = 1.0
    st["hot"] *= np.exp(-beats / 0.3)
    ease("slide", st["goal"], 0.22)
    ease("tip", (0.42 * st["side"] if scene == 3 else 0.0) * wide, 0.5, 0.5)
    ease("lean", 0.25 + 0.75 * wide * (0.4 + 0.6 * h.level), 0.15, 0.4)

    # --- the tabletop: a black slab, level until it tips
    top = y - st["tip"] * x
    under, over = top < -0.10, top > 0.10
    lip = np.abs(top + 0.13) < 0.035
    polite = alive * (1 - 0.35 * wide) * hush * (0.55 + 0.45 * max(grow, wide))

    # --- upstairs: two glasses on the front corners, and their dim twins behind
    lean = st["lean"]
    sway = 0.12 * np.sin(np.pi * f.t / s.span / 4)
    fill = 0.42 + 0.22 * ear.voice + sway * sx + 0.1 * st["tip"] * x
    mouth = st["roof"] * (st["ax"] > 1 - 0.75 * lean - 0.2 * st["clink"] * (sx == st["side"]))
    glass = over * st["wing"]
    depth = (0.3 + 0.7 * front)
    add("bottle", glass * (top < fill) * depth * polite * 0.75)
    add("bottle", glass * (top >= fill) * depth * polite * 0.13)
    add("rim", glass * (np.abs(top - fill) < 0.045) * depth * polite * 0.7)
    add("bottle", mouth * front * polite * 0.55)
    here = 0.35 + 0.65 * (sx == st["side"])
    add("rim", mouth * front * here * st["clink"] * (0.25 + 0.75 * full))
    add("bottle", lip * polite * 0.6 * front)

    # --- downstairs, before: one fat wedge on every side, so the front is never without
    behind = (st["slide"] - st["lap"]) % 1.0
    wedge = np.clip(1.15 - behind / 0.55, 0, 1) * (behind < 0.55)
    tall = -0.70 + (0.30 + 0.35 * grow) * np.clip(1 - behind / 0.4, 0, 1)
    shut = 1 - wide
    nudge = hush * (0.3 + 0.7 * grow) * (0.65 + 0.35 * max(st["slam"], ear.rumble))
    face = (0.45 + 0.55 * front)
    add("manila", wedge * (y < tall) * face * shut * nudge * alive)
    add("note", (behind < 0.05) * st["floor"] * face * shut * nudge * alive)  # its hard front edge

    # --- downstairs, after: gold between the edges of banknotes
    if wide > 0.02:
        ease("ooze", 0.25 + 0.75 * h.level, 0.10, 0.45)
        st["roll"] += beats * (0.10 + 0.55 * h.level)
        st["count"] += beats * (0.5 if scene != 1 else 1.0)
        w, p, q = st["wave"], 2.2 * st["roll"], -1.3 * st["roll"]
        swell = w[0] * float(0.16 * np.cos(p)) + w[1] * float(0.16 * np.sin(p)) + w[2] * float(0.10 * np.cos(q)) + w[3] * float(0.10 * np.sin(q))
        brim = 1.15 if scene == 2 else -0.02
        level = -0.95 + (brim + 0.95) * np.clip(st["ooze"] + 0.35 * st["slam"] + st["slit"] + swell, 0, 1)
        gold = ((y < level) & (under | over if scene == 2 else under)).astype(np.float32)
        edge = (st["along"] * 4.5 - st["roll"]) % 1.0
        leaf = edge < 0.56
        warm = np.clip(0.25 + 0.75 * h.pitch + 0.5 * st["hot"] + 0.35 * swell, 0, 1)
        push = 0.45 + 0.35 * h.level + 0.5 * st["slam"]
        side = (0.7 + 0.3 * front)
        for name in ink:  # it covers what was there
            ink[name] = ink[name] * (1 - 0.9 * gold * wide)
        pour = gold * leaf * side * (push * wide)
        add("gold", pour * warm)
        add("oil", pour * (1 - warm))
        add("note", gold * (edge < 0.10) * (0.25 + 0.75 * st["hot"]) * wide * side)
        # the skin of it, right where it's climbing
        add("gold", (np.abs(y - level) < 0.05) * under * wide)
        if scene == 1:  # a thumb runs through the wad: two hard blocks counting along the floor and back over the roof
            run = (st["lap"] - st["count"]) % 1.0
            add("note", (run < 0.22) * st["floor"] * wide)
            add("gold", ((st["lap"] + st["count"]) % 1.0 < 0.22) * st["roof"] * 0.8 * wide)
        elif scene == 3:  # tipped: it all runs to the low end
            low = np.clip(-x * st["tip"] * 2.4, 0, 1)
            add("gold", low * under * (0.3 + 0.7 * st["slam"]) * wide)
        # the kick slams a whole layer of notes on the floor
        add("gold", st["floor"] * front * st["slam"] ** 1.5 * 0.7 * wide)
        if st["slit"] > 0.03:  # the knife, along the front from left to right
            cut = front * (np.abs(y + 0.9) < 0.2) * (x < 3.2 - 4.2 * st["slit"])
            add("note", cut * st["slit"])
    rgb += np.stack([np.asarray(v, np.float32) for v in ink.values()], 1) @ np.stack([c[k] for k in ink])
