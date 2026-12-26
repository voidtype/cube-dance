"""The page that folds out. A magazine lies open to the crowd, stapled down the middle of the front.

Two steel staples wink at the top and bottom of its spine with every note of the riff. On a snare a
page turns, sweeping right to left behind a bright paper edge: cream, homeroom green, pencil yellow.
Then comes a page that's too thick: it opens to the left, opens again upward, and still more swings
across, candy pink with a pair of long black shadows for legs that shift their weight on the kick.
Then the page holds quite still, the magazine claps shut to one white line down its spine, and on the beat all
the sheets burst out: tumbling round the front the first time, marching off in single file the next, and then
opening like a hand fan right through the cube. In between, the pages turn sideways, then upwards, then cornerwise.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Centerfold - 2006 - Remaster", "artist": "The J. Geils Band", "bpm": 114.34, "seconds": 217}
SWATCHES = {"cream": "#ffe3b0", "green": "#0c9a48", "yellow": "#ffc400", "pink": "#ff3f92", "steel": "#d8ecff"}
PAGES = ("cream", "green", "yellow")
LOOSE = ("pink", "yellow", "green", "cream")


def setup(cube):
    x, y, z = (cube.xyz / np.abs(cube.xyz).max(axis=0)).astype(np.float32).T
    lap = np.where(np.abs(x) > np.abs(y), np.where(x < 0, (y + 1) / 2, 2 + (1 - y) / 2),
                   np.where(y > 0, 1 + (x + 1) / 2, 3 + (1 - x) / 2)).astype(np.float32)
    # The order the thick page opens in: right foot, left foot, left top, right top
    fold = (-(np.arctan2(y, x) + np.pi / 2) / (2 * np.pi) % 1.0).astype(np.float32)
    # The magazine is on the front. Loose sheets have a fainter copy on the back
    parts = [{"at": k, "x": x[k], "y": y[k], "lap": lap[k], "fold": fold[k], "deep": np.where(z[k] > 0, 1.0, 0.45).astype(np.float32)}
             for k in (np.flatnonzero(z > 0.72), np.flatnonzero(np.abs(z) > 0.72), np.arange(len(x)))]
    parts[2]["theta"] = np.arctan2(x, z + 1.25).astype(np.float32) / np.pi  # round a hinge at the back, -0.5 to 0.5
    return {"pos": None, "hero": Hero("lead", 500, 2000), "score": Score(fade=False), "parts": parts,
            "since": 99.0, "loose": False,
            "page": 0, "turn": 1.0, "wait": 0.0, "jog": 0.0, "jogto": 0.0, "wink": 0.0, "legs": 0.0, "legsto": 1.0,
            "spread": 0.0, "fly": 0.0, "tumble": 0.0, "push": 0.0, "march": 0.0, "step": 0.0, "quiet": 0.0}


def a_level(f):
    wave = f.audio.wave
    return 5 * float(np.sqrt(np.mean(np.square(wave)))) if wave is not None and len(wave) else f.audio.level


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span

    def ease(name, to, up, down=None):  # in beats
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up)))

    if f.discontinuity:
        st.update(pos=None, loose=False, since=99.0, quiet=0.0, spread=0.0)

    # --- where in the magazine are we? Count beats from the first sound, which comes one beat in. The
    # chorus comes round every 96, the first time after 64
    if st["pos"] is None and a_level(f) > 0.05:
        st["pos"] = 1.0
    if st["pos"] is not None and f.energy > 0.02:
        heard = f.audio.bpm if f.audio.bpm and abs(f.audio.bpm / SONG["bpm"] - 1) < 0.06 else SONG["bpm"]
        st["pos"] += 0.0 if f.freeze else dt * heard / 60
        if ear.beat:
            st["pos"] -= 0.25 * (st["pos"] - round(st["pos"]))
    pos = st["pos"] or 0.0
    turn_no, cyc = divmod(pos + 32, 96)
    loose = pos >= 64 and cyc < 48
    flight = int(turn_no - 1) % 3 if loose else 0  # tumble, single file, fan
    if loose and not st["loose"]:
        st["fly"] = st["tumble"] = st["push"] = st["spread"] = 0.0
    st["loose"] = loose
    st["since"] = cyc if loose else 99.0
    hold, shut = 92 <= cyc < 95, cyc >= 95
    st["quiet"] = st["quiet"] + beats if s.drive < 0.4 and pos > 60 else 0.0
    whistle = st["quiet"] > 3 and not loose and not hold and not shut
    marching = whistle or loose and flight == 1
    alive = min(1.0, 4 * f.energy)
    part = st["parts"][2 if loose and flight == 2 else int(loose)]
    x, y, at = part["x"], part["y"], part["at"]
    if not loose and not whistle:  # each time through, the pages turn another way
        way = int(turn_no) % 3
        if cyc < 64 and way:
            x, y = (y, x) if way == 1 else ((x + y) * 0.75, (y - x) * 0.75)

    if h.note:
        st["wink"] = 1.0
        st["push"] += 0.35
    st["wink"] *= np.exp(-beats / 0.4)
    if ear.beat:
        st["jogto"] += 0.5
        st["legsto"] = -st["legsto"]
        st["march"] += 0.25
    ease("jog", st["jogto"], 0.12)
    ease("legs", st["legsto"], 0.15)
    ease("step", st["march"], 0.15)
    st["fly"] += beats
    ease("tumble", st["push"], 0.3)

    page = np.zeros((len(at), 3), np.float32)
    if not loose and not whistle:
        thick = 64 <= cyc
        st["wait"] += beats
        if (ear.snap and st["wait"] > 3.2 or st["wait"] > 5) and not thick and f.energy > 0.05:
            st["page"], st["turn"], st["wait"] = st["page"] + 1, 0.0, 0.0
        st["turn"] = min(1.0, st["turn"] + beats / 1.2)
        n = st["page"]
        left, leaf, right = (c[PAGES[(n + k) % 3]] for k in (0, 1, 2))
        p = st["turn"] ** 2 * (3 - 2 * st["turn"])
        edge = 1.08 * np.cos(np.pi * p)
        # Printed lines, one slant on the left page and the other on the right
        ink = ((np.where(x < 0, x + y, y - x) * 1.7 + st["jog"]) % 1) < 0.62
        on = (x > min(0, edge)) & (x < max(0, edge))
        if p >= 1:
            page += ((x < 0) & ink)[:, None] * leaf + ((x >= 0) & ink)[:, None] * right
        else:
            page += ((x < 0) & ~on & ink)[:, None] * left + ((x >= 0) & ~on & ink)[:, None] * right
            page += on[:, None] * leaf * 0.45
            page += (np.abs(x - edge) < 0.07)[:, None] * c["cream"]
        page *= 0.55 + 0.12 * ear.thump
        # The page that's too thick, one fold a bar
        ease("spread", min(4, 1 + (cyc - 64) // 4) / 4 if thick else 0.0, 0.35, 0.3)
        if st["spread"] > 0.02:
            shown = part["fold"] < st["spread"] * 1.02
            lip = np.abs(part["fold"] - st["spread"]) < 0.018
            sway = 0.0 if hold else 0.13 * st["legs"]
            legs = (np.abs(x + 0.34 - sway - 0.1 * y) < 0.17) | (np.abs(x - 0.34 - sway + 0.1 * y) < 0.17)
            weave = ((y * 2.2 + st["jog"]) % 1) < 0.68  # a shimmer up the posts, so they aren't slabs
            page *= ~shown[:, None]
            page += (shown & ~legs & (weave | (np.abs(y) > 0.72)))[:, None] * c["pink"] * (0.5 + 0.15 * ear.thump)
            if st["spread"] < 0.97:
                page += lip[:, None] * c["cream"] * 0.8
        if hold:
            page *= 0.35
        elif shut:  # clapped shut: one white line down the spine
            page[:] = (np.abs(x) < 0.09)[:, None] * c["steel"]
    elif marching:
        # Single file round the front, a step a beat, each sheet flapping against the next
        file = (part["lap"] - st["step"]) % 4 / 4 * 6
        which = file.astype(int) % 6
        flap = 0.24 + 0.16 * np.cos(np.pi * (st["step"] * 4 + which))
        sheet = np.abs(file % 1 - 0.5) < flap
        rim = sheet & (np.abs(file % 1 - 0.5) > flap - 0.06)
        ink = np.stack([c[LOOSE[k % 4]] for k in range(6)])
        page += (sheet & ~rim)[:, None] * ink[which] * (0.45 if whistle else 0.95)
        page += rim[:, None] * c["cream"] * (0.6 if whistle else 1.0)
    if loose and flight == 2:
        # A hand fan hinged at the back: six blades snap open over two beats, sweep, and fold again every two bars
        t = st["since"] % 8
        open_ = min(1.0, t / 1.5) if t < 6 else max(0.12, (8 - t) / 2)
        lean = 0.10 * np.sin(np.pi * st["since"] / 4) * (1 if int(st["since"]) // 8 % 2 else -1)
        blade = (part["theta"] - lean) / (0.62 * max(open_, 0.05)) * 6 + 3
        k = np.floor(blade).astype(int)
        m = np.abs(blade - k - 0.5)
        on = (blade > 0) & (blade < 6) & (m < 0.31)
        ink = np.stack([c[LOOSE[q % 4]] for q in range(6)])
        page += (on & (m <= 0.24))[:, None] * ink[np.clip(k, 0, 5)] * (0.8 + 0.2 * ear.thump)
        page += (on & (m > 0.24))[:, None] * c["cream"]
    elif loose and not marching:
        out = 1 - np.exp(-st["since"] / 0.35)
        for k, name in enumerate(LOOSE):
            way = 1 if k % 2 else -1
            a = k * np.pi / 2 + np.pi / 4 + way * st["fly"] * np.pi / 16
            tilt = a + way * st["fly"] * np.pi / 8 + 0.5 * st["tumble"]
            u, v = x - (0.3 + 0.65 * out) * np.cos(a), y - (0.3 + 0.65 * out) * np.sin(a)
            long = np.abs(u * np.cos(tilt) + v * np.sin(tilt)) - 0.85
            high = 0.2 + 0.4 * abs(np.cos(st["fly"] * np.pi / 4 + k))  # turning over as it falls
            d = np.maximum(long, np.abs(v * np.cos(tilt) - u * np.sin(tilt)) - high)
            page[d < 0.05] = 0
            page += ((d < 0) & (d > -0.07))[:, None] * c["cream"] + (d <= -0.07)[:, None] * c[name] * (0.85 + 0.15 * ear.thump)
    page *= alive
    if loose:
        page *= part["deep"][:, None]

    # --- the staples, last. In the air they're flung out along the rails, ping, ping
    away = min(1.0, st["since"] / 1.0) * 0.5 if loose else 0.0
    size = 0.09 + 0.12 * st["wink"]
    near = np.minimum(np.abs(x - away), np.abs(x + away)) if loose else np.abs(x)
    staple = (near < size) & (np.abs(y) > 0.72) & (np.abs(x) < 0.72)
    if shut:
        staple[:] = False
    halo = ~np.full(len(x), shut) & (near < size + 0.08) & (np.abs(y) > 0.72)
    page[halo] = 0
    page += staple[:, None] * c["steel"] * (0.45 + 0.55 * st["wink"]) * alive
    rgb[at] = page
