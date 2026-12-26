"""A record thrown to somebody going under. Navy swell heaves round the floor and one peach dot bobs in it at
the foot of a post, a little lower each phrase, glowing when she sings. From the top rail a shiny black disc
spins down that post on a silver line: silver rim, black grooves, ruby label. It falls short, hangs, is hauled
in, and is thrown again a bit further. The drop lands it flat round the dot like a lifebuoy, a record as wide
as the cube still turning, and it's winched up beat by beat with the sea pouring off it, until it spins on the
roof with the dot safe on top. Then it tips and rolls like a coin. The second drop has two decks, one going up
as the other goes down."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Last Night A DJ Saved My Life feat. Kate Barker - Haji & Emanuel Remix - 11A", "artist": "Seamus Haji",
        "bpm": 126, "seconds": 457}
SWATCHES = {"sea": "#0a30c0", "foam": "#38c8e0", "peach": "#ff9a62", "silver": "#dce8ff", "ruby": "#f00a3c"}


def setup(cube):
    x, y, z = np.ascontiguousarray(np.asarray(cube.xyz, np.float32).T)
    out = np.hypot(x, z)
    # The big record, cut by the cube: label in the middle of a rail, grooves, then the rim in the corners
    label, rim = out < 1.40, out > 1.60
    near = np.hypot(x - 1.3, z - 1.3)
    mine = np.flatnonzero(near < 0.42)  # her post
    lines = np.flatnonzero((near < 0.42) & ~np.asarray(cube.corners))
    lines = lines[near[lines] < near[lines].min() + 0.02]
    cables = []  # one strip on the outside of each post, for the winch
    for a in (-1.3, 1.3):
        for b in (-1.3, 1.3):
            gap = np.hypot(x - a, z - b) + 9 * np.asarray(cube.corners)
            cables.append(np.flatnonzero(gap < gap.min() + 0.02))
    cables = np.concatenate(cables)
    legs = np.flatnonzero((np.abs(x) > 1.0) & (np.abs(z) > 1.0))
    wet = np.flatnonzero(y < -0.45)
    turn = np.arctan2(z, x)
    lane = np.zeros(cube.n, np.float32)
    for part, v in zip(cube.runs, cube.rng.random(len(cube.runs))):
        lane[part] = v
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "x": x, "y": y, "z": z, "turn": turn.astype(np.float32),
            "cables": cables, "cy": y[cables], "legs": legs, "label": label, "rim": rim, "mine": mine, "my": y[mine], "lines": lines, "ly": y[lines],
            "strand": (np.arctan2(z[mine] - 1.3, x[mine] - 1.3)).astype(np.float32),
            "wet": wet, "wy": y[wet], "wt": turn[wet], "wx": x[wet], "wz": z[wet],
            "lane": lane,
            "clock": 0.0, "tide": 0.0, "spin": 0.0, "sink": 0.0, "dot": -0.9, "glow": 0.0, "deck": -1.3, "swell": 0.5}


def render(f, rgb):
    s, c, dt = f.state, f.colour, f.dt
    h = s["hero"]
    m = s["score"].follow(f, h)
    ear = m.ear
    beats = dt / m.span
    s["clock"] += beats
    if f.audio.bpm:
        s["clock"] += ((f.audio.beat - s["clock"] + 0.5) % 1 - 0.5) * min(1.0, 8 * dt)
    now = s["clock"]
    alive = min(1.0, 5 * f.energy)
    y = s["y"]
    saved = m.since < 900 and m.storm > 0.3
    if m.drop or f.discontinuity:
        s["sink"], s["deck"] = 0.0, -1.27
    s["tide"] += beats * 0.55
    s["spin"] += beats * (np.pi / 2 if saved else 3.0)
    s["glow"] = max(s["glow"] * np.exp(-beats / 0.9), 1.0 if h.note else 0.75 * h.level)
    calm = m.drive < 0.5

    # --- the sea ----------------------------------------------------------------------------------
    rough = 0.10 if saved else 0.16 + 0.10 * ear.thump if not calm else 0.26
    s["swell"] += (rough - s["swell"]) * (1 - np.exp(-beats / 1.0))
    t = s["tide"]

    def surface(turn):
        return -1.22 + 1.2 * s["swell"] * np.sin(2 * turn - 1.7 * t) + 0.8 * s["swell"] * np.sin(3 * turn + 2.3 * t + 1)

    deep = surface(s["wt"]) - s["wy"]
    under = np.flatnonzero(deep > 0)
    sea = 0.7 if saved else 1.0
    rgb[s["wet"][under]] += c["sea"] * ((0.34 + 0.22 * ear.rumble) * alive * sea)
    crest = np.flatnonzero((np.abs(deep) < 0.045) & (s["wy"] > -1.24))
    rgb[s["wet"][crest]] += c["foam"] * (0.75 * alive * sea)
    here = float(surface(np.pi / 4))

    # --- the big record -----------------------------------------------------------------------------
    if saved:
        cycle = m.since % 64
        two = m.drops % 2 == 0
        tip, heavy = 0.0, 1.0
        if cycle < 32:  # landed, then winched: a pull and a hold on every beat
            step = np.floor(cycle)
            goal = -1.27 + 2.54 * np.clip((step - 1) / 15, 0, 1)
            s["deck"] += (goal - s["deck"]) * (1 - np.exp(-beats / 0.22))
        else:  # it tips off the roof and rolls round like a coin on a table
            into = min(1.0, (cycle - 32) / 3) * min(1.0, (64 - cycle) / 3)
            tip = 0.62 * into
            goal = 1.27 * (1 - into) if cycle < 48 else -1.27 * (1 - into)
            s["deck"] += (goal - s["deck"]) * (1 - np.exp(-beats / 0.22))
        decks = [(s["deck"], 1.0, tip)] + ([(-s["deck"], -1.0, -tip)] if two else [])
        for high, way, lean in decks:
            roll = np.pi / 4 * now * way
            level = high + lean * (s["x"] * np.cos(roll) + s["z"] * np.sin(roll))
            if lean == 0 or cycle < 32:  # four silver lines haul it up to the roof
                j = s["cables"][(s["cy"] > high) if way > 0 else (s["cy"] < high)]
                rgb[j] += c["silver"] * (0.62 * m.storm * (0.7 + 0.3 * ear.thump))
            off = level - y
            i = np.flatnonzero(np.abs(off) < 0.27)
            # Light catches two wedges of the grooves as it turns
            shine = np.cos(2 * (s["turn"][i] - way * s["spin"])) > 0.35
            silver = np.where(s["rim"][i], 0.62 + 0.38 * shine, 0.45 * shine) * ~s["label"][i]
            ruby = s["label"][i] * (0.75 + 0.25 * ear.thump)
            if abs(high) < 0.98:  # up on the posts only its side is seen: silver, a dark groove, ruby
                silver = silver * (off[i] < 0.03)
                ruby = np.maximum(ruby, (off[i] > 0.10) * 0.95)
            power = m.storm * (0.85 + 0.15 * ear.thump)
            rgb[i] = (silver * power)[:, None] * c["silver"] + (ruby * power)[:, None] * c["ruby"]
            if lean == 0 and cycle < 24 and way > 0:
                # The sea pours off it, faster while it's still close
                below = high - y
                j = np.flatnonzero((below[s["legs"]] > 0.27))
                j = s["legs"][j]
                run = (y[j] + 1.1 * now + s["lane"][j]) % 0.8
                wetness = np.clip(1 - below[j] / 1.9, 0, 1) * np.clip((24 - cycle) / 8, 0, 1)
                rgb[j] += ((run < 0.42) * wetness * m.storm)[:, None] * c["foam"]
        splash = np.clip(1 - m.since / 3, 0, 1)
        if splash > 0:  # a crown of spray thrown up each post
            top = -1.2 + 1.9 * np.sin(np.pi * min(1.0, 0.12 + m.since / 3))
            j = s["legs"][np.abs(y[s["legs"]] - top + 0.4 * s["lane"][s["legs"]]) < 0.26]
            rgb[j] += c["foam"] * splash
        # She rides on top of it, in the corner
        want = s["deck"] + 0.46 + tip * 1.3 * (np.cos(np.pi / 4 * now) + np.sin(np.pi / 4 * now))
        want = min(want, 1.24)
        s["dot"] += (want - s["dot"]) * (1 - np.exp(-beats / 0.12))
    else:
        # --- going under, and the throws that fall short --------------------------------------------
        s["sink"] = min(1.0, s["sink"] + beats / 128)
        bob = here + 0.42 - 0.40 * s["sink"] + 0.05 * np.sin(np.pi * now)
        s["dot"] += (np.clip(bob, -1.24, 0) - s["dot"]) * (1 - np.exp(-beats / 0.5))
        long = 8
        turn_ = now % long
        n = int(now // long) % 4
        far = 1.0 - (0.9, 1.25, 1.5, 1.7)[n]  # how low it gets
        if turn_ < 2:
            fall = np.sin(np.pi / 4 * turn_) ** 1.4
        elif turn_ < 4:
            fall = 1 + 0.05 * np.sin(np.pi * (turn_ - 2) * 2) * np.exp(-(turn_ - 2))
        else:  # hauled in, hand over hand
            k = np.floor(turn_) - 4
            fall = 1 - (k + np.clip((turn_ % 1) * 3, 0, 1)) / 4
        disc = 1.32 + (far - 1.32) * fall
        ready = alive * (1.0 if m.opened >= 8 or m.drops or calm else 0.6)
        i = np.flatnonzero(s["ly"] > disc)
        rgb[s["lines"][i]] += c["silver"] * (0.45 * ready)
        gap = np.abs(s["my"] - disc)
        # The flat of it flashes as it spins past, strip by strip
        glint = 0.62 + 0.38 * np.cos(s["strand"] - s["spin"])
        edge = (gap > 0.30) & (gap < 0.42)
        rgb[s["mine"][gap < 0.42]] = 0
        rgb[s["mine"]] += (edge * glint * ready)[:, None] * c["silver"]
        rgb[s["mine"]] += ((gap < 0.13) * ready * (0.75 + 0.25 * ear.thump))[:, None] * c["ruby"]
    rgb *= m.light

    # --- the dot, always on top -------------------------------------------------------------------
    size = 0.10 + 0.05 * s["glow"] + 0.05 * saved
    gap = np.abs(s["my"] - s["dot"])
    on = gap < size
    rgb[s["mine"][on]] = c["peach"] * ((0.62 + 0.38 * s["glow"]) * alive * m.hero_light)
    ring = np.abs(gap - size - 0.10 - 0.25 * (1 - s["glow"])) < 0.025  # her voice, going out in rings
    rgb[s["mine"][ring]] += c["peach"] * (0.6 * s["glow"] * alive * m.hero_light)
