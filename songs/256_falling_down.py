"""A man falls slowly past the windows of a building that has no ground floor.

He is one small warm light, and he is the voice: he swells on each syllable and his coat trails
above him. Everything else is cold. The square under him is a floor. As he nears it, it tears open
at his corner and the two torn ends run away from him round the square, so he drops through into
the storey below, down another post. The far posts are the building going by: hard lit windows
that slide up as he falls, never down.

Intro: him, one post and the floor. Breakdown: he hangs in the air by a single window and hardly
falls. Drop: the floor gives way. It rips from his corner to the far one and pours down the post
there, a storey every bar, each kick a lurch downward. On the hit itself a whole white storey breaks
loose and falls the height of the cube. Second drop: gravity tips over on the hit, and every eight bars "down" is a different side of the cube, and the windows he has sung to stay lit and warm.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Falling Down", "artist": "", "bpm": 0, "seconds": 255}
SWATCHES = {"floor": "#0a4dff", "pane": "#1626b8", "torn": "#a8e4ff", "man": "#ff8a24", "coat": "#ff3a08"}
ROUND = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], np.float32)  # posts, going round


def setup(cube):
    at = Place(cube)
    ways = []
    for up, a, b in ((at.y, at.x, at.z), (at.x, at.z, at.y), (-at.z, at.x, at.y)):
        away = np.stack([np.abs(a - p) + np.abs(b - q) for p, q in ROUND]) / 4  # 0 at a post, 1 at the far one
        ways.append({"up": up.astype(np.float32), "away": away.astype(np.float32),
                     "post": away < 0.075, "roof": up > 0.91, "floor": up < -0.91,
                     "side": away.argmin(axis=0)})
    return {"hero": Hero("voice", 250, 1100), "score": Score(), "ways": ways,
            "lit": cube.rng.random((4, 64)), "warm": np.zeros((4, 64), np.float32),
            "fallen": 0.35, "rise": 0.0, "hush": 0.0, "lurch": 0.0, "crack": 0.0, "sung": 0.0,
            "fast": 0.0, "slow": 1.0, "since": 999.0, "drops": 0, "storm": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["warm"][:] = 0
        st.update(slow=1.0, since=999.0, drops=0, storm=0.0)
    alive = min(1.0, 3 * f.energy)

    # This song's drops are a leap in weight: the band is suddenly three times as loud as the
    # last few seconds. That leap is the floor going, whether or not a deck announces it.
    wave = f.audio.wave
    loud = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) else 0.0
    st["fast"] += (loud - st["fast"]) * (1 - np.exp(-beats / 0.35))
    st["since"] += beats
    drop = st["since"] > 40 and st["fast"] > 1.9 * st["slow"] and st["fast"] > 0.05
    st["slow"] += (st["fast"] - st["slow"]) * (1 - np.exp(-beats / 6))
    if drop:
        st["since"], st["storm"], st["drops"] = 0.0, 1.0, st["drops"] + 1
    since = st["since"]
    goal = s.drive * (1.0 if st["drops"] else 0.25) if since > 16 else 1.0
    st["storm"] += (goal - st["storm"]) * (1 - np.exp(-beats / 3))
    storm = st["storm"]
    second = st["drops"] >= 2 and storm > 0.3
    g = st["ways"][int(1 + since // 32) % 3 if second else 0]
    up, away = g["up"], g["away"]

    # How fast he falls. A kick is a lurch, a breakdown hangs him in the air.
    st["hush"] += ((s.calm > 6 and since > 16) - st["hush"]) * (1 - np.exp(-beats / 2))
    hush = st["hush"]
    st["lurch"] = 1.0 if ear.beat else st["lurch"] * np.exp(-beats / 0.45)
    st["crack"] = 1.0 if ear.snap else st["crack"] * np.exp(-beats / 0.5)
    st["sung"] = 1.0 if h.note else st["sung"] * np.exp(-beats / 0.7)
    if drop:
        st["fallen"] = np.floor(st["fallen"]) + 1.0  # the floor goes, now
        st["hush"] = hush = 0.0
    pace = (0.07 + 0.18 * storm) * (1 - 0.75 * hush) * (0.55 + 1.0 * st["lurch"] * (1 - hush))
    step = beats * pace * (0 if f.freeze else 1)
    st["fallen"] += step
    st["rise"] = (st["rise"] + 5.0 * step) % 64
    storey, q = int(st["fallen"]), st["fallen"] % 1.0
    here, before = storey * 3 % 4, (storey - 1) * 3 % 4
    height = 1.05 - 2.1 * q
    spin = away[here]

    # The building: windows on the other posts slide up past him
    row = (up + 1) * 2.6 - st["rise"]
    number = np.floor(row).astype(int) % 64
    side = g["side"]
    pane = g["post"].any(axis=0) & (row % 1.0 < 0.58) & (side != here)
    many = 0.28 + 0.20 * storm
    shown = pane & (st["lit"][side, number] < many) & ((side == (here + 2) % 4) | (storm > 0.3))
    warm = st["warm"]
    warm *= np.exp(-beats / 24)
    if h.note:
        level = int(np.floor((height + 1) * 2.6 - st["rise"])) % 64
        other = (here + 1 + storey % 3) % 4
        warm[other, level] = 1.0
        st["lit"][other, level] = 0.0
    glow = (warm[side, number] > 0.25) * float(second)  # lamps left on by the voice, on or off
    cold = shown * (1 - hush) * (0.45 + 0.35 * ear.rumble + 0.3 * storm) * alive
    rgb += c["pane"] * (cold * (1 - glow))[:, None]
    rgb += c["man"] * (0.6 * cold * glow)[:, None]

    # The floor under him tears at his corner. Once he's through it's the ceiling, still tearing.
    under = 0.62 * np.clip((q - 0.45) / 0.55, 0, 1) ** 1.6
    over = 0.62 + 1.1 * q
    if since < 4:  # the drop: the whole ceiling is there for a moment, and rips
        over = 1.75 * min(1.0, since / 3.5) ** 1.3
    old = away[before]
    power = alive * (1 - hush) * (0.32 + 0.60 * storm + 0.30 * st["lurch"])
    rgb += c["floor"] * (g["floor"] * (spin > under) * power * min(1.0, 0.1 + since / 6))[:, None]
    far = g["post"][(before + 2) % 4]
    path = np.where(g["roof"], old, np.where(far, 1 + (1 - up) / 4, -9))  # round the roof, then down the far post
    sheet = (path > over) & (path < (over + 0.45 if since > 4 else 1.02))
    rgb += c["floor"] * (sheet * power * (0.35 + 0.65 * storm))[:, None]
    # In the drop it comes down in pieces: hard slabs run both ways round and off down the far post
    piece = (path >= 0) & (path < over) & ((2.5 * path - 0.7 * st["rise"]) % 1.0 < 0.42)
    rgb *= (1 - storm * piece)[:, None]
    rgb += c["floor"] * (piece * storm * power * 0.9)[:, None]
    # The torn ends are the only white in it
    tear = g["floor"] * (np.abs(spin - under) < 0.045) * (under > 0.02) + (np.abs(path - over) < 0.05)
    rgb += c["torn"] * (tear * power * (0.6 + 0.7 * st["crack"]))[:, None]

    # The hit: a whole storey breaks loose, falls faster and faster, and lights the ground it lands on
    if since < 7:
        level = 1.15 - 2.3 * min(1.0, since / 3) ** 1.8
        storey_falls = np.abs(up - level) < 0.17
        left = min(1.0, (7 - since) / 4)
        rgb *= (1 - 0.6 * left * ~storey_falls)[:, None]  # everything else goes dim for it
        rgb += c["torn"] * (storey_falls * left * alive)[:, None]

    # In the drop a snare shows the edge he's falling beside: a thin shaft across from him
    shaft = g["post"][(here + 2) % 4] & (np.abs(up - height) < 0.28)
    rgb += c["torn"] * (shaft * st["crack"] * storm * 0.8)[:, None]

    # Breakdown: one window, a whole side of the cube, breathing with the voice
    if hush > 0.01:
        z = f.cube.xyz[:, 2] > 1.17
        sill = f.cube.xyz[:, 1]
        blind = sill > 1.25 - 2.6 * (0.35 + 0.65 * h.held)  # the light comes down it as he sings
        rgb += c["pane"] * (z * blind * hush * alive * (0.50 + 0.5 * h.level))[:, None]
    rgb *= (1 - 0.35 * h.shine) * s.light

    # The man
    loud = max(h.level, st["sung"])
    size = (0.12 + 0.10 * loud + 0.05 * storm) * f.size
    above = up - height
    mine = spin < 0.10
    body = mine * np.clip((size - np.abs(above)) * 14, 0, 1)
    tail = 0.25 + 0.55 * h.shine + 0.5 * storm
    coat = mine * (above > 0) * np.clip(1 - above / tail, 0, 1) ** 1.5
    # He lands on nothing: his light spills a little way along the floor as it opens
    spill = g["floor"] * np.clip(1 - spin / 0.14, 0, 1) * np.clip(1 - (height + 1) / 0.5, 0, 1)
    see = min(1.0, 0.25 + 2 * alive) * s.hero_light
    rgb *= (1 - np.clip(body + coat, 0, 1) * see)[:, None]
    rgb += c["coat"] * ((coat * (0.25 + 0.55 * loud) + spill * 0.5) * see)[:, None]
    rgb += (c["man"] + 0.25 * loud) * (body * (0.55 + 0.6 * loud) * see)[:, None]
