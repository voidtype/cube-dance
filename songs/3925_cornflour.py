"""Cornflour and water on a bass speaker. Wet, it's deep pink and it moves; hard, it's dry cream and it doesn't.
A fat puddle lies along the floor and shivers when something is played near it. When the sub starts it stands up:
lumpy, uneven fingers climb all four posts, hop, bend over the top corners and grab each other along the roof.
Cut the bass and they slump where they are. When the sub comes back it's punched: the puddle goes hard as a brick,
leaves the cone in one piece and jams under the roof, a solid cream block across the roof and the top third of the
posts. It stays for a bar, cracks with pink showing through, and comes down in drips. Each time it lands it moves
another way: climbing by turns, holding hands over the top, or hanging from the roof."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Bounce", "artist": "ZEKE BEATS", "bpm": 140, "seconds": 184}
SWATCHES = {"wet": "#ff0c6c", "deep": "#a0004c", "dry": "#ffe6b4", "cone": "#2c1c4c"}
HOLD, MELT = 4.0, 8.0         # beats the brick is whole, and when the last of it has let go
CUT = 0.43                    # metres up: the top third of the posts and the roof


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    lane = np.zeros(cube.n, np.float32)
    for run, phase in zip(cube.runs, cube.rng.random(len(cube.runs))):
        lane[run] = phase
    post = (np.abs(x) > 1.0) & (np.abs(z) > 1.0)
    roof, floor = (y > 1.0) & ~post, (y < -1.0)
    inward = 1.3 - np.where(np.abs(x) > 1.0, np.abs(z), np.abs(x))     # along a rail, from its nearest corner
    skin = np.flatnonzero(post | roof)
    climb = np.where(post, y + 1.3, 2.6 + inward)[skin].astype(np.float32)
    hang = np.where(post, 1.3 - y, 0.0)[skin].astype(np.float32)
    finger = ((x > 0) + 2 * (z < 0))[skin]                              # 0 and 1 are the front posts
    depth = (roof & (np.abs(x) > 1.0))[skin]                            # the rails that run to the back
    # The brick breaks into lumps about a hand wide, which let go one after another
    lump = np.floor(x / 0.33) * 12.9898 + np.floor(y / 0.33) * 78.233 + np.floor(z / 0.33) * 37.719
    piece = (np.abs(np.sin(lump) * 43758.5453) % 1.0).astype(np.float32)
    seam = np.minimum(np.minimum(x / 0.33 % 1, y / 0.33 % 1), z / 0.33 % 1) < 0.16
    low = np.flatnonzero(floor)
    return {"hero": Hero("bass", 60, 300), "score": Score(fade=False), "y": y, "lane": lane, "piece": piece, "seam": seam,
            "post": np.flatnonzero(post), "py": y[post], "plane": lane[post], "skin": skin, "climb": climb, "hang": hang,
            "finger": finger, "depth": depth, "slane": lane[skin], "low": low, "ly": y[low] + 1.3, "llane": lane[low],
            "wavy": (5 * x + 4 * z)[low], "ring": np.hypot(x, z)[low], "tall": np.zeros(4), "speed": np.zeros(4),
            "goal": np.zeros(4), "sub": 0.0, "now": 0.0, "top": 0.05, "gone": 0.0, "heard": 0.0, "count": 0.0,
            "air": 99.0, "hits": 0, "backs": 0, "wave": 0.0, "shake": 0.0, "hop": 0, "jolt": 0.0}


def weight(f):
    """How heavy the low end is right now. The waveform isn't levelled, so quiet parts stay quiet."""
    wave = f.audio.wave
    if wave is None or len(wave) < 32:
        return 0.3 * f.audio.bass
    total = np.cumsum(np.asarray(wave).mean(axis=1, dtype=np.float64))
    n = max(1, len(total) // 16)
    return float(np.sqrt(np.mean(np.square((total[n:] - total[:-n]) / n))))


def add(rgb, idx, tone, much):
    rgb[idx] += tone * np.asarray(much, np.float32)[:, None]


def render(f, rgb):
    v, c, h = f.state, f.colour, f.state["hero"]
    s = v["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = 0.0 if f.freeze else dt / s.span
    if f.discontinuity:
        v["tall"][:] = v["speed"][:] = 0
        v.update(air=99.0, gone=0.0, sub=0.0, now=0.0, heard=0.0, count=0.0, top=0.05, hits=0, backs=0)
    alive = min(1.0, 5 * f.energy)

    # --- how much sub there is, and whether it has just come back ----------------------------
    low = weight(f) if dt > 0 else v["now"]
    v["now"] += (low - v["now"]) * (1 - np.exp(-dt / (0.02 if low > v["now"] else 0.12)))
    now, top = v["now"], v["top"]
    v["heard"] += beats
    v["count"] += beats
    v["air"] += beats
    if now < 0.36 * top:
        v["gone"] += beats
    back = v["gone"] > 2.5 and now > 0.60 * top and now > 0.25
    heavier = now > 1.15 * top and now > 0.30 and v["heard"] > 40 and not v["hits"]
    again = v["hits"] and v["count"] % 32 > 11.8 and v["count"] % 32 < 14 and ear.kick and now > 0.5 * top
    if v["air"] > 9 and (back or heavier or again):
        v["air"] = 0.0
        v["hits"] += 1
        if not again:
            v["backs"] += 1
            v["count"] = 0.0
        v["tall"][:], v["speed"][:] = 0.05, 0.0
    if now > 0.60 * top:
        v["gone"] = 0.0
    v["top"] = max(now, top * np.exp(-dt / 60))
    want = np.clip((now / v["top"] - 0.25) / 0.45, 0, 1) * np.clip((now - 0.12) / 0.12, 0, 1)
    v["sub"] += (want - v["sub"]) * (1 - np.exp(-dt / (0.03 if want > v["sub"] else 0.16)))
    sub, air = v["sub"], v["air"]
    v["wave"] += beats
    v["shake"] = 1.0 if ear.snap or h.note else v["shake"] * np.exp(-beats / 0.35)
    v["jolt"] = 1.0 if ear.kick or ear.snap else v["jolt"] * np.exp(-beats / 0.25)
    way = (v["hits"] + v["backs"]) % 3

    # --- fingers: springs, pushed up by the sub and let go without it --------------------------
    soft = float(np.clip((air - 5.5) / 1.5, 0, 1))      # there are none while it's a brick
    if ear.kick or h.note:
        v["hop"] += 1
        i = v["hop"] % 2
        if way == 0:      # by turns, corner to corner
            v["goal"][:] = (3.4, 1.3, 1.0, 3.0) if i else (1.1, 3.6, 3.1, 1.4)
        elif way == 1:    # the front pair hold hands over the top, then duck while the back pair do
            v["goal"][:] = (4.0, 4.0, 1.5, 1.1) if v["hop"] % 4 < 2 else (2.0, 1.4, 3.9, 3.9)
        else:             # hanging: one long, one short
            v["goal"][:] = (2.2, 0.8, 1.3, 1.9) if i else (0.7, 2.4, 2.0, 0.9)
        v["speed"] += (4.5 if sub > 0.4 else 2.2) * soft * np.array([1 - 0.6 * i, 0.4 + 0.6 * i, 0.4 + 0.6 * i, 1 - 0.6 * i])
    up = sub * soft
    to = 0.25 + v["goal"] * up
    if up < 0.2:          # no bass: fingers ooze up for a look, one after the other
        look = np.maximum(0, np.sin(np.pi * v["wave"] / 8 + np.array([0, np.pi, 0.5 * np.pi, 1.5 * np.pi])))
        to = to + 1.6 * look * soft
    pull, drag = (60.0, 7.0) if up > 0.2 else (16.0, 6.5)
    step = min(dt, 0.04)
    v["speed"] += (pull * (to - v["tall"]) - drag * v["speed"]) * step
    v["tall"] = np.clip(v["tall"] + v["speed"] * step, 0.05, 4.1)
    if soft > 0:
        along = v["hang"] if way == 2 else v["climb"]
        # every strip of a finger ends somewhere else, and it bulges on the way up
        ragged = 0.42 * (v["slane"] - 0.5) + 0.07 * np.sin(5 * along + 6 * v["wave"])
        away = v["tall"][v["finger"]].astype(np.float32) + ragged - along
        flesh = np.clip(away * 25, 0, 1)
        if way != 2:      # over the corner and towards the back only while the push is on
            flesh = flesh * np.where(v["depth"] & (along > 3.2), 0.0, 1.0)
        bulge = np.sin(4.2 * along - 2.5 * v["wave"] + 7 * v["slane"])
        meat = np.clip(0.55 + 0.6 * bulge, 0.12, 1.0)
        head = np.clip(1.5 - np.abs(away - 0.22) / 0.24, 0, 1) * flesh
        glow = alive * soft * (0.60 + 0.40 * max(up, 0.5 * v["shake"]))
        add(rgb, v["skin"], c["deep"], flesh * meat * glow)
        add(rgb, v["skin"], c["wet"], (0.45 * flesh * (bulge > 0.25) + 1.0 * head) * glow)

    # --- the puddle, and the cone it lies on ---------------------------------------------------
    here = 1.0 if air > 8 else float(np.clip((air - 5.0) / 2, 0, 1))
    swell = np.sin(v["wavy"] + 3 * v["wave"]) + 0.6 * np.sin(1.7 * v["wavy"] - 2 * v["wave"])
    thick = 0.14 + 0.13 * swell * (0.4 + 0.6 * max(v["shake"], up)) + 0.10 * v["llane"]
    pool = np.clip((thick - v["ly"]) * 30, 0, 1)
    ripple = np.sin(9 * v["ring"] - 7 * v["wave"]) > 0
    add(rgb, v["low"], c["wet"], pool * (0.22 + 0.55 * v["shake"] * ripple + 0.2 * up) * alive * here)
    add(rgb, v["low"], c["cone"], (1 - pool * here) * (0.18 + 0.6 * sub) * alive)

    # --- punched: a brick, all in one piece ----------------------------------------------------
    if air < MELT:
        y, piece = v["y"], v["piece"]
        rise = min(1.0, air / 0.5)
        lift = (1 - (1 - rise) ** 2) * 1.73 - 1.73 + 0.03 * v["jolt"] * (rise == 1)
        block = (y > CUT + lift) & (y < 1.40 + lift)
        rgb *= np.where(block, 0.0, 0.25 if air < HOLD else 1.0)[:, None].astype(np.float32)
        loose = np.clip((air - HOLD - 2.6 * piece) * 2.5, 0, 1)            # each lump lets go in its own time
        crack = v["seam"] & (piece < (air - 2.2) / 2.0)                   # the seams open before it does
        firm = block * (1 - loose)
        rgb += c["dry"] * (firm * ~crack * (0.88 + 0.35 * v["jolt"] * (air < HOLD)))[:, None].astype(np.float32)
        rgb += c["wet"] * (block * (crack * (1 - loose) + 0.9 * loose * np.exp(-np.maximum(0, air - HOLD - 2.6 * piece) / 0.7) * np.clip((MELT - air) / 1.5, 0, 1)))[:, None].astype(np.float32)
        if air > HOLD:    # drips run down the posts, each strip its own
            fall = np.maximum(0, air - HOLD - 1.2 * v["plane"])
            tip = CUT - 0.42 * fall**1.6
            under = v["py"] < CUT
            stream = under * np.clip((v["py"] - tip) * 30, 0, 1) * np.clip((0.9 - (v["py"] - tip)) * 2, 0.15, 1)
            bead = under * np.clip(1.6 - np.abs(v["py"] - tip - 0.08) / 0.11, 0, 1)
            fade = alive * float(np.clip((MELT - air) / 1.5, 0, 1))
            add(rgb, v["post"], c["deep"], stream * fade)
            add(rgb, v["post"], c["wet"], bead * 1.2 * fade)
