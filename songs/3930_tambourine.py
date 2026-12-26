"""A tambourine in the hand of someone who is seventeen.

The hoop hangs in the front of the frame and only the pairs of little brass discs in its rim are lit. They
shiver apart, then close together with a flash on each beat. A run down the piano is one lazy roll of the
wrist: glitter pours round the rim and pools along the floor. The chorus slaps it on her hip, rose light in
the bottom corners, and it flips flat and spins up over her head, a crown of gold on plum, showering its
light down the posts. Then two hoops turn against each other, the crown steps down to the floor and up
again, and the hoop is tossed over and back every bar.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Dancing Queen", "artist": "ABBA", "bpm": 100.77, "seconds": 230}
SWATCHES = {"brass": "#ffa820", "bright": "#fff0c4", "plum": "#58107c", "rose": "#ff2c78"}
TAU = 2 * np.pi


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    # Glitter comes in flecks big enough to see: one number for every 14 cm of frame
    q = np.floor(cube.xyz / 0.14).astype(int)
    fleck = (np.sin(q @ np.array([12.9898, 78.233, 37.719])) * 43758.5453 % 1.0).astype(np.float32)
    g = Place(cube)
    hip = np.linalg.norm(cube.xyz[:, None] - cube.corner_xyz[[1, 5]][None], axis=2).min(axis=1)
    post = (np.abs(x) > 0.9) & (np.abs(z) > 0.9)
    return {"hero": Hero("stab", 500, 2000), "voice": Hero("voice", 280, 1200), "score": Score(), "at": g,
            "x": x, "y": y, "z": z, "front": z > 0.9, "fleck": fleck, "lane": g.lane.astype(np.float32),
            "post": np.where(post, np.where(z > 0, 1.0, 0.55), 0.0).astype(np.float32), "hip": hip.astype(np.float32),
            "clock": np.arctan2(x, y) / TAU, "tilt": 0.0, "spin": 0.0, "n": 0, "rolls": [], "pool": 0.0, "fall": 0.0, "twinkle": 0.0}


def hoop(st, tilt, spin, open_, wide=0.24, away=1.15, pairs=8):
    """The discs of a hoop. ``tilt`` 0 faces the crowd, a quarter turn lies flat over her head."""
    s, c = np.sin(tilt), np.cos(tilt)
    off = st["y"] * s + st["z"] * c - away
    turn = np.arctan2(st["y"] * c - st["z"] * s, st["x"]) / TAU * pairs - spin
    gap = 0.12 + 0.10 * open_
    disc = np.abs(np.abs(turn % 1.0 - 0.5) - gap)
    return np.clip((0.105 - disc) / 0.02, 0, 1) * np.clip((wide - np.abs(off)) / 0.03, 0, 1)


def render(f, rgb):
    st, c, a = f.state, f.colour, f.audio
    h, voice = st["hero"], st["voice"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    voice.hear(a, ear, f.dt, s.span)
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(rolls=[], pool=0.0, tilt=0.0)
    if ear.beat:
        st["n"] += 1
    if s.drop:
        st["n"] = 0
    p = a.beat if a.bpm else 0.5
    n, storm = st["n"], s.storm > 0.6
    scene = s.scene % 4 if storm else -1
    st["spin"] += beats * (0.5 if storm else 0.12)
    st["fall"] += beats * 0.75
    st["twinkle"] += beats * 1.6
    # Closed on the beat, then trembling apart
    open_ = np.clip(p * 4, 0, 1) * np.clip((1 - p) * 8, 0, 1) * (0.75 + 0.25 * np.sin(TAU * 4 * p))
    close = np.exp(-p * 5) * alive

    flat = np.pi / 2
    want = flat if scene in (0, 2) or scene == 3 and n // 4 % 2 == 0 else 0.0
    st["tilt"] += (want - st["tilt"]) * (1 - np.exp(-beats / 0.22))
    tilt = st["tilt"] + 0.05 * np.sin(TAU * st["fall"] / 8)
    hold = 1.0 if storm else float(np.clip(s.togo / 8, 0.4, 1)) * 0.62

    # --- plum, very low, so the brass has something to shine on
    rgb += c["plum"] * ((0.20 + 0.45 * voice.level * np.clip(0.6 - np.abs(st["y"] - 0.2), 0, 1)) * st["post"] * alive * hold)[:, None]

    # --- light poured down the posts
    if storm:
        drop = (st["y"] / 1.6 + st["fall"] + st["lane"]) % 1.0
        shower = (drop < 0.34) * (0.35 + 0.65 * (1 - drop / 0.34)) * st["post"]
        warm = np.clip((st["y"] + 1.3) / 2.6, 0, 1)[:, None]
        rgb += (c["rose"] + (c["brass"] - c["rose"]) * warm) * (shower * (0.9 if scene in (0, 3) else 0.6) * alive)[:, None]

    # --- the hoop, and in the chorus what it does
    ring = hoop(st, tilt, st["spin"], open_)
    level = 0.70 + 0.30 * close + 0.2 * voice.level
    if scene == 1:    # two of them, turning against each other
        ring = np.maximum(ring, 0.75 * hoop(st, 0.0, -st["spin"], open_, away=-1.15))
    elif scene == 2:  # the crown steps down to the floor and back up, a step a beat
        place = (1.15, 0.4, -0.4, -1.15, -1.15, -0.4, 0.4, 1.15)[n % 8]
        flat_ring = np.clip((0.26 - np.abs(st["y"] - place)) / 0.03, 0, 1)
        if abs(place) < 1:
            ring = 0.35 * ring + flat_ring
        else:
            ring = 0.35 * ring + hoop(st, flat, st["spin"], open_, away=place)
    elif not storm:   # an echo on the far side
        ring = np.maximum(ring, 0.45 * hoop(st, 0.0, -st["spin"], open_, away=-1.15))
    ring = np.minimum(ring, 1.0)
    rgb *= (1 - 0.8 * ring)[:, None]
    rgb += (c["brass"] + (c["bright"] - c["brass"]) * min(1.0, 0.9 * close)) * (ring * level * hold * alive)[:, None]

    # --- a run on the piano: the glitter goes round the rim and settles
    if h.note and (not st["rolls"] or st["rolls"][-1][0] > 0.9):
        st["rolls"] = st["rolls"][-2:] + [[0.0, 1 if len(st["rolls"]) % 2 else -1]]
        st["pool"] = min(1.0, st["pool"] + 0.3)
    st["pool"] *= np.exp(-beats / 5)
    spark = np.square(np.sin(np.pi * (st["fleck"] * 7 + st["twinkle"])))
    for one in st["rolls"]:
        one[0] += beats
        head = one[1] * (0.05 + 0.28 * one[0])  # from the top, round to the floor
        behind = ((head - st["clock"]) * one[1]) % 1.0
        pour = np.clip(1 - behind / 0.24, 0, 1) * (st["fleck"] < 0.7) * st["front"] * np.clip((2.4 - one[0]) * 2, 0, 1)
        rgb += c["bright"] * (pour * (0.35 + 0.65 * spark) * alive * max(hold, 0.55))[:, None]
    st["rolls"] = [one for one in st["rolls"] if one[0] < 2.4]
    floor = (st["y"] < -0.95) & (st["fleck"] < 0.75 * st["pool"])
    rgb += c["brass"] * (floor * (0.3 + 0.7 * spark) * np.where(st["front"], 1.0, 0.5) * hold * alive)[:, None]

    # --- on the hip
    slap = ear.thump * s.drive * alive * (1.0 if storm else 0.45)
    rgb += c["rose"] * (np.clip((0.35 + 0.25 * ear.thump - st["hip"]) / 0.05, 0, 1) * slap)[:, None]
    rgb *= max(s.light, 0.0)
