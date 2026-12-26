"""A tambourine in the hand of someone who is seventeen. In the verse only the brass discs catch the light: two fat
pairs on the top rail and one on a front post, shivering apart and clapping shut on every beat, with the floor dark and
a run on the piano rolling through them. On the chorus the discs slam into one block, the block bursts into a solid
cream crown across the top, and hot rose pours down the posts. Then the crown turns, is tossed down to her hip and back
up, and claps between her hands.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Dancing Queen", "artist": "ABBA", "bpm": 100.77, "seconds": 230}
SWATCHES = {"brass": "#ff9c10", "cream": "#fff2d6", "plum": "#6a10a0", "rose": "#ff1464"}
DISC = 0.40  # metres


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    g = Place(cube)
    front = z > 0.9
    top = y > 0.93
    post = (np.abs(x) > 0.93) & (np.abs(z) > 0.93)
    lap = (np.arctan2(x, z) / TAU % 1.0).astype(np.float32)  # round the top, 0 in the middle of the front
    return {"hero": Hero("stab", 500, 2000), "voice": Hero("voice", 280, 1200), "score": Score(), "x": x, "y": y, "z": z,
            "front": front, "rail": front & top, "top": top, "post": post, "right": x > 0, "lap": lap,
            "fore": np.where(front, 1.0, 0.55).astype(np.float32), 
            "n": 0, "rolls": [], "fall": 0.0, "clap": 0.0, "side": 1}


def pair(d, apart):
    """Two fat discs either side of a middle, ``d`` metres from it, with ``apart`` metres of dark between them."""
    return np.abs(np.abs(d) - apart / 2 - DISC / 2) < DISC / 2


def render(f, rgb):
    st, c, a = f.state, f.colour, f.audio
    h, voice = st["hero"], st["voice"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    voice.hear(a, ear, f.dt, s.span)
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(rolls=[], n=0)
    if ear.beat:
        st["n"] += 1
    if s.drop:
        st["n"] = 0
    x, y, rail, front, post = st["x"], st["y"], st["rail"], st["front"], st["post"]
    p = a.beat if a.bpm else 0.5
    n, storm = st["n"], s.storm > 0.6 and s.togo > 90  # the last bars before a chorus hold back
    st["fall"] += beats * 0.75
    st["clap"] = 1.0 if ear.snap else st["clap"] * np.exp(-beats / 0.4)
    shut = float(np.exp(-p * 5))
    # shut on the beat, then trembling apart
    apart = 0.34 * np.clip(p * 4, 0, 1) * np.clip((1 - p) * 7, 0, 1) * (0.82 + 0.18 * np.sin(TAU * 4 * p))

    if h.note and (not st["rolls"] or st["rolls"][-1][0] > 0.9):  # a run on the piano
        st["rolls"] = st["rolls"][-2:] + [[0.0, st["side"]]]
        st["side"] = -st["side"]
    for one in st["rolls"]:
        one[0] += beats
    st["rolls"] = [one for one in st["rolls"] if one[0] < 2.6]

    if not storm:
        # --- the verse: three pairs of discs and nothing else but a little plum behind them
        hold = float(np.clip(s.togo / 6, 0.35, 1))
        hand = 1 if n // 16 % 2 == 0 else -1  # which post has the third pair
        discs = rail & (pair(x - 0.62, apart) | pair(x + 0.62, apart))
        discs |= front & post & (x * hand > 0) & ~st["top"] & pair(y + 0.05, apart)
        rgb += c["plum"] * (post * front * ~st["top"] * (y > -0.93) * (0.26 + 0.40 * voice.level) * st["fore"] * hold * alive)[:, None]
        for age, way in st["rolls"]:  # it runs along the top and down the post, the discs flaring as it goes by
            at = np.where(rail, x * hand + 1.3, 2.6 + 1.3 - y)
            where = (rail | (front & post & (x * hand > 0))) & (y > -0.93)
            rgb += c["cream"] * (where * (np.abs(at - 2.2 * age) < 0.16) * 0.8 * hold * alive)[:, None]
        rgb *= ~discs[:, None]
        rgb += (c["brass"] + (c["cream"] - c["brass"]) * 0.6 * shut) * (discs * (0.68 + 0.32 * shut) * hold * alive)[:, None]
        rgb *= s.light
        return

    since = s.since
    if since < 1.0:
        # --- the slap: the discs fly in along the rail and become one block
        go = min(1.0, since / 0.22)
        block = rail & (np.abs(np.abs(x) - 1.0 * (1 - go) - 0.36) < 0.36)
        rgb += c["cream"] * (block * 1.0 * alive)[:, None]
        hip = front & (np.abs(x) > 0.93) & (np.abs(y) < 0.36 * go)
        rgb += c["rose"] * (hip * alive)[:, None]
        rgb *= max(s.light, 0.9)
        return

    # --- the crown: a solid band across the front, points round the other three sides
    scene = s.scene % 4
    out = min(1.0, (since - 1.0) / 0.4) if since < 3 else 1.0
    turn = st["lap"] * 16 - (st["fall"] / 1.5 if scene == 1 else 0.0)
    points = np.abs(turn % 1.0 - 0.5) < np.where(front, 0.30, 0.17)
    crown = st["top"] & (points | (front & (scene != 1))) & (np.abs(x) < 0.4 + 1.1 * out)
    lift = 0.80 + 0.20 * shut
    pour = (y / 1.5 + st["fall"] + 0.25 * (x > 0)) % 1.0
    much = np.where(pour < 0.44, 1.0 - 0.9 * pour, 0.0)
    if scene == 1:  # a hand at a time, a bar each
        much = much * np.where((x > 0) == (n // 4 % 2 == 0), 1.0, 0.28)
    elif scene == 2:  # tossed down to her hip and back up every bar, the rose left hanging behind it
        t = (n % 4 + p) / 4
        height = 1.15 - 2.1 * np.sin(np.pi * t)
        ride = post & (np.abs(y - height) < 0.24)
        crown = crown & (abs(height - 1.15) < 0.5) | ride
        much = np.where(y > height, 0.75, 0.0)
    elif scene == 3:  # a clap between her hands
        crown = crown & ~front | rail & (pair(x, 0.9 * apart) | (np.abs(x) > 1.0))
        much = np.where(pair(y - 0.1, 1.6 * apart), 1.0, 0.16)
    shaft = post & ~st["top"] & (y > -0.93)
    rgb += c["rose"] * (shaft * much * st["fore"] * (0.80 + 0.20 * voice.level) * out * alive)[:, None]
    rgb *= ~crown[:, None]
    rgb += c["cream"] * (crown * st["fore"] * lift * alive)[:, None]
    # her heel, in the two bottom front corners, on the clap
    heel = front & (np.abs(x) > 0.93) & (y < -0.93)
    rgb += c["rose"] * (heel * st["clap"] * 0.9 * s.drive * alive)[:, None]
    for age, way in st["rolls"]:  # the piano is a dark notch running round the crown
        rgb *= (1 - 0.85 * (rail & (np.abs(x * way + 1.3 - 1.3 * age) < 0.13)))[:, None]
    rgb *= max(s.light, 0.0)
