"""Four capital letters, printed in gold. The front of the cube spells D, V, N, O, one letter for every beat, each
made from the edges it needs with the rest left dark. Every new letter flies in along the sides from far behind,
like the logo of an old film company, and the one before it is still fading on the back of the cube.

The drop stamps all four on top of each other: the whole front goes to solid foil for a moment with a hard white
glint running across it, then the letters are punched out one by one. Later the trails stream out of the screen,
and the four bars of the logo come off the wall and turn round the cube as one gold block. In the breakdown a thin,
dim outline of each letter is drawn slowly against midnight blue, and the singer's voice fills it in. Late in it
everything but the nib blacks out for the last beat of every eight. Later drops are stamped harder: four whole beats
of solid foil with a glint across it on each, the rest of the cube glowing deep orange. The one after the breakdown
then opens on the turning gold block.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, box, turned

API = 1
SONG = {"title": "DVNO", "artist": "Jus†ice", "bpm": 119.99, "seconds": 236}
SWATCHES = {"gold": "#ffae1a", "deep": "#c4500a", "glint": "#fff3cf", "midnight": "#0c1c8c"}


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    front, back = z > 0.8, z < -0.8
    side = (np.abs(x) > 0.8) & ~front & ~back
    post = np.abs(x) > 0.82
    rail = ~post
    d = post & (x < 0) | rail & (x < 0.50) | post & (x > 0) & (np.abs(y) < 0.55)
    v = post & (y > -0.05) | rail & (y < 0) & (np.abs(x) < 0.42)
    n = post | rail & (y > 0) & (x < -0.30) | rail & (y < 0) & (x > 0.30)
    o = rail & (np.abs(x) < 0.66) | post & (np.abs(y) < 0.66)
    shapes = np.stack((d, v, n, o))
    # How far round its own outline each light is, so a letter can be drawn
    pen = (np.arctan2(x, y) / (2 * np.pi)) % 1.0
    depth = np.clip((1 - z) / 2, 0, 1)
    return {"hero": Hero("voice", 260, 1300), "score": Score(fade=False), "xyz": np.asarray(cube.xyz, np.float32), "x": x, "y": y,
            "front": front, "back": back, "side": side, "shapes": shapes, "pen": pen, "depth": depth,
            "lane": at.lane.astype(np.float32), "foil": 0.72 + 0.28 * at.grain, "n": 0, "slowly": 0.0,
            "press": 0.0, "slam": 0.0, "glint": 9.0, "way": 1, "pull": 0.0, "roll": 0.0, "turn": 0.0,
            "fast": 0.0, "slow": 0.0, "since": 99.0, "began": 0, "drops": 0, "quiet": 0.0, "up": 0.0, "full": False, "dark": 0.0, "ago": 9.0, "base": 0, "backs": 0, "lifts": []}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, dt = s.ear, f.dt / s.span, f.dt
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(fast=0.0, slow=0.0, since=99.0, quiet=0.0, full=False, glint=9.0, drops=0, dark=0.0, base=0, backs=0, lifts=[])

    # --- where the song is: weighed by ear, as nothing marks its choruses ---------------------
    wave = f.audio.wave
    loud = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) else 0.3 * f.audio.bass
    if st["slow"] == 0:  # the first sound isn't a drop
        st["fast"] = st["slow"] = loud
    st["fast"] += (loud - st["fast"]) * (1 - np.exp(-dt / 0.35))
    st["slow"] += (loud - st["slow"]) * (1 - np.exp(-dt / 8))
    st["since"] += beats
    rested = st["quiet"] > 16
    st["quiet"] = st["quiet"] + beats if ear.drive < 0.6 else max(0.0, min(st["quiet"], 6.0) - 6 * beats)
    if st["quiet"] > 5:
        st["full"] = False
    hit = ear.beat or ear.kick
    strong = ear.drive > 0.7 and alive > 0.6 and s.opened >= 16  # it starts without its full weight
    land = s.drop and st["since"] > 8 or hit and st["since"] > 24 and strong and (st["fast"] > 1.3 * st["slow"] or not st["full"] and st["quiet"] < 0.5)
    # Out of a breakdown, land on the very jump in loudness if the low end comes with it. Failing that, on a beat
    # once there's weight under it.
    lift = st["fast"] / max(st["slow"], 1e-6)
    st["lifts"] = st["lifts"][-15:] + [(f.t, lift)]
    jump = lift - min(v for t, v in st["lifts"] if f.t - t < 0.22)
    st["ago"] = 0.0 if hit or ear.snap else st["ago"] + beats
    st["up"] = st["up"] + beats if ear.drive > 0.5 else 0.0
    if not st["full"] and st["since"] > 24 and s.opened >= 16:
        land = land or hit and (st["up"] > 0.3 and lift > 1.2 or st["up"] > 1.4 and lift > 1.1)
        land = land or rested and ear.drive > 0.1 and lift > 1.05 and jump > 0.18 and st["ago"] < 0.5
    if land:
        # A drop out of a breakdown opens on the turning block, the next such on the double printing. Others go on a scene.
        if st["drops"] and not st["full"]:
            st["base"], st["backs"] = (2, 3)[st["backs"] % 2], st["backs"] + 1
        elif st["drops"]:
            st["base"] = (st["base"] + (ear.beats - st["began"]) // 32 + 1) % 4
        st.update(full=True, since=0.0, began=ear.beats, slam=1.0, glint=0.0, quiet=0.0, turn=0.6, dark=0.0)
        st["drops"] += 1
        st["n"] = -1
    full = st["full"]
    scene = ((ear.beats - st["began"]) // 32 + st["base"]) % 4 if full else -1
    stamped = full and st["since"] < (4.0 if st["drops"] > 1 else 1.9)
    # Deep in a breakdown the last beat or so of every eight is black, as that's where the music comes back
    hold = not full and st["quiet"] > 20 and (st["quiet"] + 1.6) % 8 < 2.1
    st["dark"] += (hold - st["dark"]) * (1 - np.exp(-beats / 0.12))

    if hit:
        st["press"] = 1.0
        st["n"] += 1
    if stamped and st["drops"] > 1:  # across the stamp once a beat, counted from the landing, as kicks can be hard to hear
        if land or st["since"] % 1.0 < beats:
            st["glint"], st["way"], st["press"] = 0.0, -st["way"], 1.0
    elif ear.snap and st["glint"] > 1.5:
        st["glint"], st["way"] = 0.0, -st["way"]
    st["press"] *= np.exp(-beats / 0.6)
    st["slam"] *= np.exp(-beats / 2)
    st["glint"] += beats
    st["pull"] += (max(ear.rumble, 0.2) - st["pull"]) * (1 - np.exp(-beats / 0.15))
    st["roll"] += beats * (0.25 + 0.9 * st["pull"])
    x, y, front, back, side, depth = (st[k] for k in ("x", "y", "front", "back", "side", "depth"))
    foil, gold, deep = st["foil"], c["gold"], c["deep"]
    press, n = st["press"], st["n"]

    if not full:
        # --- a thin outline, a letter for every four beats --------------------------------------------
        st["slowly"] += beats * alive / 4
        now = int(st["slowly"]) % 4
        done = st["slowly"] % 1.0
        shape = front & st["shapes"][now]
        drawn = shape & (st["pen"] < 1.4 * done)
        nib = shape & (np.abs(st["pen"] - 1.4 * done) < 0.03)
        rgb += gold * (drawn * (0.10 + 0.06 * press + 0.34 * h.level) * alive)[:, None]
        rgb += c["midnight"] * ((front & ~drawn) * 0.20 * alive)[:, None]
        rgb += c["midnight"] * (back * (0.30 + 0.5 * ear.rumble) * alive)[:, None]
        rgb *= 1 - st["dark"]
        rgb += c["glint"] * (nib * alive)[:, None]
    elif stamped and st["drops"] > 1:
        # --- the big stamp: the whole front is foil, and everything behind it glows like hot metal ---
        rgb += gold * (front * foil * (0.80 + 0.35 * press) * alive)[:, None]
        rgb += c["glint"] * (front * 0.35 * press**3 * alive)[:, None]
        rgb += deep * (~front * (0.62 + 0.38 * press) * alive)[:, None]
    elif scene in (0, 1, 3):
        now = n % 4
        shape = st["shapes"][now]
        if stamped:  # stamped flat
            shape = np.ones_like(shape)
        body = front & shape
        rgb += gold * (body * foil * (0.62 + 0.40 * press + 0.3 * st["slam"]) * alive)[:, None]
        rgb += c["glint"] * (body * (0.35 * press**3 + 0.25 * h.level) * alive)[:, None]
        # what's left of the frame is midnight, so the letter is punched out of it
        rgb += c["midnight"] * ((front & ~shape) * (0.14 + 0.38 * ear.rumble) * alive)[:, None]
        if scene == 0:  # the letter before it, on the back
            last = back & st["shapes"][(n - 1) % 4]
            rgb += deep * (last * (0.25 + 0.55 * press) * alive)[:, None]
            fly = side & (np.abs(depth - press) < 0.16 + 0.35 * st["pull"])  # and the next flies up the sides
            rgb += (gold * 0.6 + deep * 0.4) * (fly * 0.9 * alive)[:, None]
        else:  # long trails streaming out of the screen, thicker as the bass opens
            dash = ((depth * 2.5 + st["roll"] + 0.6 * st["lane"]) % 1.0) < 0.25 + 0.35 * st["pull"]
            rgb += (gold * 0.45 + deep * 0.55) * (side & dash)[:, None] * ((1.05 - 0.6 * depth) * alive)[:, None]
            if scene == 3:  # the same letter again behind it, like a second printing
                rgb += deep * ((back & shape) * (0.3 + 0.6 * press) * alive)[:, None]
    else:
        # --- the logo turns as one block, gold where it cuts the frame -------------------------------
        st["turn"] += beats * np.pi / 8 * (0.6 + 0.8 * press)
        p = turned(st["xyz"], yaw=st["turn"])
        slot = np.abs((p[:, 0] / 1.85 * 2 + 40) % 1.0 - 0.5) < 0.42
        solid = (box(p, 1.9, 1.5, 0.95) < 0) & slot
        rgb += gold * (solid * foil * (0.80 + 0.45 * press) * alive)[:, None]
        rest = front & st["shapes"][n % 4] & ~solid  # the letters go on behind it, in the shade
        rgb += deep * (rest * (0.70 + 0.45 * press) * alive)[:, None]
        rgb += c["midnight"] * (((back | front) & ~solid & ~rest) * (0.3 + 0.4 * ear.rumble) * alive)[:, None]

    # --- the glint: a hard slanted bar that crosses the foil on the clap ----------------------------------
    if st["glint"] < 1.2 and full:
        across = (x + 0.45 * y) * st["way"] - (-1.6 + 3.2 * st["glint"] / 0.9)
        shine = front & (np.abs(across) < 0.17) | front & (np.abs(across + 0.33) < 0.05)
        rgb[shine] = c["glint"] * alive
