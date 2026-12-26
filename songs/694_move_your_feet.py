"""Trainers slung over a street wire. In the verses pairs of chunky pixel shoes, red, sky blue and custard with
fat white soles, dangle by their laces from the top of the frame and kick on the beat, left then right. In the
chorus the laces snap: the shoes drop to the floor and the two front posts turn into giant tracksuit legs that
stamp, one foot a beat, knocking square pixels along the floor. Hands clap on the top rail with the snare
and the singing is a row of pixels between them. Each chorus has a new outfit and a new step.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Move Your Feet", "artist": "Junior Senior", "bpm": 118.88, "seconds": 181}
SWATCHES = {"red": "#ff1a20", "sky": "#1f9dff", "custard": "#ffc928", "white": "#ffffff", "navy": "#1a22a8",
            "pink": "#ff4fa0"}
PIXEL = 0.13
# Shoe, trousers, the shoe on the other foot
OUTFIT = (("red", "sky", "custard"), ("custard", "red", "sky"), ("sky", "custard", "red"), ("red", "pink", "sky"))


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in cube.xyz.T)
    snap = lambda v: (np.floor(v / PIXEL + 1e-4) * PIXEL + PIXEL / 2).astype(np.float32)
    column = (np.abs(x) > 0.85) & (np.abs(z) > 0.85)     # posts with their corner pieces
    front = z > 0.85
    strip = np.zeros(cube.n, int)                       # which strip along an edge, to draw thin lines
    for i, part in enumerate(cube.runs):
        strip[part] = i
    beam = np.abs(y) > 1.02
    return {
        "hero": Hero("voice", 330, 1500), "score": Score(), "x": x, "y": y, "z": z, "px": snap(x), "py": snap(y),
        "pz": snap(z), "column": column, "front": front, "right": x > 0, "thin": strip % 3 == 0,
        "top": front & (y > 0.85) & (np.abs(x) < 1.03), "floor": front & (y < -0.85) & (np.abs(x) < 1.03),
        "side_floor": ~front & (y < -1.02) & (np.abs(x) > 1.02), "side_top": ~front & (y > 1.02) & (np.abs(x) > 1.02),
        "back_beam": (z < -1.02) & beam & (np.abs(x) < 1.1), "low": (y < np.where(y < 0, -1.27, 1.27)),
        "legs": [np.flatnonzero(column & front & (x < 0)), np.flatnonzero(column & front & (x > 0)),
                 np.flatnonzero(column & ~front & (x > 0)), np.flatnonzero(column & ~front & (x < 0))],
        "hang": 1.0, "vel": 0.0, "since": 9.0, "step": 0, "clap": 0.0, "claps": 0, "ring": 9.0, "tone": 0, "row": 0.0,
        "walk": 0, "chorus": False, "stamped": 0.0, "songs": 0,
    }


def smooth(now, to, dt, slow):
    return now + (to - now) * (1 - np.exp(-dt / max(slow, 1e-4)))


def shoe(rgb, idx, d, body, white, level, extra=None):
    """A high-top seen from the side, standing on d = 0: sole, upper with a stripe, collar."""
    sole = (d >= 0) & (d < 0.15)
    upper = (d >= 0.15) & (d < 0.68)
    stripe = (d >= 0.36) & (d < 0.46)
    rgb[idx] *= (~(sole | upper))[:, None]
    rgb[idx] += (white * ((sole | stripe) * 0.85)[:, None] + body * (upper & ~stripe)[:, None]) * level


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, span = s.ear, s.span
    beats = dt / span
    alive = min(1.0, 3 * f.energy)
    song = f.track if f.track and f.track.phrase else None
    chorus = s.since < 16 or (song.phrase.kind == "chorus" if song else s.storm > 0.7)
    if f.discontinuity:
        st.update(hang=0.0 if chorus else 1.0, vel=0.0, since=9.0, ring=9.0)
    if chorus and not st["chorus"]:                 # a new outfit and a new step every time
        st["songs"] += 1
        st["vel"] = -1.6
    st["chorus"] = chorus
    if f.discontinuity:
        st["songs"] = int(chorus)
    turn = max(st["songs"], 1) - 1
    outfit = [c[k] for k in OUTFIT[turn % 4]]
    style = (turn + ear.beats // 32) % 3

    # Laces hold the shoes up in the verse. In the chorus they fall, and bounce once.
    if chorus:
        st["vel"] -= 7.0 * beats
        st["hang"] += st["vel"] * beats
        if st["hang"] < 0:
            st["hang"], st["vel"] = 0.0, -0.28 * st["vel"] if st["vel"] < -1.2 else 0.0
    else:
        st["vel"] = 0.0
        st["hang"] = smooth(st["hang"], 1.0, dt, 0.8 * span)
    hang = st["hang"]
    down = float(np.clip(1 - 2.5 * hang, 0, 1))

    # The step. Each beat one foot lands as the other goes up.
    st["since"] += beats
    st["ring"] += beats
    if ear.beat or ear.kick and st["since"] > 0.8:
        st["step"] += 1
        st["since"] = 0.0
        st["ring"] = 0.0
        st["stamped"] = 1.0
    if ear.snap:
        st["clap"] = 1.0
        st["claps"] += 1
    st["clap"] *= np.exp(-dt / (0.42 * span))
    st["stamped"] *= np.exp(-dt / (0.35 * span))
    if h.note:
        st["tone"] += 1
    way = min(1.0, st["since"])
    go = 0.35 + 0.65 * s.drive
    arc = float(np.sin(np.pi * way)) * go
    foot = st["step"] % 2
    big = 0.55 + 0.45 * s.drive

    # --- the legs, front pair for the crowd and a back pair out of step ------------------------
    for n, idx in enumerate(st["legs"]):
        front = n < 2
        mine = (n + foot) % 2 == 0
        if style == 2 and down > 0.5:
            lift = 0.62 * arc                                         # both feet jump
        elif style == 1 and down > 0.5:                                # double time
            lift = 0.50 * go * abs(float(np.sin(np.pi * (st["since"] % 0.5) * 2))) * (mine == (st["since"] % 1.0 < 0.5))
        else:
            lift = (0.66 if down > 0.5 else 0.52) * arc * mine
        rest = 0.24 if n % 2 else 0.02                                # laces of different lengths
        base = -1.30 + hang * (rest + 1.30) + lift
        base = round(base / PIXEL) * PIXEL
        y = st["y"][idx]
        d = y - base
        level = (1.0 if front else 0.55) * alive * big
        above = d >= 0.68
        shoe_tone = outfit[0] if n % 2 == 0 else outfit[2]
        if down > 0.01 and front:
            # a tracksuit leg, with a white stripe and a crease that jumps at the knee
            knee = np.abs(d - 1.35) < 0.07
            leg = above * ~knee * (d < 0.80 + 3.0 * down)
            line = st["thin"][idx]
            rgb[idx] += (outfit[1] * (leg * ~line * 0.62)[:, None] + c["white"] * (leg * line * 0.55)[:, None]) * level
        if down < 0.99:
            lace = above * st["thin"][idx] * (np.floor(y / PIXEL).astype(int) % 2 == 0)
            snapped = (y > 1.3 - 2.6 * hang) if not chorus else (d < 0.68 + 1.6 * hang)
            rgb[idx] += c["white"] * (lace * snapped * 0.55 * level)[:, None]
        shoe(rgb, idx, d, shoe_tone, c["white"], level)
        if hang > 0.4 and front:                                                 # its partner, lower down, kicks on the other foot
            low = hang * 2.6 - 3.84 + (0.0 if n % 2 else 0.13) + 0.39 * arc * (not mine)
            shoe(rgb, idx, y - round(low / PIXEL) * PIXEL, shoe_tone, c["white"], level * 0.85)

    # --- the street wire along the top, and more shoes on it --------------------------------------
    top, px = st["top"], st["px"]
    if hang > 0.05:
        wire = min(1.0, hang * 1.5) * alive * big
        rgb += c["navy"] * ((top | st["side_top"]) * 0.22 * wire)[:, None]
        swing = PIXEL * round(1.7 * arc * (1 if foot else -1))
        for i, at in enumerate((-0.845, -0.325, 0.325, 0.845)):
            tone = (c["custard"], c["custard"], c["red"], c["red"])[i]
            block = top & (np.abs(px - at - swing) < 0.14)
            rgb[block] = (np.where(st["low"][block, None], c["white"] * 0.85, tone)) * wire
        for i, at in enumerate((0.55, 0.05, -0.55)):
            block = st["side_top"] & (np.abs(st["pz"] - at - swing * (i % 2 * 2 - 1)) < 0.10)
            rgb[block] = (c["sky"], c["custard"], c["red"])[(i + foot) % 3] * (0.75 * wire)
        # Shadows of the kicking feet: square pixels on the floor, bigger with the bass
        reach = 0.20 + 0.75 * ear.rumble * s.drive
        gap = np.abs(px - (0.62 if foot else -0.62))
        tile = st["floor"] & (gap < reach) & (np.round(px / PIXEL - 0.5).astype(int) % 2 == 0)
        rgb += c["sky"] * (tile * wire * (0.35 + 0.6 * st["stamped"]))[:, None]

    # --- the floor in the chorus: toes, and pixels knocked along by each stamp ------------------------
    if down > 0.05:
        lit = down * alive * big
        ring = st["ring"]
        both = style == 2
        for n, sign in enumerate((-1, 1)):
            toe = st["floor"] & (px * sign > 0.62) & (px * sign < 1.02)
            planted = 1.0 if both and (way > 0.85 or way < 0.2) else float((n + foot) % 2 == 1) if not both else 0.0
            tone = outfit[0] if n == 0 else outfit[2]
            rgb[toe] += np.where(st["low"][toe, None], c["white"] * 0.8, tone) * (planted * lit)
            if both or planted:
                out = 1.15 - np.floor(ring * 14) * PIXEL
                hit = st["floor"] & (np.abs(px * sign - out) < 0.21)
                rgb += c["custard"] * (hit * (ring < 1) * lit)[:, None]
        # The side rails: footprints walking to the crowd, a step a beat
        mark = (np.floor((st["pz"] + 1.3) / 0.39).astype(int) - st["step"]) % 4 == 0
        side = np.where(st["right"], outfit[0][:, None], outfit[2][:, None]).T
        rgb += side * (st["side_floor"] * mark * lit * 0.85)[:, None]
        check = (np.floor((st["pz"] + 1.3) / 0.26).astype(int) + st["step"]) % 4 == 0
        rgb += outfit[1] * (st["side_top"] * check * lit * 0.6)[:, None]
        rgb += outfit[0] * (st["back_beam"] * (np.floor((px + 1.3) / 0.26).astype(int) % 4 == st["step"] % 4) * lit * 0.5)[:, None]

        # Two hands on the top rail that clap on the snare
        hand = 0.98 - PIXEL * round(3.5 * st["clap"])
        palm = top & (np.abs(np.abs(px) - hand) < 0.16)
        rgb += c["white"] * (palm * lit * (0.35 + 0.65 * st["clap"]))[:, None]
    rgb *= s.light

    # --- the singing: a row of pixels on the top rail, wider the louder, a new colour each syllable -------
    st["row"] = smooth(st["row"], h.level * h.shine, dt, 0.04)
    if st["row"] > 0.12:
        wide = PIXEL * round((0.62 if down > 0.5 else 0.40) * st["row"] / PIXEL)
        sing = top & (np.abs(px) < wide)
        cell = np.floor(px / PIXEL + 0.01).astype(int)
        tones = np.stack([outfit[2], c["white"], outfit[1], outfit[0]])[(np.abs(cell) // 2 + st["tone"]) % 4]
        if down <= 0.5:
            sing = st["floor"] & (np.abs(px) < wide)                     # in the verse it's under the shoes
        rgb[sing] = tones[sing] * (alive * s.hero_light)
    np.clip(rgb, 0, 1, out=rgb)
