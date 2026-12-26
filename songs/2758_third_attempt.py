"""A high jump final. A red and white pole rests along the top of the front, the crowd's side. A green runner
comes in round the floor in seven quick steps, goes up a front post and clips it: the pole rattles down the posts
and a red flag dips. White hands clap together in the middle of every edge on the snare, and the kick thumps the
blue landing mat. In a breakdown the clapping starts slow and gets faster. At the drop he goes over backwards in one
long arch, post, bar, post, lands in the blue, and the pole trembles but stays; then it's cranked up a notch.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "This Time", "artist": "Document One & Dynamite MC", "bpm": 174.0, "seconds": 215}
SWATCHES = {"runner": "#38ff5a", "red": "#ff1018", "white": "#fff4e8", "mat": "#0a3cff", "shallow": "#18a0ff"}


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    # Once round a face: up the left post, along the bar, down the right post, back along the floor
    flat = np.abs(y) > np.abs(x)
    loop = np.where(flat, np.where(y > 0, 1.5 + x / 2, 3.5 - x / 2), np.where(x < 0, 0.5 + y / 2, 2.5 - y / 2))
    return {"hero": Hero("voice"), "score": Score(), "at": at, "x": x, "y": y, "z": z, "loop": loop.astype(np.float32),
            "front": z > 0.7, "back": z < -0.7, "floor": y < -0.7, "side": np.abs(z) <= 0.7,
            "tall": np.abs(y) < 0.7, "clock": 0.0, "clap": 9.0, "claps": 0, "shift": 0, "splash": 9.0, "fast": False,
            "landed": -1, "shake": 0.0, "wobble": 0.0, "notch": 0, "quiet": 1.0}


def add(rgb, amount, tone):
    lit = np.flatnonzero(amount > 0.004)
    if len(lit):
        rgb[lit] += amount[lit].astype(np.float32)[:, None] * tone


def block(gap, half):
    return np.clip((half - np.abs(gap)) / 0.03 + 0.5, 0, 1)


def bounce(p):
    """Height of a dropped pole: 1 at the top, 0 on the floor, with two bounces. p in beats."""
    if p < 0.7:
        return 1 - (p / 0.7) ** 2
    if p < 1.2:
        return 0.28 * (1 - ((p - 0.95) / 0.25) ** 2)
    return 0.08 * max(0.0, 1 - ((p - 1.35) / 0.15) ** 2)


def render(f, rgb):
    st, c = f.state, f.colour
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    x, y, z, loop = st["x"], st["y"], st["z"], st["loop"]
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(clock=0.0, clap=9.0, splash=9.0, landed=-1, shake=0.0, quiet=1.0)

    st["clock"] += beats
    if ear.beat:
        st["clock"] += 0.5 * (round(st["clock"]) - st["clock"])
    st["fast"] = s.drive > (0.45 if st["fast"] else 0.65)
    fast = st["fast"]
    if s.drop:
        st["clock"], st["landed"], st["notch"] = 2.0, -1, 0  # he's already on his way up
        st["shake"] = 1.0
    cycle = 4.0 if fast else 8.0
    turn, p = int(st["clock"] // cycle), st["clock"] % cycle / cycle  # which attempt, and how far into it
    clears = s.drops > 0 and (s.storm > 0.6 or turn % 4 != 3) and (fast or s.since < 16)
    # Everybody holds their breath before the big one
    hush = 0.22 if s.togo < 12 else 1.0
    st["quiet"] += (hush - st["quiet"]) * (1 - np.exp(-beats / (0.1 if s.since < 2 else 1.0)))
    quiet = st["quiet"]

    # --- the landing mat: the floor, thumped by the kick and swollen by the bass
    st["splash"] += beats
    if clears and p > 0.86 and st["landed"] != turn:
        st["landed"], st["splash"], st["notch"] = turn, 0.0, st["notch"] + 1
    full = s.drive if fast else 0.0
    swell = -0.98 + full * (0.12 + 0.25 * ear.rumble + 0.65 * ear.thump)
    under = np.clip((swell - y) / 0.05, 0, 1) * ~st["back"]
    add(rgb, under * full * (0.22 + 0.6 * ear.thump) * alive, c["mat"])
    crest = block(y - swell, 0.05) * st["tall"] * ~st["back"]
    add(rgb, crest * full * (0.4 + 0.6 * ear.thump), c["shallow"])
    if st["splash"] < 2.5:  # he lands: rings of blue run out from where he fell
        k = st["splash"]
        side = -1.0 if turn % 2 else 1.0
        gap = np.abs(x - side) + np.abs(y + 1) + 0.6 * np.abs(z - 1)
        add(rgb, block(gap - 2.2 * k, 0.32) * (1 - k / 2.5) * 1.1, c["shallow"])

    # --- the clapping: two hands on each edge that meet in its middle
    st["clap"] += beats
    if fast:
        hit = ear.snap
    else:
        wait = 1.0 if s.togo < 16 or s.calm > 48 else 2.0 if s.calm > 24 else 4.0
        hit = s.calm > 4 and st["clock"] % wait < beats
    if hit:
        st["clap"], st["claps"] = 0.0, st["claps"] + 1
    away = min(0.72, 0.09 + 0.75 * st["clap"])
    glow = np.exp(-st["clap"] / 0.4)
    if glow > 0.03:
        hand = block(1 - at.arm - away, 0.12)
        where = ((y < 0.7) & ~st["back"]) if fast else st["floor"]
        add(rgb, hand * where * glow * (1.0 if fast else 0.8) * alive, c["white"])

    # --- the pole
    if h.note:
        st["shift"] += 1
        st["shake"] = max(st["shake"], 0.45)
    st["shake"] *= np.exp(-beats / 1.5)
    st["wobble"] += beats
    height, tilt = 1.0, 0.0
    if not clears:
        if p > 0.70:
            fell = (p - 0.70) * cycle
            height, tilt = bounce(fell * (1.0 if fast else 0.8)), 0.25 * np.sin(5 * fell) * np.exp(-fell)
        elif p < 0.10:
            height = p / 0.10  # and two officials put it back
    mirror = 1.0 if turn % 2 else -1.0
    level = -0.96 + 1.92 * height + tilt * x * mirror + 0.10 * st["shake"] * np.sin(9 * st["wobble"]) * x
    pole = block(y - level, 0.10 if height > 0.99 else 0.13)
    stripe = (np.floor(x * 3.5 + 0.5 * st["shift"] + 20) % 2).astype(np.float32)
    power = (0.55 + 0.45 * h.level + 0.35 * st["shake"]) * alive
    lit = pole * st["front"] * 1.0
    if fast:
        lit = np.maximum(lit, pole * st["back"] * 0.7)
        if s.storm > 0.5:  # the bar goes all the way round once he's made it
            stripe = np.where(st["side"], np.floor(z * 3.5 + 0.5 * st["shift"] + 20) % 2, stripe)
            lit = np.maximum(lit, pole * st["side"] * 0.75)
    add(rgb, lit * stripe * power, c["white"])
    add(rgb, lit * (1 - stripe) * power, c["red"])
    if clears and fast:  # cranked up: a red notch on each post climbs with every jump he makes
        notch = -0.35 + 0.15 * (st["notch"] % 8)
        add(rgb, block(y - notch, 0.07) * st["tall"] * st["front"] * 0.8, c["red"])
    elif p > 0.74:  # the red flag dips on the far post
        dip = np.clip((p - 0.74) / 0.18, 0, 1)
        flag = (x * mirror < -0.8) * st["front"] * block(y - (0.75 - 0.9 * dip), 0.32)
        add(rgb, flag * (1 - np.clip((p - 0.92) / 0.08, 0, 1)) * alive, c["red"])
    rgb *= s.light * quiet

    # --- the runner. The front has him going one way, the back the other
    for face, flip, bright in (("front", mirror, 1.0), ("back", -mirror, 0.7)):
        if face == "back" and not fast:
            continue
        mine = st[face]
        way = loop if flip < 0 else (3 - loop) % 4  # up the post he's come to, over, and down the other one
        near = -x * flip  # +1 at the post he runs in past, -1 at the one he goes up
        if p < 0.5:
            steps = p / 0.5 * 7
            deep = z if face == "front" else -z
            feet = np.zeros_like(y)
            for back in range(4):
                n = int(steps) - back
                if n < 0:
                    break
                fade = (1.0, 0.55, 0.3, 0.14)[back] * bright
                if n < 3:  # the curve: in along the side of the floor
                    foot = block(deep - (-0.66 + 0.66 * n), 0.24) * (near > 0.8) * st["floor"]
                else:
                    foot = block(near - (0.75 - 0.5 * (n - 3)), 0.22) * st["floor"] * mine
                feet += foot * fade
            add(rgb, feet * (1.1 * alive * s.hero_light), c["runner"])
        elif clears:  # over he goes
            head = -0.1 + (p - 0.5) / 0.42 * 4.0
            behind = head - way
            body = np.clip(behind / 0.04, 0, 1) * np.clip((1.25 - behind) / 0.06, 0, 1) * (way < 3.02) * mine
            add(rgb, body * (1.15 - 0.5 * np.clip(behind, 0, 1)) * bright * s.hero_light, c["runner"])
            add(rgb, block(behind - 0.08, 0.09) * (way < 3.02) * mine * 0.2 * bright * s.hero_light, c["white"])
        else:  # up, clip, and down the way he came
            up = min((p - 0.5) / 0.2, 1.0) * 1.35
            up = up if p < 0.7 else 1.35 * (1 - min(1.0, (p - 0.7) / 0.2) ** 2)
            behind = up - way
            body = np.clip(behind / 0.04, 0, 1) * np.clip((0.75 - behind) / 0.06, 0, 1) * (way < 3.0) * mine
            add(rgb, body * 1.1 * bright * alive * (1 - max(0.0, p - 0.85) / 0.15) * s.hero_light, c["runner"])
