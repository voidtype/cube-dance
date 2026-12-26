"""A theremin played by somebody with bad intentions. One post is the aerial, a white needle. Two blunt black
hands, seen only by their magenta knuckles, creep along the rails towards it and never touch. The closer they
come, the tighter violet ripples pack along the needle. On the drop the hand closes: the ripples jam into one
solid acid-yellow bar that squeals and leaks along the rails, and each let-go flings them out through the frame,
wide and slow. The second drop has two aerials, and the player grabs one and then the other.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "The Freq", "artist": "ZEKE BEATS", "bpm": 156.0, "seconds": 191}
SWATCHES = {"needle": "#f4f2ff", "violet": "#6a12ff", "knuckle": "#ff1488", "acid": "#e6ff00"}

POSTS = ((1, 1), (-1, -1), (1, -1), (-1, 1))  # the player starts at the first


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    half = 1.3
    flat, ripple, nx, nz, post = [], [], [], [], []
    for a, b in POSTS:
        dx, dz = np.abs(x - a * half), np.abs(z - b * half)
        flat.append(np.hypot(dx, dz))
        ripple.append(np.sqrt(dx * dx + dz * dz + 0.55 * (y - 0.1) ** 2))
        # The pitch hand comes along the top rail, the volume hand along the floor on the other side
        nx.append(np.where((y > 1.0) & (dz < 0.3), dx, 9.0))
        nz.append(np.where((y < -1.0) & (dx < 0.3), dz, 9.0))
        near = (dx < 0.3) & (dz < 0.3)
        post.append(near)
    core = [p & (d <= np.quantile(d[p], 0.34)) for p, d in zip(post, flat)]
    return {"hero": Hero("bass", 90, 900), "score": Score(), "at": Place(cube), "y": y, "flat": flat,
            "ripple": ripple, "nx": nx, "nz": nz, "post": post, "core": core, "close": 0.2, "roll": 0.0,
            "grip": 0.0, "shut": False, "rings": [], "wait": 9.0, "which": 0, "shake": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, y = s.ear, st["y"]
    if f.discontinuity:
        st["rings"].clear()
        st["grip"], st["shut"], st["which"] = 0.0, False, 0
    beats = dt / s.span
    alive = min(1.0, 3 * f.energy)
    storm = s.storm if s.drops else 0.45 * s.drive
    st["wait"] += beats
    st["shake"] = (st["shake"] + beats * (2 + 2 * h.pitch)) % 1.0
    wobble = np.sin(TAU * st["shake"]) * h.level

    # The hands creep in with the sound and pull back when it stops
    raging = s.drive > 0.5 and (s.drops > 0 or s.opened > 16)
    goal = 0.12 + 0.62 * h.level * (0.5 + 0.5 * h.pitch) + 0.3 * ear.lift
    if raging and st["shut"]:
        goal = 1.0
    goal = min(goal, 1.0)
    st["close"] += (goal - st["close"]) * (1 - np.exp(-beats / (0.18 if goal > st["close"] else 0.6)))
    close = st["close"]

    # A grab, held as long as the growl is, and the let-go
    if s.drop:
        st["shut"], st["wait"], st["grip"] = True, 0.0, 1.0
        st["which"] = 0
        st["rings"] = [[0.0, 0, 1.0]]
    elif raging and not st["shut"] and h.note and st["wait"] > 0.45:
        st["shut"], st["wait"] = True, 0.0
        if s.drops >= 2:
            st["which"] = 0 if st["which"] else 3
        else:
            st["which"] = s.scene % 4 if s.drops else 0
    elif st["shut"] and (h.level < 0.5 and st["wait"] > 1.2 or st["wait"] > 2.6 or not raging):
        st["shut"], st["wait"] = False, 0.0
        st["rings"] = st["rings"][-3:] + [[0.0, st["which"], 1.0]]
    elif not raging and h.note and st["wait"] > 1.9:
        st["wait"] = 0.0
        st["rings"] = st["rings"][-2:] + [[0.0, st["which"], 0.45]]
    st["grip"] += (st["shut"] - st["grip"]) * (1 - np.exp(-beats / (0.05 if st["shut"] else 0.16)))
    grip = st["grip"]

    # What was let go: hard shells about the aerial, wider and slower the further they get
    for ring in st["rings"]:
        ring[0] += beats
        far = 1.55 * ring[0] ** 0.72
        d = st["ripple"][ring[1]]
        fade = ring[2] * np.clip(1.25 - ring[0] / 3.2, 0, 1)
        gone = far - d
        thick = 0.13 + 0.10 * ring[0]
        front = np.clip((thick - np.abs(gone)) * 22, 0, 1)
        echo = np.clip((0.6 * thick - np.abs(gone - 2.6 * thick)) * 22, 0, 1)
        rgb += c["violet"] * ((front * 1.15 + echo * 0.55) * fade * alive)[:, None]
        rgb += c["acid"] * (np.clip((0.05 - np.abs(gone - 0.6 * thick)) * 30, 0, 1) * fade * 0.8 * storm)[:, None]
    st["rings"] = [r for r in st["rings"] if r[0] < 4]

    # The aerials: one, or a pair across from each other once the player has two
    st["roll"] = (st["roll"] + beats * (0.35 + 0.5 * close)) % 1.0
    who = [st["which"]] if s.drops < 2 or not raging else [0, 3]
    hero = np.zeros_like(rgb)
    for w in who:
        mine = w == st["which"]
        g = grip if mine else 0.0
        near = close if mine else 0.15
        post, core = st["post"][w], st["core"][w]
        lam = 0.85 * (1 - near) ** 1.4 + 0.13
        place = np.abs(y[post] - 0.1 - 0.12 * wobble * mine)
        bands = np.clip(np.sin(TAU * (place / lam - st["roll"])) * 5 - 0.8, 0, 1)
        hero[post] += c["violet"] * (bands * (1 - g) * (0.55 + 0.6 * h.level))[:, None]
        reach = 0.75 + 0.6 * alive + 0.05 * wobble
        needle = (np.abs(y[core] - 0.0) < reach) * (0.75 + 0.35 * h.level) * (1 - g)
        hero[core] += c["needle"] * needle[:, None]
        # Jammed solid. It squeals out along the rails by as much as it's squeezed.
        leak = 0.22 + g * (0.35 + 0.5 * h.level + 0.10 * wobble)
        bar = post | (st["flat"][w] < leak)
        rgb[bar] *= 1 - g
        hero[bar] = hero[bar] * (1 - g) + c["acid"] * (1.15 * g)
        # Hands: a black gap in a thin violet field, with four blunt knuckles in it
        gap = 0.42 + 1.35 * (1 - near) + 0.45 * g
        for rail, lag in ((st["nx"][w], 0.0), (st["nz"][w], 0.35)):
            here = rail - gap - lag * (1 - near)
            on = (here > -0.02) & (here < 0.62)
            knuckle = on & (((here + 0.03 * wobble) % 0.155) < 0.085)
            rgb[on] = 0
            hero[knuckle] += c["knuckle"] * (0.95 if mine else 0.5)
            field = (rail < 2.35) & ~on
            rgb[field] += c["violet"] * (0.11 * alive * (1 - 0.6 * g))
    rgb *= s.light
    rgb += hero * (s.hero_light * (0.25 + 0.75 * alive))
