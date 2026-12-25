"""Coventry, 1981, after closing. The roofline belongs to three pale spectres: draped sheets with two
black eye holes that slide along it and hang down a post as they pass. The wonky organ and the wail
are theirs: every note picks one, lights it up and shoves it along like a trombone slide.

Below them the town empties, a scene every eight bars. One sodium streetlamp buzzes on its corner. A
lone pair of shoes walks the pavement, a step a beat. Shop shutters rattle down a notch a beat until
the last slit of light goes, leaving cold blue slats. Then the memory of the good
old days: the dancehall comes back as black and white 2 Tone check, sliding opposite ways above and below. The spectres come down into the
street, a car drives the empty tunnel with sodium hoops flying over it, and the last dance is a
tilted slab of red and white check turning through the frame. Then just the lamp again, on another corner.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {"title": "Ghost Town", "artist": "The Specials", "bpm": 147.75, "seconds": 220}
SWATCHES = {"sodium": "#ff7a12", "shop": "#ffb648", "bone": "#f2f4ff", "mint": "#8dffd0", "lilac": "#b9a0ff",
            "ice": "#7fd0ff", "tail": "#ff1020", "steel": "#3f7fd0"}
GHOSTS = ("mint", "lilac", "ice")
#         lamp  feet  shop  hall  haunt tunnel last  ghosts out
SCENES = ((1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1),
          (1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2),
          (0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 3),
          (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 3),
          (1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 3),
          (0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 3),
          (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 3))


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    # Metres-free walk round the square: 0-4, a whole number at each post
    round_ = np.where(np.abs(z) >= np.abs(x), np.where(z > 0, 0.5 + x / 2, 2.5 - x / 2),
                      np.where(x > 0, 1.5 - z / 2, 3.5 + z / 2)) % 4
    square = np.maximum(np.abs(x), np.abs(z)) > 0.8
    posts = [np.flatnonzero(np.abs((round_ - i + 2) % 4 - 2) < 0.13) for i in range(4)]
    side = [((round_ - i + 0.12) % 4 < 1.24) & ((y < -0.86) | (np.abs((round_ - i + 2) % 4 - 2) < 0.13)
            | (np.abs((round_ - i + 1) % 4 - 2) < 0.13)) for i in range(4)]
    return {"hero": Hero("lead", 330, 1250), "score": Score(fade=False), "at": at, "round": round_.astype(np.float32), "square": square,
            "posts": posts, "side": side, "floor": y < -0.86, "roof": y > 0.86,
            "check3": (np.floor(x * 2.5 + 0.5) + np.floor(y * 2.5 + 0.5) + np.floor(z * 2.5 + 0.5)).astype(int) % 2,
            "mix": np.zeros(7), "chapter": 0, "was": 0,
            "ghost": np.array([0.5, 1.9, 3.2]), "goal": np.array([0.5, 1.9, 3.2]), "lit": np.zeros(3), "out": np.zeros(3),
            "high": np.ones(3), "turn": 0, "clock": 0.0,
            "feet": np.array([-9.0, -9.0]), "age": np.array([9.0, 9.0]), "step": 0,
            "shut": 1.0, "shut_to": 1.0, "shop": 0, "rattle": 0.0, "slide": 0.0, "slide_to": 0.0, "pulse": 0.0, "lamp": 1.0,
            "spark": 0.0, "car": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats, round_, y = s.ear, f.dt / s.span, st["round"], at.y
    if f.discontinuity:
        st.update(chapter=0, was=s.scene, shut=1.0, shut_to=1.0)
        st["age"][:] = 9.0
    if s.scene != st["was"]:
        st["was"] = s.scene
        st["chapter"] += 1
        st["shut"] = st["shut_to"] = 1.0
    lap, scene = divmod(st["chapter"], len(SCENES))
    plan = SCENES[scene]
    st["mix"] += (np.array(plan[:7]) - st["mix"]) * (1 - np.exp(-beats / 0.5))
    lamp, feet, shop, hall, haunt, tunnel, last = st["mix"].tolist()
    alive = min(1.0, 3.5 * f.energy)
    st["clock"] = float(st["clock"] + beats)
    clock = st["clock"]
    st["pulse"] = 1.0 if ear.beat else st["pulse"] * np.exp(-beats / 0.45)
    st["spark"] = 1.0 if ear.snap and st["spark"] < 0.1 else st["spark"] * np.exp(-beats / 0.7)

    # --- the streetlamp: head, a run of light down its post and a pool on the pavement ---------------
    if lamp > 0.02:
        # A tired tube: it sags on a slow uneven wobble, and a snare makes it dip
        buzz = 0.72 + 0.28 * np.tanh(4 * (np.sin(clock * 0.61) + np.sin(clock * 0.37 + 2) + 0.9))
        st["lamp"] += (buzz * (1 - 0.45 * st["spark"]) - st["lamp"]) * (1 - np.exp(-beats / 0.12))
        corner = (1 + 2 * lap + (scene == 4)) % 4
        off = np.abs((round_ - corner + 2) % 4 - 2)
        if lap:  # later in the night the lamp across the road wakes up too
            off = np.minimum(off, 2 - off)
        head = (y > 0.72) * (off < 0.17)
        pool = st["floor"] * np.clip((0.42 - off) * 12, 0, 1)
        shaft = (off < 0.13) * (y <= 0.72) * (0.10 + 0.45 * (1 - max(feet, haunt)))
        rgb += c["sodium"] * ((head * 1.0 + pool * 0.5 + shaft) * st["lamp"] * lamp * max(alive, 0.25))[:, None]

    # --- a lone pair of shoes, a step a beat ---------------------------------------------------
    st["age"] += beats
    if ear.beat:
        st["step"] += 1
        st["feet"][st["step"] % 2] = st["step"] * 0.19 % 4
        st["age"][st["step"] % 2] = 0.0
    if feet > 0.02:
        # the lamplit stretch of pavement he has just walked, solid, following him round the square
        walked = st["floor"] * ((st["step"] * 0.19 - round_) % 4 < 1.5) * (1 - 0.75 * haunt)
        rgb += c["sodium"] * (walked * 0.55 * feet * max(alive, 0.25))[:, None]
        for where, age in zip(st["feet"].tolist(), st["age"].tolist()):
            gap = np.abs((round_ - where + 2) % 4 - 2)
            rgb += c["bone"] * (st["floor"] * (gap < 0.1) * np.exp(-max(0, age - 0.8) / 0.5) * feet * alive)[:, None]

    # --- shutters coming down, a notch a beat --------------------------------------------------------
    if shop > 0.02:
        if ear.beat:
            if st["shut_to"] < 0.03:
                st["shop"], st["shut"], st["shut_to"] = st["shop"] + 1, 1.0, 1.0
            else:
                st["shut_to"] = max(0.0, st["shut_to"] - 0.125)
        st["shut"] += (st["shut_to"] - st["shut"]) * (1 - np.exp(-beats / 0.10))
        front = [st["side"][st["shop"] % 4]] + [st["side"][(st["shop"] + 2) % 4]]
        edge = st["shut"] * 0.97
        for side in front:
            glow = side * (at.up < edge) * (0.40 + 0.15 * st["pulse"])
            rgb += c["shop"] * (glow * shop * alive)[:, None]
            slats = side * (at.up > edge) * ((at.up - edge) * 9 % 1 < 0.45) * 0.75
            rgb += c["steel"] * (slats * shop * alive)[:, None]
            rgb += c["bone"] * (side * (np.abs(at.up - edge) < 0.028) * shop * alive)[:, None]

    # --- the dancehall: check, sliding opposite ways above and below ---------------------------------
    if ear.beat:
        st["slide_to"] += 1.0
    st["slide"] += (st["slide_to"] - st["slide"]) * (1 - np.exp(-beats / 0.16))
    if hall > 0.02:
        way = np.where(y > 0, 1, -1)
        cell = np.floor(round_ * 3 + way * st["slide"] * 0.5).astype(int)
        band = st["square"] * (st["roof"] | st["floor"])
        # and dancers: two facing posts stacked in blocks that hop a block on the beat
        pair = st["step"] // 4 % 2
        stack = np.zeros(at.n, bool)
        for p in (pair, pair + 2):
            stack[st["posts"][p]] = True
        block = np.floor(at.up * 7 + st["slide"] * 0.5).astype(int) % 2
        lit = band * (cell % 2 == 0) * (0.55 + 0.35 * st["pulse"]) + (stack & ~band) * block * 0.8
        rgb += c["bone"] * (lit * hall * alive)[:, None]

    # --- the tunnel: hoops of sodium light over a car with nobody else on the road -------------------------
    if tunnel > 0.02:
        ahead, across = (at.x, at.z) if lap % 2 else (at.z, at.x)
        st["car"] += beats * 0.42
        gap = (ahead + st["car"] + 0.55) % 1.1 - 0.55
        near = 0.35 + 0.65 * np.clip((ahead + 1) / 2, 0, 1)
        rgb += c["sodium"] * ((np.abs(gap) < 0.12) * (y > -0.72) * near * tunnel * alive * 0.9)[:, None]
        sway = 0.28 * np.sin(clock * 0.2) + 0.15 * (h.pitch - 0.5)
        lights = st["floor"] * (np.abs(np.abs(across - sway) - 0.34) < 0.11)
        rgb += c["bone"] * (lights * (ahead > 0.86) * tunnel * alive)[:, None]
        rgb += c["tail"] * (lights * (ahead < -0.86) * tunnel * alive * (0.6 + 0.4 * st["pulse"]))[:, None]

    # --- the last dance: a tilted block of check turning through the frame ------------------------------------
    if last > 0.02:
        tilt = turned(f.cube.xyz, yaw=clock * 0.10, pitch=0.75 + 0.2 * np.sin(clock * 0.05), roll=st["slide"] * 0.098)
        d = slab(tilt, 0.42)
        rgb += c["bone"] * (inside(d) * st["check3"] * (0.6 + 0.35 * st["pulse"]) * last * alive)[:, None]
        rgb += c["tail"] * (inside(d) * (1 - st["check3"]) * 0.9 * last * alive)[:, None]

    rgb *= 1 - 0.5 * h.shine

    # --- three spectres -------------------------------------------------------------------------
    if h.note:
        st["turn"] = i = (st["turn"] + 1) % plan[7]
        st["goal"][i] += (0.45 + 0.5 * h.pitch) * (-1 if i == 1 else 1)
        st["lit"][i] = 1.0
    st["goal"] += beats * np.array([0.035, -0.045, 0.028])
    st["ghost"] += (st["goal"] - st["ghost"]) * (1 - np.exp(-beats / 0.9))
    st["lit"] *= np.exp(-beats / (3.0 if h.on else 1.1))
    st["out"] += ((np.arange(3) < plan[7]) - st["out"]) * (1 - np.exp(-beats / 2))
    for i, name in enumerate(GHOSTS):
        way = -1 if i == 1 else 1
        rush = np.clip(abs(st["goal"][i] - st["ghost"][i]) * 1.5, 0, 1)
        # Out in the street they sink to the pavement and rise again, each in its own time
        sunk = haunt * (0.5 - 0.5 * np.cos(clock * 0.13 + i * 2.1)) * 1.1
        top = float(1.12 - sunk + 0.05 * np.sin(clock * 0.8 + 2 * i))
        u = ((round_ - float(st["ghost"][i]) + 2) % 4 - 2) * way  # ahead of the ghost is positive
        wide = 1 + 0.8 * haunt
        back = float(0.34 + 0.35 * rush) * wide
        near = np.flatnonzero(st["square"] & (u < 0.24 * wide) & (u > -back) & (y < top))
        u, down = u[near], top - y[near]
        body = np.where(u > 0, u / (0.24 * wide), -u / back)
        rags = 0.12 * np.sin(u * 40 + clock * 1.7) + 0.08 * np.sin(u * 23 - clock)
        hem = float(1.05 + 0.35 * st["lit"][i] + 0.6 * haunt) * np.sqrt(np.clip(1 - body**2, 0, 1)) + rags
        sheet = down < hem
        eyes = (np.abs(np.abs(u - 0.05) - 0.085 * wide) < 0.045 * wide) & (down < 0.45)
        fade = np.clip(1.15 - 0.6 * down / 1.4, 0.3, 1) * np.where(u < 0, 1 - 0.55 * body, 1)
        out = float(st["out"][i])
        bright = float(0.42 + 0.25 * haunt + 0.8 * st["lit"][i] + 0.25 * h.level) * out * max(alive, 0.12)
        tone = c[name] + (c["bone"] - c[name]) * float(0.55 * st["lit"][i])
        rgb[near] = rgb[near] * (1 - sheet * out)[:, None] + tone * (sheet * ~eyes * fade * bright)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
