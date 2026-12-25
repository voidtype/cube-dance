"""A forged painting. One crooked hook of three edges is brushed onto the frame three times, on three
sides, and each copy is a little wrong: the first is right but dull, the second has gaps where the
forger lifted the brush, the third overshoots its corner. Then the fake burns through.

Four ideas and how they look:
 the forger    intro: each clear tone pushes a wet white brush tip along the hook, pigment drying behind it.
               One copy at a time, the earlier ones left as faint stains.
 the x-ray     breakdown: a thin violet sheet passes through the cube and shows, only where it has just
               been, the acid green drawing hidden on the edges the forger never painted.
 the burn      drop: the three fakes are slapped on, two beats each, then a hole with a white-hot rim eats
               outward from the newest one, for two beats. The growling bass (the hero) flares
               its rim and tears it wider. In the hole there's no paint, only the green drawing.
 the original  second drop: no fakes left. Three holes roam in the dark and the green original is only
               there inside them, white where two holes overlap, with the last scraps of paint curling.
               By the third the paint is all but gone and the holes run together, one long green and white tear.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Artifice - Buunshin Remix", "artist": "Ternion Sound/Buunshin", "bpm": 140.0, "seconds": 284}
SWATCHES = {"oxblood": "#d4122b", "ochre": "#ff9408", "rose": "#ff3d8b", "ember": "#ff4a00",
            "hot": "#fff0c8", "under": "#5dff3a", "xray": "#6a2cff"}
PAINT = ("oxblood", "ochre", "rose")


def setup(cube):
    signs = np.sign(cube.corner_xyz)

    def turn(c, k):  # the corner a quarter turn about the upright
        x, y, z = signs[c]
        for _ in range(k):
            x, z = -z, x
        return int(np.abs(signs - (x, y, z)).sum(1).argmin())

    hooks = np.full((3, cube.n), 99.0, np.float32)  # how far along the brush stroke each light is
    used = np.zeros(cube.n, bool)
    for k in range(3):
        path = [turn(c, k) for c in (0, 4, 6, 7, 5)]
        for leg in range(4):  # the fourth is only for the copy that goes too far
            idx, along = cube.route(path[leg], path[leg + 1])
            hooks[k][idx] = np.minimum(hooks[k][idx], leg + along)
            if leg < 3:
                used[cube.edges & np.isin(np.arange(cube.n), idx)] = True
    shape = hooks < 3.0
    lifted = (np.abs(hooks[1] % 1 - 0.5) < 0.13) | (np.abs(hooks[1] - 2.8) < 0.06)
    shape[1] &= ~lifted
    shape[2] = (hooks[2] < 3.42) & ~((hooks[2] > 0.25) & (hooks[2] < 0.42))
    xyz = cube.xyz.astype(np.float32)
    ragged = (0.10 * np.sin(9 * xyz[:, 0] + 5 * xyz[:, 1]) + 0.08 * np.sin(13 * xyz[:, 2] - 8 * xyz[:, 1])).astype(np.float32)
    dash = np.sin(xyz.sum(1) * 17) > -0.2
    # Green: whole lines on the edges the forger missed, pencil hatching under the ones he covered
    under = np.where(cube.edges & ~used, 1.0, 0.8 * (np.sin(xyz.sum(1) * 24) > 0.45)).astype(np.float32)
    seeds = np.stack([[cube.corner_xyz[turn(c, k)] for c in (4, 6)] for k in range(3)])
    return {"hero": Hero("bass", 60, 260), "tone": Hero("lead", 380, 1300), "score": Score(), "at": Place(cube),
            "hooks": hooks, "shape": shape.astype(np.float32), "ragged": ragged, "dash": dash.astype(np.float32),
            "under": under, "seeds": seeds, "xyz": xyz, "tip": 0.0, "push": 0.0, "copy": 0, "tear": 0.0,
            "scan": 0.0, "walk": 0.0, "wet": 0.0}


def hole(s, at, r):
    d = np.sqrt(np.square(s["xyz"] - np.asarray(at, np.float32)).sum(1)) + s["ragged"] - r
    return (d < 0).astype(np.float32), np.clip(1.6 - np.abs(d) / 0.07, 0, 1), np.clip(1 + d / 0.45, 0, 1) * (d < 0)


def render(f, rgb):
    st, c = f.state, f.colour
    h, tone = st["hero"], st["tone"]
    s = st["score"].follow(f, h)
    tone.hear(f.audio, s.ear, f.dt, s.span)
    beats = f.dt / s.span
    if f.discontinuity:
        st.update(tip=0.0, push=0.0, copy=0, tear=0.0, wet=0.0)
    alive = min(1.0, 4 * f.energy)
    storm = s.storm if s.drops else 0.0
    calm = 1 - storm
    ear = s.ear
    st["tear"] = max(st["tear"] * np.exp(-beats / 0.45), 1.0 if h.note else 0.0)
    st["wet"] = max(st["wet"] * np.exp(-beats / 0.8), 1.0 if tone.note or ear.kick else 0.0)

    def add(name, amount):
        rgb[:] += c[name] * np.asarray(amount, np.float32)[:, None]

    floating = bool(s.drops) and s.drive < 0.5 and storm < 0.6
    if calm > 0.03 and not floating:
        # --- the forger at work, one stroke at a time
        if tone.note or ear.kick:
            st["push"] = min(st["push"] + 0.26, 0.7)
        go = st["push"] * (1 - np.exp(-beats / 0.25))
        st["push"] -= go
        st["tip"] += go + 0.035 * beats * alive
        if st["tip"] > 3.9:
            st["tip"], st["copy"] = 0.0, st["copy"] + 1
        k, tip = st["copy"] % 3, st["tip"]
        for j in range(3):
            behind = tip - st["hooks"][j]
            if j == k:
                done = st["shape"][j] * (behind > 0)
                add(PAINT[j], done * (0.32 + 0.6 * np.exp(-np.maximum(behind, 0) / 0.5)) * calm * alive)
            elif j < k:
                add(PAINT[j], st["shape"][j] * st["dash"] * 0.09 * calm * alive)
        brush = np.clip(1.6 - np.abs(st["hooks"][k] - tip) / 0.07, 0, 1)
    else:
        brush = None

    if calm > 0.03 and floating:
        # --- the x-ray: a tilted sheet goes through, and the hidden drawing glows behind it
        st["scan"] = (st["scan"] + beats / 16) % 2
        way = 1 if st["scan"] < 1 else -1
        p = st["xyz"] @ np.array([0.80, 0.42, 0.43], np.float32)
        front = way * (-2.3 + 5.2 * (st["scan"] % 1))
        gone = way * (front - p)
        glow = np.exp(-np.maximum(gone, 0) / 0.75) * (gone > 0)
        add("xray", np.clip(1.7 - np.abs(gone) / 0.07, 0, 1) * calm * alive)
        add("under", st["under"] * glow * (0.35 + 0.65 * tone.level) * calm * alive)
        ghost = st["shape"].max(0) * st["dash"]
        add("xray", ghost * glow * 0.30 * calm * alive)

    if storm > 0.03:
        count = max(0, ear.beats - s._began)
        into = count + min(1.0, f.audio.beat)
        if s.drops < 2:
            # Starts on the burn, so the drop is the hole opening
            step = (into + 6) % 8
            turn = int((into + 6) // 8) + 2 * (s.scene % 2)
            burning = step >= 6
            k = 2 if burning else int(step // 2)
            seed = st["seeds"][(k + turn) % 3, s.scene % 2]
            grow = (step - 6) / 2 if burning else 0.0
            r = (0.45 + 2.3 * grow ** 0.8 if burning else 0.32) + 0.38 * st["tear"] * (0.5 + h.pitch)
            gap, rim, _ = hole(st, seed, r)
            if s.scene % 4 >= 2:  # later it burns from the far corner as well
                gap2, rim2, _ = hole(st, -seed, r * 0.8)
                rim = np.maximum(rim * (1 - gap2), rim2 * (1 - gap))
                gap = np.maximum(gap, gap2)
            for j in range(3):
                shown = 1.0 if j == k else 0.10 if j < k else 0.0
                if burning:
                    shown = 0.75
                slap = 0.65 + 0.5 * np.exp(-(step % 2) / 0.35)
                add(PAINT[j], st["shape"][(j + turn) % 3] * shown * slap * storm * (1 - gap))
            add("under", st["under"] * gap * (0.35 + 0.65 * h.level) * storm)
            char = np.clip(rim, 0, 1) * storm
        else:
            # Three holes in the dark with the original inside them
            st["walk"] += beats * (0.05 + 0.10 * h.level)
            inside, rim = np.zeros(f.cube.n, np.float32), np.zeros(f.cube.n, np.float32)
            for j in range(3):
                a = (0.75 if s.drops > 2 else 2.094) * j + 2 * np.pi * st["walk"] * (1 if s.scene % 2 == 0 else -1)
                y = 1.1 * np.sin(1.5 * a + (0.4 if s.drops > 2 else 2.1) * j)
                on = 1.0 if count % 3 == j else 0.35
                g, e, _ = hole(st, (1.35 * np.cos(a), y, 1.35 * np.sin(a)), 0.72 + 0.42 * st["tear"] * on)
                inside += g
                rim = np.maximum(rim, e)
            lines = np.where(f.cube.edges, 1.0, 0.5)  # whole at last, no hatching
            add("under", lines * (inside == 1) * (0.45 + 0.55 * h.level) * storm)
            add("hot", (inside > 1) * (0.5 + 0.5 * st["tear"]) * storm)
            scrap = st["shape"][(count // 4) % 3] * (inside == 0)
            curl = np.sin(st["xyz"] @ np.array([6., 9., 5.], np.float32) + 3 * st["walk"]) > 0.25
            add(PAINT[(count // 4) % 3], scrap * curl * (0.7 if s.drops == 2 else 0.12) * storm)
            char = rim * storm
    rgb *= s.light
    if brush is not None:
        add("hot", brush * (0.45 + 0.7 * st["wet"]) * calm * alive * s.hero_light)
    if storm > 0.03:  # the burning rim is the bass
        add("ember", char * (0.75 + 0.5 * h.level) * s.hero_light)
        add("hot", char ** 2 * st["tear"] * s.hero_light)
