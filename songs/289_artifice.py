"""A forged painting. One crooked hook of three edges is brushed onto the frame three times, on three
sides, and each copy is a little wrong: the first is right but dull, the second has gaps where the
forger lifted the brush, the third overshoots its corner. Then the fake burns through.

Four ideas and how they look:
 the forger    intro: each clear tone pushes a wet white brush tip along the hook, pigment drying behind it.
               One copy at a time, the earlier ones left as faint stains.
 the x-ray     breakdown: a thin violet sheet passes through the cube and shows, in a hard band behind it,
               the acid green drawing hidden on the edges the forger never painted. Two small magnifying
               glasses creep along the frame looking for it, and jump on at each clear tone.
 the burn      drop: the three fakes are slapped on, two beats each, then a hole with a white-hot rim eats
               outward from the newest one, for two beats. The growling bass (the hero) flares
               its rim and tears it wider. In the hole there's no paint, only the green drawing.
               Before the next drop the forger loses his nerve and the last fake unpaints itself.
 the original  second drop: the canvas is ripped in half, solid green on one side of a white tear, curling
               scraps on the other. Then three holes roam in the dark and the green original is only
               there inside them, white where two holes overlap. Every eight bars it rips from another side.
 the proof     third drop: no paint. The green original and the violet x-ray are two thick sheets that
               turn through each other like scissor blades, and where they agree it's white.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, Walkers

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
            "scan": 0.0, "walk": 0.0, "wet": 0.0,
            "glass": Walkers(cube, 2), "hop": 0.0}


def hole(s, at, r):
    d = np.sqrt(np.square(s["xyz"] - np.asarray(at, np.float32)).sum(1)) + s["ragged"] - r
    return (d < 0).astype(np.float32), np.clip(1.6 - np.abs(d) / 0.07, 0, 1), np.clip(1 + d / 0.45, 0, 1) * (d < 0)


def aim(yaw, up):
    return np.array([np.cos(yaw) * np.cos(up), np.sin(up), np.sin(yaw) * np.cos(up)], np.float32)


def render(f, rgb):
    st, c = f.state, f.colour
    h, tone = st["hero"], st["tone"]
    s = st["score"].follow(f, h)
    tone.hear(f.audio, s.ear, f.dt, s.span)
    beats = f.dt / s.span
    if f.discontinuity:
        st.update(tip=0.0, push=0.0, copy=0, tear=0.0, wet=0.0, hop=0.0)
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
    lens = None

    if calm > 0.03 and floating:
        # --- the x-ray: a tilted sheet goes through, and the hidden drawing glows behind it
        st["scan"] = (st["scan"] + beats / 16) % 2
        way = 1 if st["scan"] < 1 else -1
        p = st["xyz"] @ np.array([0.80, 0.42, 0.43], np.float32)
        front = way * (-2.3 + 5.2 * (st["scan"] % 1))
        gone = way * (front - p)
        glow = (gone > 0) * (gone < 1.15) * (1 - 0.6 * np.clip(gone / 1.15, 0, 1))
        add("xray", np.clip(1.7 - np.abs(gone) / 0.07, 0, 1) * calm * alive)
        add("under", st["under"] * glow * (0.45 + 0.55 * tone.level) * calm * alive)
        ghost = st["shape"].max(0) * st["dash"]
        add("xray", ghost * glow * 0.30 * calm * alive)
        # The magnifying glasses: a hard round patch of the true lines, a white dot in the middle
        if tone.note:
            st["hop"] = min(st["hop"] + 0.3, 0.6)
        go = st["hop"] * (1 - np.exp(-beats / 0.2))
        st["hop"] -= go
        st["glass"].move(go + 0.05 * beats * alive)
        lens = st["glass"].light(1.1).max(1) > 0.93, st["glass"].light(0.13).max(1)  # 0.42 m round

    if storm > 0.03:
        count = max(0, ear.beats - s._began)
        into = count + min(1.0, f.audio.beat)
        if s.drops and s.togo < 16 and s.since > 20:
            # Cold feet before the next drop: the last fake is unpainted back to where it began
            left = 3.42 * np.clip((s.togo - 1.5) / 13, 0, 1) ** 0.8
            j = s.drops % 3
            add(PAINT[j], st["shape"][j] * (st["hooks"][j] < left) * (0.30 + 0.25 * h.level) * storm)
            char = np.clip(1.6 - np.abs(st["hooks"][j] - left) / 0.09, 0, 1) * storm * (s.togo > 1)
        elif s.drops < 2:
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
            first = s.since < 2
            drawn = np.maximum(st["under"], 0.9 * f.cube.edges) if first else st["under"]
            add("under", drawn * gap * (1.0 if first else 0.35 + 0.65 * h.level) * storm)
            char = np.clip(rim, 0, 1) * storm
        elif s.drops == 2 and into % 32 < 4:
            # The rip: a torn half of the cube is the original at once, and jumps back on each beat
            on = int(into % 32)
            cross = st["xyz"] @ aim(0.6 + 2.3 * s.scene, 0.5 if s.scene % 2 == 0 else -0.4)
            d = cross + 1.6 * st["ragged"] - (-0.12, 0.25, 0.6, 0.95)[on]
            fade = 1.0 if on == 0 else 0.75 + 0.25 * h.level
            ripped = (d > 0.09).astype(np.float32)
            add("under", ripped * np.where(f.cube.edges, 1.0, 0.7) * fade * storm)
            curl = np.sin(st["xyz"] @ np.array([6., 9., 5.], np.float32) + 2 * on) > 0.35
            for j in range(3):
                add(PAINT[j], st["shape"][j] * (st["shape"][:j].sum(0) == 0) * curl * (d < -0.09) * 0.6 * storm)
            char = np.clip(1.6 - np.abs(d) / 0.09, 0, 1) * storm
            add("hot", char * storm)
        elif s.drops > 2:
            # Two thick sheets turn against each other: the original, the x-ray, white where they agree
            st["walk"] += beats * (0.012 + 0.05 * h.level)
            w, way = 2 * np.pi * st["walk"], 1 if s.scene % 2 == 0 else -1
            wide = 0.20 + 0.20 * st["tear"] + 0.50 * np.exp(-max(0.0, s.since - 1) / 0.8) * (s.since < 8)
            a = np.abs(st["xyz"] @ aim(way * w, 0.35)) - wide
            if s.scene % 3 == 1:  # the x-ray becomes a hollow shell that swells through the frame
                b = np.abs(np.sqrt(np.square(st["xyz"] - 1.3 * aim(-0.7 * w, 0.8)).sum(1)) - 1.7) - wide * 0.8
            else:
                b = np.abs(st["xyz"] @ aim(1.3 - 0.7 * way * w, -0.75 if s.scene % 3 == 0 else 0.9)) - wide
            power = 0.5 + 0.5 * h.level if s.since > 2 else 1.0
            add("under", (a < 0) * (b >= 0) * power * storm)
            add("xray", (b < 0) * (a >= 0) * power * storm)
            add("hot", (a < 0) * (b < 0) * storm)
            char = np.clip(1.6 - np.abs(np.where(b > 0, a, 9.0)) / 0.06, 0, 1) * storm
        else:
            # Three holes in the dark with the original inside them
            st["walk"] += beats * (0.05 + 0.10 * h.level)
            inside, rim = np.zeros(f.cube.n, np.float32), np.zeros(f.cube.n, np.float32)
            for j in range(3):
                a = 2.094 * j + 2 * np.pi * st["walk"] * (1 if s.scene % 2 == 0 else -1)
                y = 1.1 * np.sin(1.5 * a + 2.1 * j)
                on = 1.0 if count % 3 == j else 0.35
                g, e, _ = hole(st, (1.35 * np.cos(a), y, 1.35 * np.sin(a)), 0.72 + 0.42 * st["tear"] * on)
                inside += g
                rim = np.maximum(rim, e)
            lines = np.where(f.cube.edges, 1.0, 0.5)  # whole at last, no hatching
            add("under", lines * (inside == 1) * (0.45 + 0.55 * h.level) * storm)
            add("hot", (inside > 1) * (0.5 + 0.5 * st["tear"]) * storm)
            scrap = st["shape"][(count // 4) % 3] * (inside == 0)
            curl = np.sin(st["xyz"] @ np.array([6., 9., 5.], np.float32) + 3 * st["walk"]) > 0.25
            add(PAINT[(count // 4) % 3], scrap * curl * 0.7 * storm)
            char = rim * storm
    dark = storm > 0.03 and s.drops and s.togo < 1 and s.since > 19  # a held breath, even with no breakdown
    rgb *= 0.0 if dark else s.light
    if lens is not None:
        add("under", lens[0] * calm * alive * s.hero_light * (0.55 + 0.45 * tone.level) * (rgb.max(1) < 0.4))
        add("hot", lens[1] * calm * alive * s.hero_light)
    if brush is not None:
        add("hot", brush * (0.45 + 0.7 * st["wet"]) * calm * alive * s.hero_light)
    if storm > 0.03 and not dark:  # the burning rim is the bass
        add("ember", char * (0.75 + 0.5 * h.level) * s.hero_light)
        add("hot", char ** 2 * st["tear"] * s.hero_light)
