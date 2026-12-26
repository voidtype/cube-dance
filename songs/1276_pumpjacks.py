"""Pumpjacks in the heat at midnight, then the well blows.

Long iron beams rock across the front of the cube, black bars cut out of a dull copper heat, and
their molten hammer heads slide down the front posts and plunge into the ground, each strike
sending sparks along the floor. They nod out of step until a build pulls them into one rhythm.
The drop is the gusher: a black column stands in the middle, as wide as the bass is loud, and
shoves slugs of burning copper up, out over the top edge and down the posts. The snare throws
spray off the crown. Later drops strike two wells at once, under the posts, whose oil runs up
and collides overhead with a petrol sheen on it.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Desert Orgy", "artist": "Phace/Misanthrop", "bpm": 172, "seconds": 405}
SWATCHES = {"rust": "#7a2006", "copper": "#e0560f", "molten": "#ffb35c", "spray": "#ffe9c8",
            "petrol": "#1fa894", "violet": "#6a2bd0"}


def setup(cube):
    g = Place(cube)
    near = np.where(g.z > 0.4, 1.0, 0.16 + 0.44 * (g.z > -0.4)).astype(np.float32)
    top, floor = g.y > 0.7, g.y < -0.7
    # How far the oil has come: along the top from the middle, then down the posts
    spill = np.abs(g.x) + 0.35 * (1 - g.z) / 2 + 0.85 * (1 - g.y)
    # The other way: up the posts, then in along the top to the middle
    climb = 0.85 * (1 + g.y) + (1 - np.abs(g.x)) + 0.35 * (1 - g.z) / 2
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": g, "near": near, "top": top, "floor": floor,
            "spill": spill.astype(np.float32), "climb": climb.astype(np.float32), "ax": np.abs(g.x),
            "clock": 0.0, "stroke": np.array([0.0, 0.37, 0.71]), "hit": np.zeros(3), "flow": 0.0,
            "bass": 0.0, "kick": 9.0, "crown": 0.0, "crowns": 0}


def render(f, rgb):
    st, c, g, h, dt = f.state, f.colour, f.state["at"], f.state["hero"], f.dt
    s = st["score"].follow(f, h)
    ear, near = s.ear, st["near"]
    beats = dt / s.span
    if f.discontinuity:
        st["hit"][:] = 0
        st["crown"], st["kick"] = 0.0, 9.0
    # A clock in beats that leans on the one that's heard
    st["clock"] += beats
    st["clock"] += ((f.audio.beat - st["clock"] + 0.5) % 1.0 - 0.5) * min(1.0, 6 * dt)
    alive = min(1.0, 3 * f.energy)
    storm, drive = s.storm * min(1.0, s.drive + 0.4), s.drive
    st["bass"] += (h.level - st["bass"]) * (1 - np.exp(-dt / 0.05))
    bass = st["bass"]
    st["kick"] = 0.0 if ear.kick or ear.beat and drive > 0.5 else st["kick"] + beats
    thump = np.exp(-st["kick"] / 0.45)
    if ear.snap and drive > 0.4:
        st["crown"] = 1.0
        st["crowns"] += 1
    st["crown"] *= np.exp(-beats / 0.45)
    build = ear.lift * (1 - min(1.0, s.storm))
    scene = (s.scene + 2 * (s.drops >= 2)) % 4
    wells = storm > 0.3
    jacks = 1.0 if not wells else (1.0 if scene in (1, 3) else 0.0)
    gush = storm if wells and scene != 1 else 0.0

    # --- the pumpjacks ---------------------------------------------------------
    every = 2.0 if wells or drive > 0.5 else 4.0 if ear.lift > 0.3 else 8.0
    together = 1.0 if wells else ear.lift
    goal = (st["clock"] / every + np.array([0.0, 0.5, 0.25]) * (1 - together)) % 1.0
    before = st["stroke"].copy()
    gap = (goal - before + 0.5) % 1.0 - 0.5
    st["stroke"] = (before + beats / every + (gap - beats / every) * min(1.0, 5 * dt)) % 1.0
    struck = (st["stroke"] < 0.3) & (before > 0.7)
    st["hit"] = np.where(struck, 1.0, st["hit"] * np.exp(-beats / 0.6))
    lift = np.abs(np.sin(np.pi * st["stroke"])) ** 0.8          # falls hard, 0 is in the ground
    head = -0.88 + 1.7 * lift
    if jacks:
        power = alive * jacks * (1 - 0.6 * build) * (0.55 if gush else 1.0)
        reach = (0.38 + 0.24 * bass * drive + 0.12 * thump * drive) * (1 - 0.35 * build)
        d0, d1 = np.abs(g.y + g.x * head[0]), np.abs(g.y - g.x * head[1])
        d = np.minimum(d0, d1)
        heat = np.clip(1 - d / reach, 0, 1)
        iron = np.clip((d - 0.16) * 25, 0, 1)                   # the beam itself is black
        glow = heat * iron * near * power
        rgb += c["rust"] * (glow * 0.40)[:, None]
        rgb += c["copper"] * (glow * heat * (0.35 + 0.5 * bass))[:, None]
        # Snare: the light catches both sides of the iron
        rim = np.clip(1 - np.abs(d - 0.20) / 0.05, 0, 1) * near
        rgb += c["spray"] * (rim * power * (0.10 + 1.0 * st["crown"] * drive))[:, None]
        # The third jack works the middle of the floor and nods over the top edge
        mid = np.clip((0.30 - st["ax"]) * 20, 0, 1) * near
        rgb += c["copper"] * (mid * power * np.where(st["floor"], st["hit"][2], st["top"] * lift[2] ** 2 * 0.7))[:, None]
        # Hammer heads: molten blocks on the front posts
        front = g.z > 0.6
        for k, side in ((0, g.x < -0.6), (1, g.x > 0.6)):
            block = np.clip((0.21 - np.abs(g.y - head[k])) * 20, 0, 1) * (side & front)
            rgb *= (1 - block * jacks * 0.9)[:, None]
            rgb += c["spray"] * (block * power * (0.95 + 0.5 * st["hit"][k]))[:, None]
            # Sparks run in along the floor from where it struck
            run = (1 + g.x if k == 0 else 1 - g.x) - 1.5 * (1 - st["hit"][k])
            rgb += c["molten"] * (st["floor"] * near * np.clip(1 - np.abs(run) / 0.32, 0, 1)
                                  * st["hit"][k] ** 0.5 * (st["hit"][k] > 0.05) * power)[:, None]

    # --- the gusher -----------------------------------------------------------
    st["flow"] += beats * (0.55 + 0.7 * thump + 0.5 * bass)
    if gush > 0.01:
        two = scene == 2
        way = st["climb"] if two else st["spill"]
        far = 1.7 + 0.8 * bass + 0.5 * thump + (0.5 if two else 0)   # how far the pressure carries it
        far = min(far, 0.7 + 2.6 * s.since) if s.since < 4 else far  # the first blast has to get there
        slug = (way * 1.15 - st["flow"]) % 1.0
        body = np.clip((0.52 - slug) * 14, 0, 1) * np.clip(slug * 14, 0, 1)
        body *= np.clip((far - way) * 5, 0, 1) * (~st["floor"] if not two else 1.0)
        hot = np.clip(1.25 - way / far, 0.25, 1)
        width = 0.13 + 0.22 * bass
        if two:  # the middle is where the two streams smash together
            smash = np.clip(1 - st["ax"] / (0.15 + 0.45 * thump), 0, 1) * st["top"]
            rgb += c["spray"] * (smash * near * gush * alive * (0.3 + 0.9 * thump))[:, None]
        else:
            body = body * np.clip((st["ax"] - width) * 25, 0, 1)
            lip = np.clip(1 - np.abs(st["ax"] - width - 0.06) / 0.07, 0, 1) * (st["top"] | st["floor"])
            rgb += c["spray"] * (lip * near * gush * alive * (0.5 + 0.7 * bass))[:, None]
        body = body * near * gush * alive * (0.72 + 0.5 * thump) * (1 + 0.6 * np.exp(-s.since / 3))
        rgb += c["copper"] * (body * hot)[:, None]
        rgb += c["molten"] * (body * hot**3 * 0.7)[:, None]
        if s.drops >= 2:  # a petrol sheen in the gaps between slugs
            sheen = np.clip((slug - 0.60) * 14, 0, 1) * np.clip((0.95 - slug) * 14, 0, 1)
            sheen *= np.clip((far - way) * 5, 0, 1) * near * gush * alive * (0.75 + 0.4 * bass)
            mix = 0.5 + 0.5 * np.sin(5 * g.y + 4 * g.x + 1.6 * st["flow"])
            rgb += c["petrol"] * (sheen * mix)[:, None] + c["violet"] * (sheen * (1 - mix))[:, None]
        # Every kick shoves the ground outwards from the well
        ring = 0.2 + 1.1 * min(1.0, st["kick"] * 1.4)
        shove = np.clip(1 - np.abs(st["ax"] - ring) / 0.28, 0, 1) * st["floor"] * near
        rgb += c["molten"] * (shove * gush * alive * np.exp(-st["kick"] / 0.8))[:, None]

    # The snare throws spray off the crown, in different drops each time
    if st["crown"] > 0.03 and wells:
        drops = (g.grain + 0.381 * st["crowns"]) % 1.0 < 0.45
        high = np.clip((g.y - 0.95 + 0.75 * (1 - st["crown"]) + 0.35) * 6, 0, 1)
        rgb += c["spray"] * (drops * high * near * st["crown"] * storm * alive)[:, None]
    rgb *= s.light
