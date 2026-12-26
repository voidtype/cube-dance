"""A lilo with a slow puncture. One long ribbed slab, lemon and white, drifts at waist height over pool blue: you see
it as fat striped blocks where it cuts a post, and as a striped reflection on the floor rails under it. It bumps a
post, thinks about it and turns away. All the while it goes flatter and lower, and one end folds up like a tired taco.
Each word of the singer pops one rib out hot pink.

The drop is a pair of lungs: four huge puffs, and with every one another pair of plump ribs pops out round all four
posts, then along the top, until it is drum-tight. Then it squeaks up off the water and spins lazily on its corner, striped right through.
After that it cartwheels on its long edge, or meets a second lilo and they pass each other. Every other drop is blown
up from the floor, rib on rib, and goes straight to the cartwheel."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Take It Easy (Extended Mix)", "artist": "Spencer Ramsay", "bpm": 126.0, "seconds": 240}
SWATCHES = {"lemon": "#ffd000", "white": "#fff6e6", "pool": "#0a50ff", "pink": "#ff2f6a"}
RIB = 0.36   # metres


def setup(cube):
    xyz = np.array(cube.xyz, np.float32)
    at = Place(cube)
    floor = at.up < 0.15
    under = xyz.copy()
    under[:, 1] = 0
    lane = (np.arange(cube.n) // 7 * 0.618) % 1.0
    return {"hero": Hero("voice", 260, 1300), "score": Score(), "at": at, "xyz": xyz, "post": at.post, "top": (at.up > 0.8) & ~at.post, "under": under[floor],
            "floor": np.flatnonzero(floor), "sway": (xyz[floor, 0] * 0.9 + xyz[floor, 2] * 0.55 + 0.12 * lane[floor]),
            "pos": np.array([0.55, 0.2]), "vel": np.array([0.8, 0.6]), "yaw": 0.5, "turn": 0.04, "air": 0.8,
            "bump": 0.0, "clock": 0.0, "spin": 0.0, "pop": 0.0, "rib": 0, "bob": 0.0}


def ramp(v):
    return np.clip(v, 0, 1)


def ease(v):
    v = min(max(v, 0.0), 1.0)
    return v * v * (3 - 2 * v)


def lilo(xyz, half, yaw=0.0, pitch=0.0, roll=0.0, at=(0.0, 0.0, 0.0), fold=0.0):
    """The lights that are inside the slab, how far along it they are, and how deep in (0-1, a hard side)."""
    (a, b), (e, d), (g, k) = ((np.cos(v), np.sin(v)) for v in (yaw, pitch, roll))
    m = (np.array([[g, k, 0], [-k, g, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, e, d], [0, -d, e]])
         @ np.array([[a, 0, -b], [0, 1, 0], [b, 0, a]])).astype(np.float32)
    p = (xyz - np.array(at, np.float32)) @ m.T
    if fold:
        p[:, 1] -= fold * np.square(np.maximum(p[:, 0] - 0.35, 0))
    p = p.T
    deep = np.minimum(half[1] - np.abs(p[1]), np.minimum(half[0] - np.abs(p[0]), half[2] - np.abs(p[2])))
    hit = np.flatnonzero(deep > -0.02)
    return hit, p[0][hit], np.minimum(0.5 + deep[hit] * 25, 1)


def paint(c, along, dim=1.0):
    """Lemon and white ribs with a dark seam between them, and the number of the rib."""
    r = along / RIB
    rib = np.floor(r).astype(int)
    seam = np.abs(r - rib - 0.5) < 0.42
    return np.where((rib % 2 == 0)[:, None], c["lemon"], c["white"] * 0.8) * (seam * dim)[:, None], rib


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, xyz = s.ear, st["xyz"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["pop"] = 0.0
    st["clock"] += beats
    now = st["clock"]
    raging = s.drops > 0 and s.storm > 0.45
    other = s.drops % 2 == 0
    scene = (s.scene % 3 if s.scene < 3 else 1 + s.scene % 2) if raging else -1
    if other and scene in (1, 2):
        scene = 3 - scene
    st["bob"] = 1.0 if ear.beat else st["bob"] * np.exp(-beats / 0.45)
    st["bump"] *= np.exp(-beats / 0.7)
    st["pop"] *= np.exp(-beats / 0.5)
    st["air"] = 1.0 if raging else max(0.12, st["air"] - beats / 75)
    air = st["air"]

    # --- the pool: a few slow glints on the floor rails
    k = st["floor"]
    glint = (st["sway"] + 0.10 * np.sin(now * np.pi / 8) - now / 40) % 0.62 < 0.20
    water = (glint * (0.55 + 0.25 * ear.rumble))[:, None] * c["pool"]

    # --- where the lilo drifts to, and what it does when it meets a post
    speed = 0.055 * (1.8 if raging else 1.0) * (1 - 0.85 * st["bump"])
    st["pos"] = st["pos"] + st["vel"] * speed * beats
    for j in (0, 1):
        if abs(st["pos"][j]) > 0.8 and st["pos"][j] * st["vel"][j] > 0:
            st["vel"][j] *= -1
            st["turn"] *= -1
            st["bump"] = 1.0
    st["yaw"] += st["turn"] * beats * (1 + 2 * st["bump"])
    st["spin"] += beats * np.pi / 16

    light = np.zeros(len(xyz), np.float32)
    colour, rib = np.zeros((len(xyz), 3), np.float32), np.zeros(len(xyz), int)
    if scene == 0 and s.since < 17:
        # the lungs: a breath every four beats, quick in, a little out, and one more pair of ribs each time
        n = int(s.since // 4)
        t = s.since - 4 * n
        breath = (0.35 + 0.65 * ease(t / 0.4)) * (1 + 0.10 * np.exp(-t / 0.4)) - 0.10 * ease((t - 1.5) / 2)
        if n > 3:
            n, breath = 3, 1.1
        size = (n + breath) * 0.335
        # it swells from the middle of every edge out to the corners, posts first, or from the floor up
        away = (xyz[:, 1] + 1.34) / 2 if other else (1 - st["at"].arm) * 1.34
        light = ramp(0.5 + (size - away) * 33)
        band = np.floor(away / 0.335).astype(int)
        seam = np.abs(away / 0.335 - band - 0.5) < 0.40
        fresh = (band >= n) * np.exp(-t / 0.9)
        colour = np.where((band % 2 == 0)[:, None], c["lemon"], c["white"] * 0.8) * (seam * (0.62 + 0.55 * fresh))[:, None]
        rib = band
        if not other:
            light = light * (st["post"] | st["top"] & (n > 1))
    elif scene in (0, 1):
        # up on its corner, or rolling on its long edge
        if scene == 0:
            up = ease((s.since - 17) / 2.5)
            squeak = 0.05 * np.sin(s.since * 40) * (up < 1)
            hit, along, mine = lilo(xyz, (2.3, 0.27 + 0.05 * st["bob"], 1.75), st["spin"], 0.0, 0.92 * up + squeak,
                                    (0, 0.12 * st["bob"], 0))
        else:
            hit, along, mine = lilo(xyz, (2.4, 0.30 + 0.06 * st["bob"], 2.4), np.pi / 4 + 0.25 * np.sin(now * np.pi / 32),
                                    0.0, st["spin"] * 1.5)
        light[hit] = mine
        colour[hit], rib[hit] = paint(c, along, 0.85)
    else:
        # adrift. Flat and folded without air, two of them passing when there is plenty
        rgb[k] += water
        count = 2 if scene == 2 else 1
        for i in range(count):
            sign = 1 - 2 * i
            level = (-0.62 + 0.72 * air if count == 1 else 0.55 * sign * np.cos(now * np.pi / 32)) + 0.05 * np.sin(now * np.pi / 4)
            level += 0.09 * st["bob"] * (count == 2)
            here = (st["pos"][0] * sign, level, st["pos"][1] * sign)
            yaw = st["yaw"] * sign + i
            hit, along, mine = lilo(xyz, (1.95, 0.09 + 0.25 * air + 0.05 * st["bump"], 1.05), yaw, 0.05 * np.sin(now * np.pi / 8),
                                    0.10 * np.sin(now * np.pi / 6) + 0.14 * st["bump"], here, 1.3 * (1 - air))
            colour[hit], rib[hit] = paint(c, along, 0.95)
            light[hit] = np.maximum(light[hit], mine)
            # its reflection, broken by the ripples
            hit, along, mine = lilo(st["under"], (1.95, 1.0, 1.05), yaw, at=(here[0], 0, here[2]))
            wet, _ = paint(c, along + 0.05 * np.sin(8 * st["sway"][hit] + now), 0.42)
            rgb[k[hit]] = rgb[k[hit]] * (1 - mine)[:, None] + mine[:, None] * wet
    rgb *= s.light

    # --- the hero: the singer pops the ribs, one for each word
    if h.note:
        seen = np.unique(rib[light > 0.5])
        if len(seen) > 1:  # there has to be a choice, so it's never the whole lilo
            later = seen[seen > st["rib"]]
            st["rib"] = int(later[0] if len(later) else seen[0])
            st["pop"] = 1.0
    on = np.flatnonzero(light > 0)
    hot = ((rib[on] == st["rib"]) * min(st["pop"] * 1.6, 1.0)).astype(np.float32)[:, None]
    lit = light[on][:, None]
    body = colour[on] * (0.88 + 0.25 * h.level + 0.12 * ear.thump) * (1 - hot) + c["pink"] * 1.15 * hot
    rgb[on] = rgb[on] * (1 - lit) + lit * s.hero_light * body
