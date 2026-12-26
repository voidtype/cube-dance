"""A small copper hero crosses four strange lands, one on each side of the cube. He leaps the gaps of a violet
causeway, swings across a gold canyon on a rope, ducks a slab of ice turning through the whole frame, then climbs a
crimson stair, hopping whenever the tune does. In a breakdown he walks slower and the lands go dim. At the drop the
ground tips up behind him: a great tilted land, all in bands, and he surfs its front edge from the top of the
frame to the floor, again and again, each time off the next land. The second drop is a canyon, two lands tipping
at once with a rider on each."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
CROWD_TURN = 3  # its best side faces the crowd
SONG = {"title": "Jak's Odyssey", "artist": "KOAN Sound", "bpm": 172.0, "seconds": 315}
SWATCHES = {"copper": "#ff7a2a", "spark": "#ffe0b8", "causeway": "#7a2cff", "canyon": "#d8a400", "ice": "#3aa8ff",
            "stair": "#e8123c"}
LANDS = ("causeway", "canyon", "ice", "stair")
E = 1.3
# Each side: the direction walked along it, and the way it faces
WALK = np.array([[0, 0, 1], [1, 0, 0], [0, 0, -1], [-1, 0, 0]], np.float32)
FACE = np.array([[-1, 0, 0], [0, 0, 1], [1, 0, 0], [0, 0, -1]], np.float32)


def setup(cube):
    g, xyz = Place(cube), np.array(cube.xyz, np.float32)
    return {"hero": Hero("lead", 300, 1100), "score": Score(), "at": g, "xyz": xyz,
            "square": np.square(xyz).sum(axis=1), "u": [xyz @ w for w in WALK], "side": [xyz @ n > 1.0 for n in FACE],
            "clock": 0.0, "hop": 0.0, "ride": 0.0, "trail": [], "steps": np.zeros(8), "scroll": 0.0, "tip": 0.0}


def spot(q, u, y):
    return WALK[q] * u + FACE[q] * E + np.array([0, y, 0], np.float32)


def away(st, at):
    return np.sqrt(np.maximum(st["square"] - 2 * (st["xyz"] @ at) + float(at @ at), 0))


def ease(x):
    x = float(np.clip(x, 0, 1))
    return x * x * (3 - 2 * x)


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats, y = s.ear, f.dt / s.span, st["xyz"][:, 1]
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["trail"], st["clock"] = [], 0.0
    storm = s.storm > 0.6 and s.since < 400
    st["tip"] += (storm - st["tip"]) * (1 - np.exp(-beats / (0.08 if storm else 1.0)))
    st["hop"] = 1.0 if h.note else st["hop"] * np.exp(-beats / 0.45)
    if s.drop:
        st["ride"], st["trail"] = 0.0, []
    riders = []

    if not storm:
        # --- sixteen beats in each land
        st["clock"] += beats * (0.45 + 0.55 * s.drive)
        q = int(st["clock"] // 16) % 4
        k = st["clock"] % 16
        tone = c[LANDS[q]]
        # Each land shows on the side across as well. He's only ever on one of them.
        over = st["side"][(q + 2) % 4]
        side, u = st["side"][q] | over, np.where(over, -st["u"][q], st["u"][q])
        glow = (0.42 + 0.45 * ear.thump * s.drive + 0.15 * s.drive) * alive
        if q == 0:                                  # five stones with gaps, a leap every fourth beat
            j = int(k // 3.2)
            leap = ease((k % 3.2 - 1.9) / 1.3)
            at = -1.04 + 0.52 * (j + leap)
            cell = (u + E) / 0.52
            stone = side & (y < -0.9) & (np.abs(cell % 1.0 - 0.5) < 0.30)
            on = (np.floor(cell) == j) | (np.floor(cell) == j + 1) & (leap > 0.6)
            rgb += (stone * np.where(on, 1.0, 0.4) * glow * 1.4)[:, None] * tone
            hero = spot(q, min(at, E), -E + 0.55 * np.sin(np.pi * leap))
        elif q == 1:                                # the rope: a pendulum hung from the top rail
            swing = -0.80 * np.cos(np.pi * k / 4) * (1 if k < 12 else 1.0)
            t = np.tan(swing)
            at = (2.6 * t, -E) if abs(t) < 0.5 else (np.sign(t) * E, E - E / abs(t))
            rope = np.abs(st["u"][q] - t * (E - y)) / np.hypot(1, t) < 0.16
            rgb += (rope * (0.5 + 0.5 * side) * glow * 1.3)[:, None] * tone
            cliff = side & (np.abs(u) > 1.0) & (y < 0.1) & ((y * 5) % 1.0 < 0.5)
            rgb += (cliff * glow * 0.7)[:, None] * tone
            hero = spot(q, at[0], at[1])
        elif q == 2:                                # he runs, the slab comes round, he ducks
            angle = np.pi * k / 4
            p = turned(st["xyz"], yaw=np.pi / 2, roll=angle) if abs(WALK[q][2]) > 0.5 else turned(st["xyz"], roll=angle)
            d = slab(p, 0.27)
            rgb += (inside(d, 0.02) * glow * 1.5)[:, None] * tone
            hero = spot(q, -E + 2.6 * k / 16, -E)
        else:                                       # up the steps of one post, along the roof, and down
            if k < 9:
                n = k * 8 / 9
                rise = -E + 2.6 * (np.floor(n) + ease((n % 1 - 0.4) / 0.6)) / 8
                hero = spot(q, -E, rise)
                st["steps"][int(n) % 8] = 1.0
            elif k < 13.5:
                hero = spot(q, -E + 2.6 * ease((k - 9) / 4.5), E)
            else:
                hero = spot(q, E, E - 2.6 * ((k - 13.5) / 2.5) ** 2)
            step = np.clip(((y + E) / 2.6 * 8).astype(int), 0, 7)
            tread = side & (u < -0.8) & (((y + E) / 2.6 * 8) % 1.0 < 0.5)
            rgb += (tread * (0.4 + st["steps"][step]) * glow * 1.2)[:, None] * tone
        st["steps"] *= np.exp(-beats / 5)
        riders.append((np.asarray(hero, np.float32), 0.6 if q == 2 and abs(d[away(st, np.asarray(hero, np.float32)).argmin()]) < 0.35 else 1.0))
    else:
        # --- the land tips up behind him: eight beats from the roof to the floor
        st["ride"] += beats
        wave, k = int(st["ride"] // 8), st["ride"] % 8
        st["scroll"] += beats * (0.22 + 0.3 * ear.rumble)
        two = s.drops >= 2
        pair = ((wave % 4, wave % 4), ((wave + 2) % 4, (wave + 1) % 4)) if two else ((wave % 4, wave % 4),)
        fall = 0.62 * k / 8 + 0.38 * ease(k / 8)
        slope = 0.45 + 0.95 * ease(k / 3)          # how steep, as a rise over a run
        front = 1.15 - 2.45 * fall                   # how high he is
        for q, land in pair:
            u = st["u"][q]
            top = front + slope * (E - u)
            deep = (top - y) / np.hypot(1, slope)
            crest = (deep > 0) & (deep < 0.20 + 0.25 * np.exp(-s.since / 2))
            band = (deep > 0.30) & ((deep * 1.9 + st["scroll"]) % 1.0 < 0.5)
            if two:                                  # each land keeps to its own half
                crest, band = crest & (u > -0.1), band & (u > -0.1)
            tone = c[LANDS[land]]
            fade = np.clip(1.1 - deep / 3.0, 0, 1)
            rgb += (band * fade * (0.5 + 0.4 * ear.thump) * alive * st["tip"])[:, None] * tone
            rgb += (crest * (0.85 + 0.15 * ear.thump) * alive * st["tip"])[:, None] * (tone * 0.75 + c["spark"] * 0.25)
            weave = np.sin(np.pi * k / 2) * 0.9       # he carves from one side of the front to the other
            for way in (-1, 1):
                at = WALK[q] * E + FACE[q] * (E * way) + np.array([0, front, 0], np.float32)
                if way * weave >= 0 or abs(weave) < 0.25:
                    riders.append((np.asarray(at, np.float32), 1.0))
    rgb *= s.light

    # --- the hero, with a short copper streak behind him
    show = alive * s.hero_light
    st["trail"] = [[a + beats, p] for a, p in st["trail"] if a < 1.4]
    if not st["trail"] or st["trail"][-1][0] > 0.22:
        st["trail"] += [[0.0, r[0]] for r in riders]
    for age, p in st["trail"][-8:]:
        gone = 1 - age / 1.5
        ember = np.clip((0.08 + 0.2 * gone - away(st, p)) * 40, 0, 1) * gone
        rgb += (ember * 0.7 * show)[:, None] * c["copper"]
    for p, tall in riders:
        gap = away(st, p)
        size = (0.31 + 0.14 * st["hop"] + 0.10 * st["tip"]) * tall
        hole = np.clip((size + 0.13 - gap) * 40, 0, 1)   # a dark rim so he stands out from any land
        rgb *= (1 - hole)[:, None]
        body = np.clip((size - gap) * 40, 0, 1)
        heart = np.clip((size * (0.35 + 0.4 * st["hop"]) - gap) * 40, 0, 1)[:, None]
        rgb += (body * show)[:, None] * (c["copper"] * (1 - heart) + c["spark"] * heart)
