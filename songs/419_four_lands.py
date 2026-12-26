"""A small copper hero crosses four strange lands, one after another across the front of the cube. He leaps the gaps
of a violet causeway, swings over a gold canyon on a rope, ducks a slab of ice turning through the whole frame, then
climbs a crimson stair. He hops whenever the tune does. Each kick is his footfall, a shock ringing out over the land from
wherever he stands. The snare cracks the sky along the roof, and the bass makes the ground swell up the posts. In a
breakdown he walks slower and the lands go dim. At the drop the ground tips up behind him: a great tilted land, all
in bands, and he surfs its edge from the roof to the floor, one way, then the other, each time off the next land.
Every other eight bars the land rolls right over with him on it. The second drop is a mountain, two lands tipping apart
with a rider on each."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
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
            "riding": False, "shocks": [], "crack": 0, "chip": cube.rng.random((16, 64)) < 0.45,
            "tile": ((g.x + g.z) * 5 + 3 * g.lane + 20).astype(int) % 64, "roof": g.y > 0.74, "clock": 0.0, "hop": 0.0, "ride": 0.0, "trail": [], "steps": np.zeros(8), "scroll": 0.0, "tip": 0.0}


def spot(q, u, y):
    return WALK[q] * u + FACE[q] * E + np.array([0, y, 0], np.float32)


def away(st, at):
    """Squared metres from a point to every light."""
    return st["square"] - 2 * (st["xyz"] @ at) + float(at @ at)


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
        st["trail"], st["shocks"], st["clock"] = [], [], 0.0
    # After the first drop any stretch at full weight is a ride, whatever the deck calls it
    storm = st["riding"] = s.drops > 0 and s.storm > (0.42 if st["riding"] else 0.51) or s.storm > 0.6
    st["tip"] += (storm - st["tip"]) * (1 - np.exp(-beats / (0.08 if storm else 1.0)))
    st["hop"] = 1.0 if h.note else st["hop"] * np.exp(-beats / 0.45)
    if s.drop:
        st["ride"], st["trail"] = 0.0, []
    riders = []

    if not storm:
        # --- sixteen beats in each land
        st["clock"] += beats * (0.45 + 0.55 * s.drive)
        land, q = int(st["clock"] // 16) % 4, 1        # every land is on the front, the crowd's side
        k = st["clock"] % 16
        tone = c[LANDS[land]]
        # Each land shows on the back as well. He's only ever on the front.
        over = st["side"][(q + 2) % 4]
        side, u = st["side"][q] | over, np.where(over, -st["u"][q], st["u"][q])
        glow = (0.42 + 0.45 * ear.thump * s.drive + 0.15 * s.drive) * alive
        if land == 0:                                  # five stones with gaps, a leap every fourth beat
            j = int(k // 3.2)
            leap = ease((k % 3.2 - 1.9) / 1.3)
            at = -1.04 + 0.52 * (j + leap)
            cell = (u + E) / 0.52
            stone = side & (y < -0.9) & (np.abs(cell % 1.0 - 0.5) < 0.30)
            on = (np.floor(cell) == j) | (np.floor(cell) == j + 1) & (leap > 0.6)
            rgb += (stone * np.where(on, 1.0, 0.4) * glow * 1.4)[:, None] * tone
            hero = spot(q, min(at, E), -E + 0.55 * np.sin(np.pi * leap))
        elif land == 1:                                # the rope: a pendulum hung from the top rail
            swing = -0.80 * np.cos(np.pi * k / 4)
            t = np.tan(swing)
            at = (2.6 * t, -E) if abs(t) < 0.5 else (np.sign(t) * E, E - E / abs(t))
            rope = np.abs(st["u"][q] - t * (E - y)) / np.hypot(1, t) < 0.16
            rgb += (rope * (0.5 + 0.5 * side) * glow * 1.3)[:, None] * tone
            cliff = side & (np.abs(u) > 1.0) & (y < 0.1) & ((y * 5) % 1.0 < 0.5)
            rgb += (cliff * glow * 0.7)[:, None] * tone
            hero = spot(q, at[0], at[1])
        elif land == 2:                                # he runs, the slab comes round, he ducks
            angle = np.pi * k / 4
            p = turned(st["xyz"], roll=angle)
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
        riders.append((np.asarray(hero, np.float32), 0.6 if land == 2 and abs(d[away(st, np.asarray(hero, np.float32)).argmin()]) < 0.35 else 1.0))
    else:
        # --- the land tips up behind him: eight beats from the roof to the floor
        st["ride"] += beats
        wave, k = int(st["ride"] // 8), st["ride"] % 8
        st["scroll"] += beats * (0.22 + 0.3 * ear.rumble)
        two = s.drops >= 2
        tilt = 1 if wave % 2 == 0 else 3            # down to the right, then down to the left
        roll = s.scene % 2 == 1
        pair = () if roll else ((1, wave % 4), (3, (wave + 1) % 4)) if two else ((tilt, wave % 4),)
        if roll:                                    # the whole land turns over, bands and all, and he stays on it
            angle = np.pi * k / 4 * (1 if s.drops % 2 else -1)
            along, over = np.cos(angle), np.sin(angle)
            deep = st["xyz"][:, 0] * over - y * along
            tone = c[LANDS[wave % 4]]
            band = (deep > 0.34) & ((deep * 1.9 + st["scroll"]) % 1.0 < 0.5)
            crest = np.abs(deep) < 0.17 + 0.10 * ear.thump
            rgb += (band * (0.55 + 0.4 * ear.thump) * alive)[:, None] * tone
            rgb += (crest * alive)[:, None] * (tone * 0.75 + c["spark"] * 0.25)
            reach = E / max(abs(along), abs(over))
            for way in (-1, 1) if two else (1,):
                riders.append((np.array([along * reach * way, over * reach * way, E], np.float32), 1.0))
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
            for z in (E, -E):                        # always one on the crowd's side
                if z > 0 or weave > 0.25:
                    riders.append((np.array([WALK[q][0] * E, front, z], np.float32), 1.0))

    # --- the drums, wherever he is: footfalls, a cracking sky and the ground heaving
    hit = s.drive * alive
    st["shocks"] = [[p, v + beats] for p, v in st["shocks"] if v < 1.5]
    if ear.kick and (not st["shocks"] or st["shocks"][-1][1] > 0.4):
        st["shocks"].append([np.array(riders[0][0], np.float32), 0.0])
    if ear.snap:
        st["crack"] += 1
    if hit > 0.1:
        for p, v in st["shocks"]:
            far, reach = away(st, p), 0.45 + 2.3 * (1 - np.exp(-v / 0.8))
            ring = (far > (reach - 0.17) ** 2) & (far < (reach + 0.17) ** 2)
            rgb[ring] = (tone * 0.7 + c["copper"] * 0.3) * (hit * min(1.0, 1.6 - v))
        if ear.crack > 0.12:
            sky = st["roof"] & st["chip"][st["crack"] % 16][st["tile"]]
            rgb[sky] = (tone * 0.7 + c["spark"] * 0.2) * (hit * ear.crack)
        if not storm:
            swell = g.post & (y < -1.25 + 1.35 * ear.rumble) & ((y * 4.5 - st["clock"]) % 1.0 < 0.6)
            rgb[swell] = tone * (0.8 * hit)
    rgb *= s.light

    # --- the hero, with a short copper streak behind him
    show = alive * s.hero_light
    st["trail"] = [[a + beats, p] for a, p in st["trail"] if a < 1.4]
    if not st["trail"] or st["trail"][-1][0] > 0.22:
        st["trail"] += [[0.0, r[0]] for r in riders]
    for age, p in st["trail"][-6:]:
        gone = max(0.0, 1 - age / 1.5)
        ember = away(st, p) < (0.10 + 0.2 * gone) ** 2
        rgb[ember] = c["copper"] * (0.7 * gone * show)
    for p, tall in riders:
        gap = away(st, p)
        size = (0.36 + 0.14 * st["hop"] + 0.10 * st["tip"]) * tall
        rgb[gap < (size + 0.15) ** 2] = 0                # a dark rim so he stands out from any land
        rgb[gap < size**2] = c["copper"] * show
        rgb[gap < (size * (0.25 + 0.4 * st["hop"])) ** 2] = c["spark"] * show
