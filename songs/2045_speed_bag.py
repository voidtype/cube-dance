"""A gym above a bookmaker's, one speed bag. An oxblood leather teardrop hangs from the middle of the top
ring and every bass hit rattles it front, back, front in triplets, slapping the rails under one tungsten
bulb whose pools of light sway on the floor. Chalk marks on a back post count the rounds. In the breakdown
it only swings, slow and wide, creaking. The drop is the haymaker: it rips off its swivel and ricochets
corner to corner inside the frame, a hoop of light bursting from every corner it hits; then uppercuts,
two bags crossing, and a knock-down with the referee's count climbing the posts.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Beatdown (feat. Vanilla ACE)", "artist": "Destructo/Wax Motif/Vanilla Ace", "bpm": 124.0, "seconds": 350}
SWATCHES = {"oxblood": "#d00614", "tungsten": "#ff9630", "chalk": "#ffeccc", "rope": "#1c48d8"}
KNOBS = {"bag": Knob(1.0, 0.7, 1.5), "bulb": Knob(0.7, 0, 1.2)}
PADS = {"punch": Pad("fire", "oxblood")}

# Corners in the order it hits them: no two in a row share an edge, so it always crosses the room
FLIGHT = (0, 7, 4, 1, 6, 3, 5, 2)
SWIVEL = (0.0, 1.38, 0.0)


def setup(cube):
    xyz = np.asarray(cube.xyz, np.float32)
    x, y, z = xyz.T
    corner = np.asarray(cube.corner_xyz, np.float32)
    return {"hero": Hero("bass", 55, 300), "score": Score(), "at": Place(cube), "xyz": xyz,
            "far": [np.sqrt(np.square(xyz - p).sum(1)) for p in corner], "corner": corner,
            "post": [np.flatnonzero((np.abs(x - a) < 0.36) & (np.abs(z - b) < 0.36)) for a, b in
                     ((-1.3, 1.3), (1.3, 1.3), (1.3, -1.3), (-1.3, -1.3))],
            "clock": 0.0, "late": False, "rattle": 9.0, "hits": 0, "side": 1.0, "swing": 0.0, "puff": 0.0, "bulb": 0.0, "push": 0.0}


def teardrop(p, r, long):
    """Metres to a bag hanging down -y from the origin: a cone that runs into a ball."""
    down = -p[:, 1]
    out = np.hypot(p[:, 0], p[:, 2])
    ball = np.hypot(out, down - long) - r
    neck = np.where((down > 0) & (down < long), (out - r * (down / long) ** 1.4) * 0.8, 9.0)
    return np.minimum(ball, neck)


def leather(rgb, d, tone, seam):
    """The bag lit all through, with a paler rim where the frame passes its skin."""
    rgb += np.clip(0.5 - d * 25, 0, 1)[:, None] * tone
    rgb += (np.clip(1 - np.abs(d + 0.05) / 0.05, 0, 1))[:, None] * seam


def render(f, rgb):
    st, c, h, at = f.state, f.colour, f.state["hero"], f.state["at"]
    s = st["score"].follow(f, h)
    ear, dt, span, xyz = s.ear, f.dt, s.span, st["xyz"]
    if f.discontinuity:
        st.update(rattle=9.0, puff=0.0, push=0.0)
    if s.drop:     # the last act has its own drop, also when the song is mixed in halfway
        st["late"] = s.drops > 1 or bool(f.track and f.track.duration and (f.track.elapsed or 0) > 0.5 * f.track.duration)
    alive = min(1.0, 3 * f.energy)
    beats = 0.0 if f.freeze else dt / span
    st["clock"] += beats + ((f.audio.beat - st["clock"] + 0.5) % 1.0 - 0.5) * min(1.0, 5 * dt)
    clock = st["clock"]
    storm, calm = s.storm > 0.55, s.calm > 6
    ox, tung, chalk, rope = (c[k] for k in ("oxblood", "tungsten", "chalk", "rope"))
    x, y, z = xyz.T

    # --- a hit: three rebounds to the beat, each softer
    st["rattle"] += beats
    if (h.note or f.pad["punch"].pressed) and st["rattle"] > 0.45:
        st["rattle"], st["side"], st["hits"] = 0.0, -st["side"], st["hits"] + 1
        st["puff"] = 1.0
        st["push"] = st["side"]
    st["puff"] *= np.exp(-dt / (0.35 * span))
    st["push"] *= np.exp(-dt / (1.5 * span))
    st["bulb"] = 0.35 * st["push"] * np.cos(np.pi * st["rattle"]) + 0.12 * np.sin(clock * np.pi / 4)
    act = min(3, s.opened // 32)
    size = f.knob["bag"]

    # --- the room: the bulb's pools on the floor square, with the bag's shadow in them
    if not storm:
        sway = st["bulb"]
        pool = np.hypot(x - 0.4 * sway, z - sway)          # a round lamp-lit patch, so a bar on each floor edge
        lit = (y < -0.95) & (pool < 1.38)
        power = f.knob["bulb"] * alive * (0.24 if not calm else 0.42)
        rgb += (lit * power)[:, None] * tung
        if act >= 1 and not calm:          # the ropes: three bands on the corner posts, plucked by the kick
            band = np.abs((y / 0.62 + 0.5) % 1.0 - 0.5) * 0.62 < 0.055 + 0.03 * ear.thump
            rgb += (band * at.post * (np.abs(y) < 0.8) * (0.15 + 0.75 * ear.thump) * alive)[:, None] * rope
        if act >= 2 and not calm:          # rounds in chalk on one back post: four bars, then a new set
            on = st["post"][3]
            count = (s.opened // 8) % 5
            mark = ((y[on] + 0.95) / 0.38)
            rgb[on] += ((mark > 0) & (mark < count) & (mark % 1 < 0.38))[:, None] * chalk * (0.6 * alive)
    else:
        kind = (s.scene + 2 * st["late"]) % 4
        n, part = int(np.floor(clock)), clock % 1.0
        # It arrives on the beat: slow off the wall, then fast
        go = part ** 1.5
        bags = []
        if kind == 0:
            bags = [(st["corner"][FLIGHT[n % 8]], st["corner"][FLIGHT[(n + 1) % 8]], FLIGHT[n % 8])]
        elif kind == 1:                    # uppercuts: up a post on the beat, over the top, down the next
            j = (n // 2) % 4
            a = (1, 5, 4, 0)[j]            # floor corners, going round
            a, b = (a, a ^ 2) if n % 2 == 0 else (a ^ 2, (1, 5, 4, 0)[(j + 1) % 4])
            bags = [(st["corner"][a], st["corner"][b], a)]
            go = 1 - (1 - part) ** 2
        elif kind == 2:                    # two of them, always at opposite corners
            for flip in (0, 7):
                a, b = FLIGHT[n % 8] ^ flip, FLIGHT[(n + 1) % 8] ^ flip
                bags.append((st["corner"][a], st["corner"][b], a))
        else:                              # down! It rocks on the canvas while the count goes up
            eight = clock % 8
            rock = 0.75 * np.sin(clock * np.pi / 2) * (1 - 0.6 * eight / 8)
            here = np.array([rock, -1.25, 1.25], np.float32)
            d = np.sqrt(np.square((xyz - here) * (0.75, 1.1, 1.0)).sum(1)) - 0.50 * size
            leather(rgb, d.astype(np.float32), ox * 1.1, tung * 0.5)
            step = int(eight) + 1
            for j, on in enumerate(st["post"]):
                k = step - 2 * j
                mark = (y[on] + 1.3) / 1.3
                full = mark < min(2, k)
                fresh = np.abs(mark - (k - 0.5)) < 0.5
                rgb[on] += (full * 0.42 + (full & fresh) * 0.75 * (1 - part))[:, None] * tung
            edge = (z < -0.95) & (y > 0.95) & ((x * 2.3 + 0.5) % 1.0 < 0.5)
            rgb += (edge * ear.thump * 0.8)[:, None] * rope
        if kind in (0, 2):                 # the last three corners it hit are still bruised
            for ago in (1, 2, 3):
                fade = max(0.0, 1 - (ago - 1 + part) / 3.2)
                for flip in ((0,) if kind == 0 else (0, 7)):
                    old = st["far"][FLIGHT[(n - ago) % 8] ^ flip]
                    rgb += np.clip((0.55 + 0.75 * fade - old) * 20, 0, 1)[:, None] * ox * (0.85 * fade)
        for a, b, hit in bags:
            here = a + (b - a) * go
            squash = 0.95 if kind else 1.10
            d = np.sqrt(np.square(xyz - here).sum(1)) - squash * size * (1 - 0.25 * go * (1 - go))
            leather(rgb, d, ox, tung * 0.7)
            far = st["far"][hit]
            # The hoop that bursts from the corner it just left, and the dent glowing there
            hoop = np.clip(1.4 - np.abs(far - 0.4 - 2.3 * part) / 0.17, 0, 1) * (1 - part) ** 0.5
            rgb += hoop[:, None] * tung
            dent = (far < 0.50) * (1 - part) ** 2
            rgb += dent[:, None] * (chalk * 0.9)
            last = np.clip(1 - np.abs(far - 0.15 - 1.5 * part) / 0.05, 0, 1) * (1 - part)
            rgb += last[:, None] * ox
        if kind in (0, 2):                 # every fourth blow the ropes on two posts twang
            if n % 4 == 3:
                band = np.abs((y / 0.62 + 0.5) % 1.0 - 0.5) * 0.62 < 0.06
                rgb += (band * at.post * (np.abs(y) < 0.8) * (x * z * (1 if n % 8 == 3 else -1) > 0) * (1 - part))[:, None] * rope

    rgb *= s.light * (1 - 0.3 * h.shine * (not storm))

    # --- the hero: the bag on its swivel
    show = alive * s.hero_light
    if not storm and show > 0.01:
        q = st["rattle"]
        if calm:
            angle, about = 1.12 * np.sin(clock * np.pi / 4), 0.9 * np.sin(clock * np.pi / 32)
        else:
            stroke = min(q * 3, 3.0)       # three slaps to a beat, then it hangs shivering
            soft = np.exp(-max(0.0, q - 1.0) / 0.5)
            angle = st["side"] * 1.36 * np.cos(np.pi * stroke) * soft
            about = 0.0 if (st["hits"] // 8) % 2 == 0 else np.pi / 2
        p = turned(xyz, yaw=about, pitch=angle, at=SWIVEL)
        p[:, 0] *= 0.72                    # a fat bag, wider than it is deep
        d = teardrop(p, 0.80 * size, 1.20)
        shine = 0.95 + 0.5 * st["puff"]
        leather(rgb, d, ox * (show * shine), tung * (0.8 * show))
        # Its shadow slides along the two rails beside it, so the eye can follow it over
        way = z * np.cos(about) + x * np.sin(about)
        beside = np.abs(x * np.cos(about) - z * np.sin(about)) > 0.95
        slide = np.abs(way - 1.25 * np.sin(angle) * (-1)) < 0.17
        rgb += (slide & beside & (y > 0.95))[:, None] * ox * (0.75 * show)
        # Chalk dust knocked loose at the slap
        dust = (at.grain > 0.72) * (np.abs(d) < 0.55 * (1.2 - st["puff"])) * (y > 0.8)
        rgb += (dust * st["puff"] * show)[:, None] * chalk
    elif storm:
        dust = (at.grain > 0.8) * st["puff"] * (st["far"][FLIGHT[int(np.floor(clock)) % 8]] < 1.1)
        rgb += (dust * 0.8)[:, None] * chalk
    f.light("punch", ox, 0.3 + 0.7 * st["puff"])
