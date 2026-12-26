"""A nosy neighbour at a knothole. Creosote-brown boards shut off the front, banging up and down with the kick,
and a round hole glows in one corner with a green eye in it. It widens at every word, blinks on the clap and ducks
to another hole each bar. Then the fence pokes back: a pink finger jabs along an edge on the off-beat bass, the
boards spin like slats, and more eyes scatter round the frame. In the breakdown one eye is left in the dark, until
something stirs: then the whole street peeps, hole after hole, till the front is all eyes and the kick bangs them shut."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Mind Yo Bizness", "artist": "Get Real", "bpm": 122, "seconds": 331}
SWATCHES = {"creosote": "#8a3208", "plank": "#d8620f", "iris": "#35ff1c", "lamp": "#ffd24a", "white": "#f4ffe8",
            "finger": "#ff1f7a", "nail": "#ffc0da"}
BOARDS, EYES = 7, 12
# Knotholes round the front: right-top, right-bottom, left-bottom, left-top corners, and halfway along each edge
HOLES = np.array([[0.88, 0.88], [-0.88, -0.88], [0.0, 0.9], [-0.88, 0.88], [0.88, -0.88], [-0.9, 0.0], [0.9, 0.0]])


def setup(cube):
    g = Place(cube)
    rail = np.asarray(cube.rails) & ~g.corner
    deep = rail & (np.abs(g.x) > 0.8) & (np.abs(g.y) > 0.8)
    m = np.maximum(np.abs(g.x), np.abs(g.y)) + 1e-6
    x, y = g.x / m, g.y / m
    loop = np.where(x > 0.999, (1 - y) / 2, np.where(y < -0.999, 1 + (1 - x) / 2, np.where(x < -0.999, 2 + (y + 1) / 2, 3 + (x + 1) / 2)))
    u = (np.where(deep, g.z, g.x) + 1) * 0.5 * BOARDS * 0.9999
    front = g.z > 0.6
    return {"hero": Hero("voice", 300, 1500), "score": Score(fade=False), "at": g, "deep": deep, "loop": loop.astype(np.float32),
            "board": u.astype(int), "part": (u % 1.0).astype(np.float32), "front": front,
            "grainy": (0.55 + 0.45 * np.sin(26 * g.y + 3 * np.sin(5 * g.y) + 2 * u.astype(int))).astype(np.float32),
            "near": np.where(front, 1.0, 0.55).astype(np.float32),
            "tall": np.zeros(BOARDS), "goal": np.zeros(BOARDS), "spin": np.zeros(BOARDS), "aim": np.zeros(BOARDS),
            "eye": np.array([0.88, 0.88]), "hole": 0, "shut": 0.0, "poke": 9.0, "where": 0,
            "spots": cube.rng.random(EYES) * 4, "to": cube.rng.random(EYES) * 4, "loud": 0.0, "ref": 0.24, "heat": 0.5,
            "stir": 0.0, "usual": 0.0, "still": 0.0, "known": 1.0, "peep": 0.0}


def render(f, rgb):
    st, c, rng = f.state, f.colour, f.cube.rng
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    wave = f.audio.wave
    now = float(np.sqrt(np.square(np.asarray(wave).mean(axis=1)).mean())) if wave is not None and len(wave) else f.energy * 0.3
    st["loud"] += (now - st["loud"]) * (1 - np.exp(-f.dt / 0.4))
    st["ref"] = max(st["ref"] * np.exp(-f.dt / 900), st["loud"])
    full = np.clip((st["loud"] / st["ref"] - 0.5) / 0.25, 0, 1) if f.energy > 0.1 else 0.0
    st["heat"] += (full - st["heat"]) * (1 - np.exp(-f.dt / (0.12 if full > st["heat"] else 0.8)))
    heat, alive = st["heat"], min(1.0, 4 * f.energy)
    # Something stirs in the dark: a bit louder than the last few bars, but no kick yet
    st["stir"] += (now - st["stir"]) * (1 - np.exp(-beats / 1.5))
    st["usual"] += (now - st["usual"]) * (1 - np.exp(-beats / st["known"]))
    st["known"] = min(16.0, st["known"] + beats)
    st["still"] = st["still"] + beats if heat < 0.35 else 0.0
    if f.discontinuity:
        st["still"], st["peep"], st["known"] = 0.0, 0.0, 1.0
    if st["peep"] == 0 and st["known"] == 16 and st["still"] > 16 and st["stir"] > 1.15 * st["usual"] > 0.01:
        st["peep"] = 1e-3
    if st["peep"] > 0:  # counts up by two eyes a beat, and they all shut when the kick is back or it was nothing
        st["peep"] = min(st["peep"] + 2 * beats, 60.0) if heat < 0.5 and s.since > 1 and st["peep"] < 48 else 0.0
    act = (s.scene + 2 * (s.drops > 0)) % 4  # 0 fence, 1 slats and finger, 2 scattered eyes, 3 the pair
    ease = lambda t: 1 - np.exp(-beats / t)
    n = f.cube.n

    # --- the boards bang on the kick
    if ear.beat:
        odd = ear.beats % 2
        st["goal"][odd::2] = 1.0
        st["goal"][1 - odd::2] = 0.25 + 0.3 * rng.random(len(st["goal"][1 - odd::2]))
        if act in (1, 3) or s.since < 32:
            st["aim"][odd::2] += np.pi / 2
        else:
            st["aim"] = np.round(st["aim"] / np.pi) * np.pi
        st["to"] = (st["to"] + rng.choice([-1, 1], EYES) * (0.25 + 0.6 * rng.random(EYES) * heat)) % 4
    st["tall"] += (st["goal"] * (0.25 + 0.75 * heat) - st["tall"]) * ease(0.12)
    st["spin"] += (st["aim"] - st["spin"]) * ease(0.22)
    b = st["board"]
    face = np.abs(np.cos(st["spin"]))[b]
    solid = (np.abs(st["part"] - 0.44) < 0.40 * face) & (g.y < 2.2 * st["tall"][b] - 1.05)
    fence = {0: 1.0, 1: 1.0, 2: 0.0, 3: 0.8}[int(act)] if heat > 0.3 else 0.45
    wood = solid * st["grainy"] * fence * (0.35 + 0.65 * heat)
    edge = solid * (st["part"] < 0.16) * fence * heat * (0.4 + 0.6 * ear.thump)
    green, lamp, white, pink, nail = (np.zeros(n, np.float32) for _ in range(5))

    # --- little eyes, scattered
    crowd = heat if act == 2 or s.since < 32 else 0.0
    if crowd > 0.05:
        turn = (st["to"] - st["spots"] + 2) % 4 - 2
        st["spots"] = (st["spots"] + turn * ease(0.18)) % 4
        gap = np.abs((st["loop"][:, None] - st["spots"][None].astype(np.float32) + 2) % 4 - 2)
        gap[st["front"], 8:] = 9.0
        gap[~st["front"], :8] = 9.0
        gap[st["deep"]] = 9.0
        d = gap.min(axis=1)
        lid = 0.6 + 0.4 * (1 - ear.crack)
        green += ((d < 0.15 * lid) & (d > 0.045)) * crowd
        white += (d < 0.02) * crowd * 0.8

    # --- the finger, on whatever isn't the kick
    st["poke"] += beats
    if heat > 0.5 and act != 0 and st["poke"] > 0.9 and not ear.beat and 0.35 < f.audio.beat < 0.65:
        st["poke"], st["where"] = 0.0, (st["where"] + 1) % 4
    k, t = st["where"], st["poke"]
    reach = min(1.0, t / 0.12) * np.clip(1.25 - t * 1.1, 0, 1) * heat
    if reach > 0.02:
        side, high = (1, 1, -1, -1)[k], (-1, 1, -1, 1)[k]
        way = g.x * side  # comes in from this side, along the top or the floor, front and back
        here = (g.y * high > 0.72) & ~g.post
        tip = 1.0 - 2.0 * reach
        long = here & (np.where(st["deep"], 1.0, way) > tip) & (np.where(st["deep"], way > 0, True))
        pink += long
        nail += here & ~st["deep"] & (np.abs(way - tip - 0.09) < 0.09)

    # --- the hole and the eye: everything behind it goes dark
    if ear.beat and ear.beats % 4 == 0:
        st["hole"] = (st["hole"] + 1) % len(HOLES)
    if ear.snap:
        st["shut"] = 1.0
    st["shut"] *= np.exp(-beats / 0.22)
    st["eye"] += (HOLES[st["hole"]] - st["eye"]) * ease(0.13)
    wide = 0.52 + 0.20 * h.level + 0.06 * ear.thump * heat
    eyes = [st["eye"]] if act != 3 or heat < 0.3 else [np.array([-0.88, 0.80]), np.array([0.88, 0.80])]
    for ex, ey in eyes:
        dx, dy = g.x - ex, g.y - ey
        r = np.hypot(dx, dy) / wide
        look = 0.14 * np.sin(s.ear.beats * 1.7)
        ri = np.hypot(dx - look * wide, dy) / wide
        hole = r < 1.08
        open_ = np.abs(dy) < wide * (1 - 0.88 * st["shut"])  # the lids
        dark = 1.0 - hole
        wood, edge, pink, nail, green, white = wood * dark, edge * dark, pink * dark, nail * dark, green * dark, white * dark
        seen = (g.z > -0.3) & hole & open_ & (r < 0.82)
        green += seen * (ri > 0.24) * (ri < 0.60) * 1.0
        white += seen * (ri >= 0.60) * 0.75 + seen * (ri < 0.09) * 0.6
        lamp += (np.abs(r - 0.97) < 0.10) * (0.55 + 0.45 * h.level)
    peeps = np.zeros((3, n), np.float32)
    for k in range(min(len(HOLES) - 1, int(np.ceil(st["peep"])))):  # the neighbours, smaller than the one who started it
        ex, ey = HOLES[(st["hole"] + 1 + k) % len(HOLES)]
        lid = min(1.0, st["peep"] - k) * (1 - 0.85 * (np.sin(1.9 * st["peep"] + 2.4 * k) > 0.93))
        dx, dy = g.x - ex, g.y - ey
        r = np.hypot(dx, dy) / 0.40
        ri = np.hypot(dx - 0.05 * np.sin(1.3 * st["peep"] + k), dy) / 0.40
        seen = st["front"] & (np.abs(dy) < 0.40 * lid) & (r < 0.82)
        peeps[0] += seen * (ri > 0.24) * (ri < 0.60)
        peeps[1] += seen * (ri >= 0.60) * 0.75 + seen * (ri < 0.09) * 0.6
        peeps[2] += st["front"] * (np.abs(r - 0.97) < 0.12) * 0.8 * min(1.0, st["peep"] - k)
    if st["peep"] > 0:
        clear = np.hypot(g.x - st["eye"][0], g.y - st["eye"][1]) > 1.08 * wide  # never over the first eye
        green, white, lamp = (a + 1.7 * p * clear for a, p in zip((green, white, lamp), peeps))
    dim = st["near"] * alive * (0.45 + 0.55 * heat)
    for v, name in ((wood, "creosote"), (edge, "plank"), (green, "iris"), (lamp, "lamp"), (white, "white"),
                    (pink, "finger"), (nail, "nail")):
        rgb += np.multiply.outer((v * dim).astype(np.float32), c[name])
