"""A cable car over the bay at Rio. One lamp-yellow cabin rides along a single top edge while tiny harbour
lights shiver on the floor below, and each hero note drops a lantern into the water: a hard ring of
yellow runs out along the shore from right under the cabin. In a breakdown the cabin hangs nearly still
over fog. At the drop the cable is cut: the loose green ends whip back to their towers and the cabin
swoops from a top corner down through the water and up the far side, a pendulum on the frame.
Eight bars later the loose cable swings like a skipping rope, cutting the posts and rails as it passes.
The second drop cuts two cabins loose, one amber and one coral, that pass each other in the water.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "6793980_Rio_Original_Mix", "artist": "", "bpm": 173.0, "seconds": 229}
SWATCHES = {"lamp": "#ffc21a", "hot": "#fff1b8", "sea": "#00c98a", "deep": "#006b62", "coral": "#ff5a36"}
SIDE = 2.6


def setup(cube):
    x, y, z = cube.xyz.T
    floor = np.flatnonzero(y < -1.12)
    # A swoop is top corner, down, across the floor, up: a path of three edges, 0 to 3
    swoops = {}
    for start in range(8):
        if start & 2:
            for turn in (4, 1):
                a, b, c, d = start, start ^ 2, start ^ 2 ^ turn, start ^ turn
                swoops[start, turn] = [(*cube.route(p, q), i) for i, (p, q) in enumerate(((a, b), (b, c), (c, d)))]
    clump = np.floor(cube.xyz / 0.11).astype(int) @ np.array([73, 179, 283])
    seed = np.random.default_rng(5).random(997)[clump % 997].astype(np.float32)
    return {"hero": Hero("lead", 250, 950), "score": Score(), "at": Place(cube), "floor": floor, "swoops": swoops,
            "seed": seed, "ride": 0.0, "edge": 0, "drops": [], "flare": 0.0, "hit": 0.0, "swing": 0.0, "shiver": 0.0,
            "start": 2, "turn": 4, "sway": 0.0, "rope": 0.0, "splash": []}


def _top(edge):
    """The top rail a cabin rides: its two ends in metres, one of the four in turn."""
    ring = np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]], float) * 1.27
    return ring[edge % 4], ring[(edge + 1) % 4]


def _swoop(rgb, path, head, tail, cabin, colour, trail, power):
    """A cabin with hard sides at ``head`` along the path, and the light it drags behind it."""
    for idx, along, i in path:
        behind = head - (along + i)
        body = np.abs(behind) < cabin
        streak = np.where(behind > cabin, np.clip(1 - behind / tail, 0, 1) ** 1.6, 0) * (np.abs(behind) < tail)
        rgb[idx] += (trail * (1.0 * power * streak)[:, None] + colour * (1.3 * power * body)[:, None]).astype(np.float32)


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, xyz = s.ear, f.cube.xyz
    beats = f.dt / s.span * (0 if f.freeze else 1)
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["drops"].clear(), st["splash"].clear()
    loose = s.storm if s.drops else 0.0
    st["hit"] = 1.0 if ear.beat else st["hit"] * np.exp(-beats / 0.45)
    st["flare"] = 1.0 if h.note else st["flare"] * np.exp(-beats / 0.7)
    st["shiver"] += beats
    st["ride"] += beats * (0.35 + 0.65 * s.drive) / 16  # one rail in sixteen beats, then the next
    if st["ride"] >= 1:
        st["ride"] -= 1
        st["edge"] += 1

    # --- the harbour: small clumps of light on the floor rails, each with its own shiver
    fl = st["floor"]
    seed = st["seed"][fl]
    blink = 0.5 + 0.5 * np.sin(TAU * (seed * 31 + st["shiver"] * (0.12 + 0.2 * (seed * 7 % 1))))
    on = (seed < 0.24) * blink ** 2
    yellow = (seed * 53 % 1 < 0.45)[:, None]
    rgb[fl] += np.where(yellow, c["lamp"], c["sea"]) * (on * alive * (0.75 - 0.35 * loose))[:, None]

    # --- the hanging cabin, its cable and the rings it leaves on the water
    a, b = _top(st["edge"])
    u = 0.5 - 0.5 * np.cos(np.pi * st["ride"])
    st["sway"] += beats / 4
    here = a + (b - a) * u
    run = (b - a) / np.linalg.norm(b - a)
    side = np.array([run[1], -run[0]])
    line = xyz[:, 0] * run[0] + xyz[:, 2] * run[1]          # along this rail
    off = xyz[:, 0] * side[0] + xyz[:, 2] * side[1]          # and out from the cube's middle
    out = off * np.sign(here @ side) > 1.05
    place = here @ run
    hanging = (1 - loose) * alive
    if h.note:
        st["drops"] = st["drops"][-4:] + [[0.0, place, st["edge"] % 4, h.pitch]]
    if hanging > 0.02:
        top = out & (xyz[:, 1] > 1.24)
        rgb += c["sea"] * (top * 0.55 * hanging)[:, None]
        rgb += c["deep"] * ((xyz[:, 1] > 1.24) & ~out)[:, None] * (0.5 * hanging)  # the other cables, unlit but there
        for w in st["drops"]:
            if w[2] != st["edge"] % 4:
                continue
            front = 0.12 + 0.55 * w[0]
            ring = (np.abs(np.abs(line - w[1]) - front) < 0.13) & out & (xyz[:, 1] < -1.1)
            rgb += c["lamp"] * (ring * 1.3 * np.exp(-w[0] / 1.8) * hanging)[:, None]
        # Fog on the water when the beat has gone
        fog = np.clip(1 - np.abs(g.up - 0.13 - 0.05 * np.sin(2.2 * line + st["sway"])) / 0.075, 0, 1)
        rgb += c["deep"] * (fog * (1 - s.drive) * 0.9 * hanging)[:, None]
        # A soft kick lifts the water on the two towers this cable hangs from
        lap = out & g.post & (xyz[:, 1] < -1.25 + 0.75 * st["hit"] * s.drive)
        rgb += c["sea"] * (lap * 0.7 * hanging * s.drive)[:, None]
    for w in st["drops"]:
        w[0] += beats
    st["drops"] = [w for w in st["drops"] if w[0] < 6]

    # --- cut loose
    if s.drop or s.since < 900 and loose > 0.3 and ear.beat and ear.beats % 4 == 0 and st["swing"] > 3:
        if not s.drop:
            st["start"] ^= st["turn"]
            st["turn"] = 5 - st["turn"]
        st["swing"] = 0.0
    st["swing"] += beats
    if loose > 0.02:
        part = s.scene % 3
        phase = min(1.0, st["swing"] / 3.6)
        head = 3 * (0.5 - 0.5 * np.cos(np.pi * phase))      # slow at the top, fastest in the water
        pace = np.sin(np.pi * phase)
        power = loose * (0.8 + 0.2 * st["hit"])
        size = 0.17 + 0.07 * st["flare"]
        _swoop(rgb, st["swoops"][st["start"], st["turn"]], head, 0.3 + 1.9 * pace, size, c["lamp"], c["sea"], power)
        other = c["coral"] if s.drops >= 2 or part == 2 else c["lamp"]
        # Its twin comes from the far corner
        _swoop(rgb, st["swoops"][st["start"] ^ 5, st["turn"]], head, 0.3 + 1.9 * pace, size, other, c["lamp"] if s.drops >= 2 else c["sea"], power)
        # The cut: green ends whip back from the middle of every top rail to the towers
        if s.since < 6:
            gap = s.since / 3
            whip = (g.up > 0.93) & (g.arm < 1.05 - gap)
            rgb += c["sea"] * (whip * 1.1 * loose)[:, None]
            rgb += c["hot"] * ((g.up > 0.93) & (np.abs(g.arm - (1.05 - gap)) < 0.09))[:, None] * 1.2
        # The bay slops from side to side with the swing: a tilted sheet of water with a bright skin
        lean = (g.x if st["turn"] == 4 else g.z) * np.sign(f.cube.corner_xyz[st["start"]][0 if st["turn"] == 4 else 2])
        depth = 0.085 + 0.05 * st["hit"] + 0.24 * np.sin(np.pi * phase) * np.cos(np.pi * phase) * lean * 2 - g.up
        rgb += c["deep"] * ((depth > 0) * 0.42 * loose)[:, None]
        rgb += c["sea"] * ((np.abs(depth) < 0.022) * 0.9 * loose)[:, None]
        # The bow wave: where the cabin goes through the water, the floor lights ahead on each kick
        wave = np.abs(np.abs(g.x if st["turn"] == 4 else g.z) - (1.0 - 0.9 * st["hit"])) < 0.09
        rgb += c["sea"] * (wave * (g.up < 0.09) * st["hit"] * loose)[:, None]
        if part == 1 or s.drops >= 2:
            # The loose cable turns like a skipping rope, a bowed line swept round into a sheet
            st["rope"] += beats / 4
            ang = TAU * st["rope"]
            bow = 1.75 * np.cos(np.clip(g.x, -1, 1) * np.pi / 2 * 0.55)
            side_ = np.cos(ang) * g.y - np.sin(ang) * g.z
            front = np.sin(ang) * g.y + np.cos(ang) * g.z
            rope = (np.abs(side_) < 0.17) & (front > 0) & (front < bow)
            rgb += c["sea"] * (rope * 1.0 * loose)[:, None]

    rgb *= (1 - 0.35 * h.shine) * s.light

    # --- the hero: the cabin itself, burning brighter on every note
    if hanging > 0.02:
        half = 0.36 + 0.14 * st["flare"]
        gap = np.abs(line - place)
        cabin = out & (xyz[:, 1] > 0.98) & (gap < half)
        window = np.abs(gap - half * 0.5) > 0.035           # the dark bars between its windows
        glow = c["lamp"] * 0.85 + c["hot"] * 0.9 * st["flare"]
        rgb += glow * (cabin * window * hanging * s.hero_light)[:, None]
        image = out & (xyz[:, 1] < -1.2) & (gap < half * 0.8) & (np.sin(line * 60 + 3 * st["shiver"]) > 0)
        rgb += c["lamp"] * (image * (0.35 + 0.5 * st["flare"]) * hanging * s.hero_light)[:, None]
    else:
        st["ride"] = 0.5
    if loose > 0.3 and st["flare"] > 0.03:                  # adrift, each note lights the tower it left from
        x0, z0 = f.cube.corner_xyz[st["start"]][[0, 2]]
        gone = 1 - st["flare"]
        lantern = (np.hypot(xyz[:, 0] - x0, xyz[:, 2] - z0) < 0.4) & (np.abs(g.up - (0.92 - 0.75 * gone)) < 0.07)
        rgb += c["hot"] * (lantern * (0.5 + 0.8 * st["flare"]) * loose * s.hero_light)[:, None]
