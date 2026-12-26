"""Dirt on a steel plate. Ochre grains lie scattered until the bass hums, then skitter into the hard curves
where the metal holds still, a new figure for every bass note, while the bare steel glints cold on the kick.
Before a drop the dirt is swept down to almost nothing. The drop kicks the plate from below: grains leap up
the posts and land already sorted, a jagged black-and-ochre star growing out of the corners that turns itself
inside out on the beat. The second drop has figure and star at once, each cut out of the other.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Dirty Vibe (Habstrakt Remix)", "artist": "Skrillex", "bpm": 126.0, "seconds": 312}
SWATCHES = {"dirt": "#7a3200", "ochre": "#f08a00", "straw": "#ffd070", "steel": "#5f9cc8"}
MODES = ((1, 2), (1, 3), (2, 3), (1, 4), (3, 4), (2, 5), (3, 5))  # low hum to high ring


def _order(v, grain):
    """0 for the stillest light, 1 for the liveliest, so a share of it is always that share of the cube."""
    out = np.empty(len(v), np.float32)
    out[np.argsort(v + 1e-3 * grain)] = np.linspace(0, 1, len(v), dtype=np.float32)
    return out


def setup(cube):
    g = Place(cube)
    c = lambda m, v: np.cos(m * np.pi * (v + 1) / 2)
    # All strips of an edge count as one bar of the plate, so a curve crosses them in one clean band
    p = np.stack((g.x, g.y, g.z), 1)
    flat_way = np.abs(p) < np.sort(np.abs(p), axis=1)[:, 1:2]
    x, y, z = np.where(flat_way, p, np.sign(p)).T
    figures = []
    for m, n in MODES:
        flat = c(m, x) * c(n, y) - c(n, x) * c(m, y)
        deep = 0.35 * (c(m, z) - c(n, z)) * (np.abs(z) < 1)
        figures.append(_order(np.abs(flat + deep), g.grain))
    tooth = 0.10 * np.abs((g.arm * 9 + 0.5 * (g.run % 2)) % 1 - 0.5)
    star = [_order(np.abs((g.arm * k + 0.5) % 1.0 - 0.5) * -1 + tooth, g.grain) for k in (1.0, 2.0)]
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": g, "figures": figures, "star": star,
            "dust": cube.rng.random(cube.n).astype(np.float32), "shown": figures[0].copy(), "was": figures[0].copy(),
            "goal": 0, "settle": 9.0, "shake": 0.0, "sorted": 0.0, "flip": 0, "turn": 1.0, "drift": 0.0,
            "front": (0.62 + 0.38 * np.clip(2 * g.z + 0.6, 0, 1)).astype(np.float32),
            "tone": np.clip(0.25 + 0.75 * g.grain, 0, 1)}


def render(f, rgb):
    st, c, g, h = f.state, f.colour, f.state["at"], f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["settle"], st["shake"] = 9.0, 0.0
    storm = float(np.clip((s.storm - 0.6) / 0.3, 0, 1))
    pinch = float(np.clip(s.togo / 6, 0.15, 1)) if s.togo < 6 else 1.0

    # Every bass note asks for another figure. The grains need a moment to find it.
    st["settle"] += beats
    if (h.note or ear.beat and s.drive > 0.5) and st["settle"] > 0.7 or s.drop:
        want = int(round(h.pitch * (len(MODES) - 1)))
        if want == st["goal"]:
            want = (want + 1 + ear.beats % 3) % len(MODES)
        st["was"], st["goal"], st["settle"] = st["shown"].copy(), want, 0.0
    q = min(1.0, st["settle"] / 0.45)
    q = q * q * (3 - 2 * q)
    st["shown"] = st["was"] * (1 - q) + st["figures"][st["goal"]] * q

    if ear.snap:
        st["shake"] = 1.0
    st["shake"] *= np.exp(-beats / 0.25)
    hum = max(h.level if h.on else 0.0, s.drive)
    st["sorted"] += (hum - st["sorted"]) * (1 - np.exp(-beats / (0.3 if hum > st["sorted"] else 2.0)))
    st["drift"] += beats * 0.03
    loose = np.abs((st["dust"] + st["drift"] * (0.4 + g.grain)) % 1.0 * 2 - 1)

    # Which light has dirt on it: the figure, the star, or just a mess
    figure = st["shown"]
    scene = s.scene % 3 if s.drops else 1
    starry = storm > 0.05 and (scene != 1 or s.since < 32)
    if ear.beat:
        st["flip"] ^= 1
    st["turn"] += (st["flip"] - st["turn"]) * (1 - np.exp(-beats / 0.12))
    if starry:
        star = st["star"][1 if scene == 2 else 0]
        star = star * (1 - st["turn"]) + (1 - star) * st["turn"]
        if s.drops >= 2:  # each cut out of the other
            star = np.where(figure < 0.30, 1 - star, star)
        figure = figure * (1 - storm) + star * storm
    tidy = st["sorted"]
    metric = figure * tidy + loose * (1 - tidy) + (st["dust"] - 0.5) * (0.42 * (1 - q) + 0.28 * st["shake"]) * tidy
    opening = np.exp(-s.since / 6)
    share = (0.18 + 0.17 * s.drive + 0.05 * storm + 0.09 * opening) * pinch
    lit = np.clip((share - metric) * 28, 0, 1)
    core = np.clip(1 - metric / (0.55 * share), 0, 1)
    level = alive * st["front"] * (0.50 + 0.22 * ear.thump * s.drive + 0.28 * storm) * pinch ** 0.5
    warm = c["dirt"] + (c["ochre"] - c["dirt"]) * st["tone"][:, None]
    warm = warm + (c["straw"] - warm) * (0.75 * core * tidy)[:, None]
    rgb += warm * (lit * level)[:, None]

    # The bare metal answers the kick where the dirt isn't
    bare = np.clip((metric - (1 - 0.26 * ear.thump)) * 14, 0, 1) * (1 - lit)
    rgb += c["steel"] * (bare * ear.thump * s.drive * alive * 0.95 * st["front"] * pinch)[:, None]

    # Kicked from below: grains go up the posts and come down again
    u = s.since / 3 if s.since < 3 else (s.since % 4) / 2 if storm > 0.5 and scene == 2 else 2.0
    if u < 1:
        top = 4 * u * (1 - u) * (0.55 + 0.55 * st["dust"])
        fly = g.post * (g.up < top) * (g.up > top - 0.55)
        rgb += c["straw"] * (fly * st["front"] * alive * (0.9 if s.since < 3 else 0.6))[:, None]
    rgb *= s.light
