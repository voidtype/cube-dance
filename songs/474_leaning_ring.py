"""Gomeisa, a star that spins so fast it goes flat and throws a ring of dust off its waist. The star is a
hot blue-white ball in the middle of the cube, seen only where its skin reaches the frame, with a glare
that whips round it. A thin dusty rose ring leans round it like a gyroscope and cuts the posts at two
heights as it tips and rights itself, and every note of the lead is a white-hot bead on that cut. Before
the drop it wobbles like a top running down. At the drop it goes over end to end, again and again, and
slings its dust out to the corners, where it piles up. The second drop has two rings, rose and amber, crossed like gimbals.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Gomeisa", "artist": "Ivy Lab", "bpm": 174, "seconds": 348}
SWATCHES = {"core": "#e6f1ff", "blue": "#2f6dff", "rose": "#f0506e", "dust": "#a8324a", "gimbal": "#ff8a3c"}


def _clear(s):
    s.update(spin=0.0, sway=0.0, flip=0.0, rush=0.0, lean=0.2, size=0.98, shells=[], pile=0.0, side=1, bead=9.0,
             tick=0.0, past=[], echo=0.0, before=(0.0, 1.0, 0.0), kicked=0.0, scene=0)


def setup(cube):
    at = Place(cube)
    s = {"score": Score(), "hero": Hero("lead", 290, 800)}
    s["x"], s["y"], s["z"] = (np.asarray(v, np.float32) for v in (at.x, at.y, at.z))
    s["flat2"], s["up2"] = s["x"] ** 2 + s["z"] ** 2, s["y"] ** 2
    s["far"] = np.sqrt(s["flat2"] + s["up2"])
    s["turn"] = np.arctan2(s["z"], s["x"]).astype(np.float32)
    s["grain"], s["corner"] = at.grain, at.corner
    s["near"] = (0.38 + 0.62 * np.clip((s["z"] + 0.7) / 1.4, 0, 1)).astype(np.float32)  # brightest at the front
    s["front"] = s["z"] > 0.66
    s["specks"] = [np.flatnonzero(s["grain"] % 0.25 < part) for part in (0.10, 0.04)]
    _clear(s)
    return s


def _normal(lean, sway, flip):
    """The way the ring faces: leaning by so much, that way, then tipped over towards the crowd."""
    nx, ny, nz = np.sin(lean) * np.cos(sway), np.cos(lean), np.sin(lean) * np.sin(sway)
    return nx, ny * np.cos(flip) - nz * np.sin(flip), ny * np.sin(flip) + nz * np.cos(flip)


def _off(s, n):
    return np.abs(s["x"] * np.float32(n[0]) + s["y"] * np.float32(n[1]) + s["z"] * np.float32(n[2]))


def render(f, rgb):
    s, c, dt = f.state, f.colour, f.dt
    hero = s["hero"]
    score = s["score"].follow(f, hero)
    ear, storm = score.ear, score.storm
    if f.discontinuity:
        _clear(s)
    beats = dt / score.span
    alive = 0.18 + 0.82 * min(1.0, 3 * f.energy)
    second = score.drops >= 2
    scene = score.scene % 3 if storm > 0.5 else 0

    # --- the gyroscope
    if score.drop:
        s["rush"], s["shells"], s["pile"] = 1.0, [0.95], 0.0
    if ear.snap:
        s["kicked"] = 1.0
    s["kicked"] *= np.exp(-beats / 0.7)
    s["rush"] *= np.exp(-beats / 1.8)
    calm = 1 - score.drive
    running_down = np.clip(1 - score.togo / 32, 0, 1) if score.togo < 32 else 0.0
    # It leans over and rights itself about every four bars. Losing speed, it reels
    s["tick"] += beats
    lean = 0.34 + 0.24 * np.sin(2 * np.pi * s["tick"] / 16) + 0.10 * s["kicked"]
    lean += running_down * (0.25 + 0.22 * np.sin(2 * np.pi * s["tick"] / 3))
    s["lean"] += (lean - s["lean"]) * (1 - np.exp(-beats / 0.5))
    s["sway"] += beats * 2 * np.pi / (24 - 14 * running_down - 8 * storm)
    if storm > 0.5 or s["rush"] > 0.05:
        edge_on = 1 + 2.5 * np.sin(s["flip"]) ** 2  # it doesn't linger face on, where it misses the frame
        s["flip"] += beats * edge_on * (0.16 + 0.30 * s["kicked"] + 2.6 * s["rush"]) * (-1 if second else 1)
    else:  # it comes to rest the right way up
        s["flip"] -= np.sin(2 * s["flip"]) * 0.5 * (1 - np.exp(-beats / 3))
    n = _normal(s["lean"], s["sway"], s["flip"])

    # --- the star: a flattened ball that swells with the sub, with a glare going round too fast
    s["spin"] += beats * np.pi * (0.75 + 0.25 * storm)
    size = 1.02 + 0.17 * ear.rumble * (0.4 + 0.6 * score.drive) + 0.05 * calm
    s["size"] += (size - s["size"]) * (1 - np.exp(-beats / 0.15))
    waist, height = s["size"] * (1.05 + 0.08 * storm), s["size"] * (1.02 - 0.14 * storm)
    deep = 1 - np.sqrt(s["flat2"] / waist**2 + s["up2"] / height**2)
    ball = np.clip(deep / 0.03, 0, 1)
    if ball.any():
        glare = np.cos(s["turn"] - s["spin"])
        hot = np.clip((glare - 0.25) * 5, 0, 1) * ball
        if scene == 2:  # eclipsed: only a thin limb is left of it
            ball = ball * (deep < 0.05)
            hot = hot * (deep < 0.05)
        much = alive * (0.65 + 0.35 * storm) * s["near"]
        rgb += c["blue"] * (ball * (1 - hot) * 0.50 * much)[:, None]
        rgb += c["core"] * (hot * 0.95 * much)[:, None]

    # --- the ring and the ghost of where it just was
    off = _off(s, n)
    width = 0.065 + 0.055 * storm
    ring = np.clip(1.7 - off / width, 0, 1)
    s["echo"] += beats
    if s["echo"] > 0.22:
        s["echo"] = 0.0
        s["past"] = [n] + s["past"][:3]
    for i, old in enumerate(s["past"][1:]):
        rgb += c["dust"] * (np.clip(1.5 - _off(s, old) / width, 0, 1) * (0.42 - 0.12 * i) * alive * s["near"])[:, None]
    strong = (0.55 + 0.30 * ear.rumble + 0.25 * storm) * (1 - 0.35 * hero.shine)
    rgb += c["rose"] * (ring * strong * alive * s["near"])[:, None]
    if storm > 0.3 and (second or scene == 1):  # the other gimbal
        m = _normal(s["lean"] + np.pi / 2, s["sway"] * 0.7, -0.6 * s["flip"])
        other = np.clip(1.7 - _off(s, m) / width, 0, 1)
        rgb += c["gimbal"] * (other * 0.9 * storm * alive * s["near"])[:, None]
        rgb += c["core"] * (np.minimum(ring, other) * storm * alive)[:, None]

    # --- dust flung out to the corners
    if storm > 0.5 and ear.beat and ear.beats % 8 == 0:
        s["shells"] = s["shells"][-2:] + [0.95]
    s["shells"] = [r + beats * 0.21 for r in s["shells"]]
    for r in s["shells"]:
        if r > 1.78:
            s["pile"] = min(1.0, s["pile"] + 0.2)
            continue
        p = s["specks"][0]
        rgb[p] += c["rose"] * (np.clip(1.5 - np.abs(s["far"][p] - r) / 0.07, 0, 1) * 1.1 * alive)[:, None]
    s["shells"] = [r for r in s["shells"] if r <= 1.78]
    s["pile"] *= np.exp(-beats / (400 if storm > 0.5 else 60))
    if s["pile"] > 0.02:
        p = s["specks"][1]
        reach = 1.72 - 0.42 * s["pile"]
        rgb[p] += c["dust"] * ((s["far"][p] > reach) * 0.9 * alive * s["near"][p])[:, None]

    rgb *= score.light

    # --- the lead: a bead on the ring, left and right by turns, always on the crowd's side
    s["bead"] += 0.0 if hero.on else beats
    if hero.note and f.energy > 0.03:
        s["bead"], s["side"] = 0.0, -s["side"]
    glow = np.exp(-s["bead"] / 0.5) * score.hero_light * alive
    if glow > 0.02:
        spot = s["front"] & (off < 0.19)
        one = spot & (s["x"] * s["side"] > 0)
        spot = np.flatnonzero(one if one.any() else spot)
        heat = np.clip(1.6 - off[spot] / 0.12, 0, 1) * glow
        rgb[spot] = rgb[spot] * (1 - heat)[:, None] + (c["core"] * (0.35 + 0.65 * glow) + c["rose"] * (0.65 * (1 - glow))) * heat[:, None]
