"""A mirror you can climb through. A silver sheet stands upright in the frame. On this side the world
is thin straight grey lines, one strip an edge. On the far side the same frame is curved: lilac and
acid-green rings that bulge and slide with the bass.

Intro: the mirror is a bare square against one side, and walks inwards, turning what it passes.
Breakdown: it lies down flat like a pool and the tune drops rings into it. Drop: it stands up and
spins on its middle, half a turn a beat, so the two worlds swap places on every kick. Later it is two
mirrors crossed, a round one that swallows you, and a sheet that tumbles end over end. The second
drop begins with the crossed pair. Every note of the tune is a knock: the glass glares and one white ring runs off into the curved side.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score, skin, turned

API = 1
SONG = {"title": "Different World", "artist": "Feed Me", "bpm": 128.0, "seconds": 276}
SWATCHES = {"silver": "#dfeaff", "grey": "#6f7a8c", "lilac": "#a64dff", "green": "#5dff5a", "knock": "#ffffff"}


def setup(cube):
    at = Place(cube)
    # One strip on each edge, the straight world is drawn with those alone
    thin, seen = np.zeros(cube.n, bool), set()
    far = np.abs(cube.xyz).sum(axis=1)
    for part in sorted(cube.runs, key=lambda r: -float(far[r].mean())):
        edge = int(at.edge[(part.start + part.stop) // 2])
        if not cube.corners[part.start] and edge not in seen:
            seen.add(edge)
            thin[part] = True
    return {"at": at, "thin": thin, "p": cube.xyz.astype(np.float32), "hero": Hero("lead", 330, 900),
            "score": Score(), "yaw": 0.0, "from": 0.0, "to": 0.0, "turn": 9.0, "slide": 0.0, "flat": 0.0,
            "place": 1.22, "bulge": 0.0, "knocks": [], "walk": 0.0}


def render(f, rgb):
    st, c, dt, p = f.state, f.colour, f.dt, f.state["p"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["knocks"].clear()
        st.update(place=1.22, flat=0.0, turn=9.0, walk=0.0)

    def ease(name, to, up, down=None):
        st[name] = float(st[name] + (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up))))

    alive = min(1.0, 3 * f.energy)
    storm = s.storm > 0.5
    calm = float(np.clip(1 - 1.8 * s.drive, 0, 1)) * min(1.0, s.calm / 8) * (s.drops > 0 or st["walk"] > 100) * (not storm)
    scene = (s.scene + (s.drops >= 2)) % 4 if storm else -1
    ease("flat", calm, 5.0, 0.25)
    ease("bulge", ear.rumble, 0.12, 0.6)
    st["slide"] += beats * (0.10 + 0.55 * st["bulge"] * (0.4 + 0.6 * storm))
    # It walks in from one side over twenty bars
    st["walk"] += beats * alive
    goal = 0.0 if storm or calm > 0.5 else 1.22 - 1.22 * min(1.0, st["walk"] / 80) if not s.drops else 0.35
    ease("place", goal, 0.25 if storm else 0.8)

    # --- where the glass is ------------------------------------------------------
    if ear.beat or s.drop:
        step = np.pi if scene in (0, 3) else np.pi / 4 if scene == 1 else 0.0
        st["from"], st["to"], st["turn"] = st["to"], st["to"] + step, 0.0
    st["turn"] += beats / 0.62
    k = min(1.0, st["turn"])
    angle = st["from"] + (st["to"] - st["from"]) * k * k * (3 - 2 * k) + 0.35
    if st["to"] > 40 * np.pi:
        st["from"] -= 40 * np.pi
        st["to"] -= 40 * np.pi
    if scene == 0:
        q = turned(p, yaw=angle)
        d = q[:, 0]
    elif scene == 1:  # two sheets crossed: opposite quarters are the same world
        q = turned(p, yaw=angle)
        d = np.where(q[:, 0] * q[:, 2] > 0, 1, -1) * np.minimum(np.abs(q[:, 0]), np.abs(q[:, 2]))
    elif scene == 2:  # a round one, it swells on the kick over a corner and slides to the next
        way = 2 * np.pi * (ear.beats // 4 + min(1.0, (ear.beats % 4 + k) / 1.0)) * 0.25
        mid = np.array([1.25 * np.cos(way), 0.35, 1.25 * np.sin(way)], np.float32)
        d = 1.05 + 0.45 * np.exp(-st["turn"] * 0.9) - np.sqrt(np.square(p - mid).sum(axis=1))
    elif scene == 3:
        q = turned(p, yaw=0.4, pitch=angle)
        d = q[:, 1]
    else:  # upright and walking, or laid down as a pool
        lean = st["flat"] * np.pi / 2
        d = float(np.cos(lean)) * (p[:, 0] - st["place"]) - float(np.sin(lean)) * (p[:, 1] + 0.35)
        if calm > 0.02:
            d = d + 0.05 * st["flat"] * np.sin(3 * p[:, 0] + 2 * p[:, 2] + 0.8 * f.t)
    beyond = np.clip(0.5 + d / 0.03, 0, 1)

    # --- this side: straight, thin, grey ---------------------------------------------
    plain = st["thin"] * (1 - beyond) * alive * (0.34 + 0.25 * ear.thump * (not storm))
    rgb += c["grey"] * plain[:, None]

    # --- the other side: everything is round -------------------------------------------
    off = p - np.array([0.5 * np.sin(0.21 * f.t), 0.45 * np.cos(0.17 * f.t), -0.4], np.float32)
    bent = np.sqrt(np.square(off).sum(axis=1)) * 1.35 + 0.22 * st["bulge"] * np.sin(3.2 * p[:, 1] + 2 * p[:, 0]) - st["slide"]
    ring = bent % 1.0
    wide = 0.27 + 0.22 * st["bulge"]
    shape = np.clip((wide / 2 - np.abs(ring - 0.5)) * 14, 0, 1)
    odd = (np.floor(bent) % 2)[:, None]
    tone = c["lilac"] * odd + c["green"] * (1 - odd)
    power = (0.26 + 0.22 * st["bulge"] + storm * (0.45 + 0.35 * ear.thump)) * (1 - 0.45 * calm)
    rgb += tone * (shape * beyond * power * alive * (1 - 0.35 * h.shine * (not storm)))[:, None]
    rgb *= s.light

    # --- the glass, and the knocks on it ---------------------------------------------
    glass = skin(d, 0.13 if storm else 0.20)
    glint = 0.65 + 0.35 * np.sin(5 * (p[:, 1] + p[:, 2]) - 1.6 * f.t)
    rgb *= (1 - glass)[:, None]
    glare = np.exp(-h.since / (0.5 * s.span)) * h.shine
    rgb += c["silver"] * (glass * glint * alive * (0.42 + 0.5 * glare + 0.35 * storm) * max(s.hero_light, s.light))[:, None]
    if h.note:
        a = f.cube.rng.uniform(-0.9, 0.9, 2)
        y = 2.2 * h.pitch - 1.1
        if st["flat"] > 0.5:
            where = [a[0], -0.35, a[1]]
        else:
            where = [st["place"] if scene < 0 else 0.0, y, a[1]]
        st["knocks"] = st["knocks"][-1:] + [[0.0, np.array(where, np.float32)]]
    for one in st["knocks"]:
        one[0] += beats
        if one[0] < 2.6:
            r = 0.55 + 0.85 * one[0]
            hoop = skin(np.sqrt(np.square(p - one[1]).sum(axis=1)) - r, 0.15) * beyond * float(np.exp(-one[0] / 1.1))
            rgb += c["knock"] * (hoop * (0.7 + 0.3 * storm) * alive * s.hero_light)[:, None]
