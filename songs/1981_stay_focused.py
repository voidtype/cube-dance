"""An archer's sight. The front of the cube is the target: nested squares, going away to a smaller one at the
back. A magenta sight, four marks where its cross hairs meet the frame, wanders over it, and each breath
makes the drift smaller while the string is drawn back along the sides, further, further.

The drop is the loose. A white shaft crosses the cube and the target rings, square inside square. From then on
every kick is an arrow: down the sides, then down the posts, then in from both ends, then round the
target. The snare throws the sight somewhere new and the growling bass stands in waves along the bowstrings, the front posts.
"""
import numpy as np

from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Stay Focused", "artist": "Feed Me", "bpm": 125.0, "seconds": 290}
SWATCHES = {"pin": "#ff1480", "shaft": "#ffffff", "ink": "#4310ff", "ice": "#9fd8ff"}


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    ax, ay = np.abs(x), np.abs(y)
    front = z > 0.74
    sides = (ax > 0.74) & (ay > 0.74)
    posts, ends = front & (ax > 0.74), front & (ay > 0.74)
    out = np.full(cube.n, 9.0)
    flights = [np.where(sides, (1 + z) / 2, out),            # from the back to the front
               np.where(ax > 0.74, (1 - y) / 2, out),        # down the posts
               np.where(ay > 0.74, 1 - ax, out),             # in from both ends
               np.where(front, (np.arctan2(y, x) / TAU * 2) % 1.0, out)]  # two, round the target
    return {
        "hero": Hero("bass", 60, 400), "score": Score(), "at": at, "front": front, "sides": sides, "posts": posts, "ends": ends,
        "flights": [q.astype(np.float32) for q in flights], "square": np.maximum(ax, ay),
        "depth": ((1 - z) / 2).astype(np.float32),
        "rings": (np.abs((1 - z) * 1.5 - np.round((1 - z) * 1.5)) < 0.13) & (np.maximum(ax, ay) < 0.86),
        "aim": np.zeros(2), "to": np.zeros(2), "still": 0.0, "draw": 0.0, "clock": 0.0, "arrow": 9.0, "count": 0, "snare": 0.0,
        "breath": 9.0, "loose": 0.0, "usual": 0.0, "age": 999.0, "loosed": False, "most": 1e-4, "turns": 0, "wave": 0.0,
    }


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(loosed=False, usual=0.0, age=999.0, still=0.0, loose=0.0)
    alive = min(1.0, 3 * f.energy)
    st["clock"] += beats
    # There's no deck to say where a chorus is, so hear the weight of the song step up and fall away
    loud = ear._loud
    st["most"] = max(loud, st["most"] * np.exp(-f.dt / 300), 1e-4)
    st["usual"] += (loud - st["usual"]) * (1 - np.exp(-beats / (3 if st["usual"] < 0.3 * loud else 14)))
    power = loud / st["most"]
    st["age"] += beats
    if not st["loosed"] and ear.beat and power > 0.6 and (st["clock"] > 72 and loud > 1.35 * st["usual"] or s.drive > 0.8 and st["clock"] > 190 and power > 0.8):
        st["count"], st["arrow"] = 0, 0.0
        st["loosed"], st["age"], st["turns"] = True, 0.0, st["turns"] + 1
    elif st["loosed"] and power < 0.5 and st["age"] > 8:
        st["loosed"] = False
    go = float(st["loosed"])
    st["loose"] += (go - st["loose"]) * (1 - np.exp(-beats / (0.10 if go > st["loose"] else 1.5)))
    loose, hold = st["loose"], 1 - st["loose"]
    ring = np.exp(-st["age"] / 3)
    front = st["front"]

    # --- the target, dim, and breathing: one square after another from the back to the front ---------------------
    if ear.beat:
        st["breath"] = 0.0
    st["breath"] += beats
    rgb += c["ink"] * (st["rings"] * (0.26 + 0.14 * ear.rumble) * alive)[:, None]
    if hold > 0.02:
        swell = np.clip(1.3 - np.abs(st["depth"] - 1 + 1.25 * st["breath"]) * 7, 0, 1) * (st["square"] < 0.86)
        rgb += c["ink"] * (swell * hold * alive * (0.35 + 0.65 * s.drive))[:, None]
        # the string, drawn back along the sides a little further with each breath
        st["draw"] = min(1.0, st["draw"] + beats / 72) * (1 - loose)
        drawn = st["sides"] * (st["depth"] < st["draw"])
        rgb += c["ice"] * (drawn * 0.16 * hold * alive)[:, None]
        nock = np.clip(1.4 - np.abs(st["depth"] - st["draw"]) * 10, 0, 1) * st["sides"]
        rgb += c["ice"] * (nock * 0.75 * hold * alive)[:, None]

    # --- arrows ---------------------------------------------------------------------------------------------------------
    st["arrow"] += beats
    if ear.beat:
        st["arrow"] = 0.0
        st["count"] += 1
    if loose > 0.02:
        kind = int(st["count"] // 32 % 4)
        q, head = st["flights"][kind], 2.6 * st["arrow"]
        behind = head - q
        fly = (behind > 0) * np.clip(1 - behind / 0.75, 0, 1) * (q < 2)
        rgb += c["shaft"] * (np.square(fly) * loose * alive)[:, None]
        # it hits, and the target rings: the inner square, then the outer
        since = st["arrow"] - 0.30
        if since > 0:
            wide = 0.72 + 0.55 * since
            hit = front * (np.clip(1.4 - np.abs(st["square"] - wide) * 9, 0, 1) + 0.07) * np.exp(-since / 0.5)
            rgb += c["pin"] * (hit * loose * alive)[:, None]
        # the moment it's loosed, squares ring all the way back through the cube
        if ring > 0.03:
            wave = np.cos(TAU * (st["depth"] * 2 - st["age"])) > 0.2
            rgb += c["pin"] * (wave * ring * 0.65)[:, None]

    # --- the bass, standing in waves on the bowstrings ------------------------------------------------------------------------
    st["wave"] += beats * (0.5 + h.pitch)
    if h.level > 0.05:
        many = 2 + np.round(5 * h.pitch)
        hum = np.square(np.sin(many * np.pi * (g.y + 1) / 2 + TAU * st["wave"] / 2))
        rgb += c["ink"] * (st["posts"] * (np.abs(g.y) < 0.8) * (hum > 0.45) * hum * h.level * loose * alive)[:, None]
        if h.shine > 0.02:
            rgb += c["pin"] * (st["posts"] * (hum > 0.6) * h.shine * h.level * loose * 0.6 * s.hero_light)[:, None]
    rgb *= 0.15 + 0.85 * s.light

    # --- the sight, always on top --------------------------------------------------------------------------------------------------
    st["snare"] = 1.0 if ear.snap else st["snare"] * np.exp(-beats / 0.5)
    st["still"] = st["still"] + beats if loose < 0.5 else 0.0
    if loose > 0.5:
        if ear.snap:
            st["to"] = f.cube.rng.uniform(-0.62, 0.62, 2)
        quick = 0.12
    else:  # wandering, and less with each breath
        drift = 0.62 * np.exp(-st["still"] / 40)
        w = TAU * st["clock"]
        st["to"] = drift * np.array([np.sin(w / 11) + 0.3 * np.sin(w / 4.3), np.cos(w / 7.7) + 0.3 * np.sin(w / 5.1)])
        quick = 0.8
    st["aim"] += (st["to"] - st["aim"]) * (1 - np.exp(-beats / quick))
    fat = 0.16 + 0.06 * st["snare"] * loose
    marks = st["ends"] * np.clip((fat - np.abs(g.x - st["aim"][0])) * 20, 0, 1)
    marks = np.maximum(marks, st["posts"] * np.clip((fat - np.abs(g.y - st["aim"][1])) * 20, 0, 1))
    rgb *= (1 - 0.8 * marks)[:, None]
    rgb += (c["pin"] + (c["shaft"] - c["pin"]) * 0.6 * st["snare"] * loose) * (marks * alive * s.hero_light * 1.1)[:, None]
