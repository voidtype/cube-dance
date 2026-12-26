"""A square dance. Four couples stand one to a side of the floor, gingham blue with a cranberry
partner each, and one partner wears straw yellow so you can follow her round. A cream stub at one
corner after another counts the four beats. They bow to the corner, stamp, pass right shoulders,
swing, and promenade home. The caller is the singer: a bright bar on the top rail over the couple
being called, which jumps along with every word. In the breakdown one couple walks slowly on alone.
The drop calls faster than feet can follow: a star of arms, blue across cranberry, wheels through
the middle of the cube while all eight change sides, and every partner ends up new. After it come
arches to run under, and a gingham cloth shaken through the frame.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Four to the Floor - Thin White Duke Mix; Short Version", "artist": "Starsailor",
        "bpm": 123, "seconds": 280}
SWATCHES = {"gingham": "#1746ff", "cranberry": "#e00038", "straw": "#ffc21f", "cream": "#ffe6c0"}
SIDES = np.arange(4)


def setup(cube):
    at = Place(cube)
    ends = np.abs(at.x) > np.abs(at.z)
    # Once round the square: 0 to 4, a whole number at each corner
    lap = np.where(ends, np.where(at.x > 0, 1 + (1 - at.z) / 2, 3 + (at.z + 1) / 2),
                   np.where(at.z > 0, (at.x + 1) / 2, 2 + (1 - at.x) / 2)) % 4
    upright = at.post | at.corner
    low = np.flatnonzero((at.up < 0.09) | upright & (at.up < 0.40))
    return {
        "hero": Hero("voice", 450, 1300), "score": Score(), "at": at, "lap": lap.astype(np.float32),
        "low": low, "low_lap": lap[low].astype(np.float32)[:, None],
        "tall": upright[low], "low_up": at.up[low].astype(np.float32),
        "roof": np.flatnonzero(at.up > 0.91), "upright": upright, "angle": at.around.astype(np.float32),
        "corner_of": np.round(lap).astype(int) % 4, "xyz": cube.xyz.astype(np.float32),
        "check": ((np.floor(at.up * 9) + np.floor(lap * 9)) % 2).astype(np.float32),
        "clock": 0.0, "blue": 0.0, "red": 0.0, "place": np.zeros(8), "fresh": True,
        "wheel": 0.0, "call": 0, "word": 0.0, "size": np.ones(8),
    }


def stepping(u):
    """A walk that lands a foot on every beat."""
    n = np.floor(u)
    return n + (u - n) ** 2 * (3 - 2 * (u - n))


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(clock=0.0, blue=0.0, red=0.0, wheel=0.0, word=0.0, fresh=True)
    st["clock"] += beats
    if ear.beat:
        st["clock"] += 0.5 * (round(st["clock"]) - st["clock"])
    if s.drop:
        st["clock"], st["wheel"] = 0.0, 0.0
    clock = st["clock"]
    raging = s.storm > 0.45
    second = s.drops >= 2
    scene = ((3, 2, 0, 1) if second else (0, 1, 2, 3))[int(s.scene) % 4] if raging else -1
    alone = np.clip((s.calm - 2) / 5, 0, 1) * (1 - s.storm)

    # --- the figures ----------------------------------------------------------------
    figure = int(clock // 16) % 4
    chain = raging and scene in (0, 3) or not raging and figure == 1 and alone < 0.5
    parade = raging and scene == 1 or not raging and figure == 3 and alone < 0.5
    pace = 0.5 if raging else 0.25  # sides a beat
    if chain:
        st["blue"] -= pace * beats
        st["red"] += pace * 1.25 * beats if raging else pace * beats  # a side further: a new partner
    elif parade:
        st["blue"] += pace * beats
        st["red"] += pace * beats
    else:  # home, wherever that is by now
        for who in ("blue", "red"):
            st[who] += (round(st[who]) - st[who]) * (1 - np.exp(-beats / 0.7))
    apart = 0.17
    if not raging and figure == 0 and clock % 8 < 4:  # out to the corner, bow, and back
        apart += 0.24 * np.sin(np.pi * stepping(clock % 4) / 4)
    if scene == 2 or not raging and figure == 2:  # swing your partner
        apart *= np.cos(np.pi * stepping(clock) / 2)
    walk = lambda x: stepping(x * 4) / 4 if not raging else x
    goal = np.concatenate((SIDES + 0.5 - apart + walk(st["blue"]), SIDES + 0.5 + apart + walk(st["red"])))
    if alone > 0.01:  # the yellow one and her partner take a slow turn by themselves
        goal[[0, 4]] += alone * (clock / 8 % 4)
    off = (goal - st["place"] + 2) % 4 - 2
    st["place"] = goal % 4 if st["fresh"] else (st["place"] + off * (1 - np.exp(-beats / 0.12))) % 4
    st["fresh"] = False

    # --- the drop's own shapes ----------------------------------------------------------
    st["wheel"] += beats * (1 if not second else -1)
    spin = 2 * stepping(st["wheel"] / 2)  # the arms rest a moment on the posts, then whip round
    if scene in (0, 3):  # a star of four arms, turning a quarter every two beats
        if scene == 3:  # by the left, and tipped over
            p = turned(st["xyz"], pitch=0.55 * np.sin(clock * np.pi / 16), roll=0.4)
            angle, turn = np.arctan2(p[:, 2], p[:, 0]) / (2 * np.pi), -spin / 8
            hub = np.hypot(p[:, 0], p[:, 2])
        else:
            angle, turn, hub = st["angle"], spin / 8, np.hypot(st["xyz"][:, 0], st["xyz"][:, 2])
        arm = (angle - 0.125 - turn) * 4
        near = arm - np.round(arm)
        reach = g.up < 0.25 + 2.5 * s.since  # they spring up from the floor
        lit = (np.abs(near) * hub * np.pi / 2 < 0.17) & reach
        trail = (near * np.sign(turn or 1) < 0) & (np.abs(near) < 0.20) & reach & (st["check"] > 0)
        light = np.maximum(lit, 0.22 * trail)
        red = np.round(arm).astype(int) % 2 == 1
        rgb += (light * red)[:, None] * c["cranberry"]
        rgb += (light * ~red)[:, None] * c["gingham"]
    elif scene == 1:  # two couples make arches, the others run under
        pair = int(clock // 4) % 2
        lift = min(1.0, (clock % 4) / 0.5)
        arch = st["upright"] & (st["corner_of"] % 2 == pair) & (g.up < lift) & (st["check"] > 0)
        span = (g.up > 0.91) & ~st["upright"] & (np.abs(st["lap"] % 1 - 0.5) > 0.5 - 0.42 * lift)
        span &= np.floor(st["lap"]).astype(int) % 2 == pair
        rgb += (arch * 0.95)[:, None] * c["gingham"]
        rgb += (span * 0.8)[:, None] * c["cranberry"]
    elif scene == 2:  # the tablecloth, shaken out through the frame
        p = turned(st["xyz"], yaw=clock * np.pi / 16, pitch=np.pi / 4)
        flap = p[:, 1] - 1.5 * np.sin(clock * np.pi / 8) - 0.16 * np.sin(2.4 * p[:, 0] + clock * np.pi / 2)
        cloth = np.abs(flap) < 0.34
        across = (np.floor(p[:, 0] * 3.4) + np.floor(p[:, 2] * 3.4)) % 2 > 0
        rgb += (cloth & across)[:, None] * c["gingham"]
        rgb += (cloth & ~across & (np.abs(flap) < 0.17))[:, None] * c["cranberry"]

    # --- counting four: a stub of light at each corner in turn --------------------------
    count = int(np.floor(clock + 0.02)) % 4
    stamp = ear.thump * (1 if s.drive > 0.4 else 0.4)
    stub = st["upright"] & (g.up < 0.12 + 0.14 * stamp) & (st["corner_of"] == count)
    rgb += (stub * stamp * 0.9)[:, None] * c["cream"]

    # --- the dancers ----------------------------------------------------------------------
    low = st["low"]
    gap = np.abs((st["low_lap"] - st["place"].astype(np.float32)[None] + 2) % 4 - 2)
    wide = 0.095 + 0.035 * stamp
    tall = 0.20 + 0.14 * stamp
    body = np.where(st["tall"][:, None], (gap < 0.13) & (st["low_up"] < tall)[:, None], gap < wide)
    glow = np.full(8, (0.75 + 0.25 * stamp) * min(1.0, 0.35 + 3 * f.energy))
    others = np.ones(8, bool)
    others[[0, 4]] = False
    glow[others] *= 1 - 0.85 * alone
    body = body * glow.astype(np.float32)
    dress = np.zeros((len(low), 3), np.float32)
    dress += body[:, :4].max(axis=1)[:, None] * c["gingham"]
    dress += body[:, 5:].max(axis=1)[:, None] * c["cranberry"]
    dress = np.where(body[:, 4:5] > 0, body[:, 4:5] * c["straw"], dress)
    there = dress.max(axis=1) > 0.05
    rgb[low[there]] = dress[there]
    rgb *= s.light

    # --- the caller, up on the top rail over whoever is called ----------------------------
    if h.note:
        st["word"] = 1.0
        st["call"] = (st["call"] + 1) % 16  # four words to a side, then the next couple
    st["word"] *= np.exp(-beats / 1.2)
    side, word = divmod(st["call"], 4)
    roof = st["roof"]
    spot = side + 0.2 + 0.2 * word
    from_spot = np.abs((st["lap"][roof] - spot + 2) % 4 - 2)
    voice = max(st["word"], h.level * h.shine)
    bar = (from_spot < 0.05 + 0.10 * voice) * min(1.0, 1.15 * voice) * s.hero_light
    rgb[roof] = np.maximum(rgb[roof] * (1 - 0.6 * h.shine), bar[:, None] * c["cream"])
