"""A chandelier ballroom at half past four in the morning.

COUPLES are pairs of dots, an ivory gown and a crimson tailcoat, that waltz round the edge of the
floor. Every stab of the hook swings them half a turn round each other, and a gown flares up the post
as it passes a corner. PARQUET: the floor is big hard squares, and each kick lights another few of
them, so the pattern steps under the dancers. The CHANDELIER is a level ring of candles that sways on
the four posts. DAWN: in a breakdown the candles gutter, one couple is left turning slowly, and cold
window light with a hard side leans across the room.

The drop: in the dark the chandelier falls and goes out. It hits on the beat, and each crash breaks the
room its own way: the whole floor goes ivory, a wall splits open in a wedge, two chandeliers cross, half
the room turns to ivory and crimson squares. The pieces drop out square by square while tiles are thrown
up the posts. Half way through the first chorus, and right from the second drop, the room itself rolls
over: the dance goes on across a wall, then on the ceiling, with the chandelier hanging sideways.
The later choruses bring in giants. A pleated GOWN as tall as the room whirls with every stab, then a
leaning crimson TAILCOAT cuts through it, gold where they cross, and squares climb the posts like stairs.
The breakdowns grow too: one window, then the couple's shadow on it, then a red window crossing the blue.
The intro is one couple, then the parquet, then the candles.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, inside

API = 1
SONG = {"title": "Ballroom", "artist": "Escapade, Walker & Royce & Ardalan", "bpm": 128, "seconds": 303}
SWATCHES = {"gown": "#fff0d8", "coat": "#ff0a35", "candle": "#ff9a1c", "oak": "#c23a00", "dawn": "#2f7dff"}
KNOBS = {"whirl": Knob(1.0, 0.2, 2.5), "parquet": Knob(1.0, 0, 1.4), "sway": Knob(1.0, 0, 2)}
PADS = {"fall": Pad("fire", "candle"), "dawn": Pad("hold", "dawn")}

HALF = 1.3
TILE = 0.53  # five squares to a side
# Which way is down: the floor, a wall, the ceiling, the wall across
ROOMS = (((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((0, 1, 0), (1, 0, 0), (0, 0, 1)),
         ((1, 0, 0), (0, -1, 0), (0, 0, 1)), ((0, 0, 1), (-1, 0, 0), (0, 1, 0)))


def setup(cube):
    rooms = []
    for way in ROOMS:
        p = (cube.xyz @ np.array(way, np.float32).T).astype(np.float32)
        i, j, k = np.clip((p.T + 2.5 * TILE) // TILE, 0, 4).astype(int)
        wide = np.abs(p[:, [0, 2]])
        low = np.flatnonzero(p[:, 1] < 0.5)  # as high as a gown can reach
        rooms.append({"p": p, "low": low, "near": p[low], "i": i, "j": j, "k": k, "floor": p[:, 1] < -1.12, "roof": p[:, 1] > 1.12,
                      # candles stand along the rim with dark between them
                      "wick": (np.abs((p[:, 0] + p[:, 2]) / 0.26 % 1 - 0.5) < 0.27) | (wide.min(axis=1) > 1.1),
                      "post": wide.min(axis=1) > 1.0, "corner": (p[:, 0] > 0) * 1 + (p[:, 2] > 0) * 2,
                      "hash": ((i * 7 + k * 13 + j * 5) % 11) / 11.0})
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "rooms": rooms,
            "walk": 0.0, "turn": 0.0, "owed": 0.0, "steps": 0, "kick": 0.0, "beats": 0,
            "sway": 0.0, "drop": 99.0, "flick": 1.0, "dawn": 0.0, "sun": 0.0, "crowd": 1.0, "height": 1.2, "flare": 0.0, "gown": 0.0, "tails": 0.0, "held": 0.0, "rise": 9.0}


def rim(u):
    """A point on the edge of the floor, u goes once round in 4."""
    u = np.asarray(u) % 4
    side, t = u.astype(int), (u % 1) * 2 - 1
    x = np.choose(side, (t, np.ones_like(t), -t, -np.ones_like(t)))
    z = np.choose(side, (-np.ones_like(t), t, np.ones_like(t), -t))
    return x * HALF, z * HALF


def add(rgb, much, colour):
    """Light only the few that are on, which is quicker than touching all of them."""
    on = np.flatnonzero(much > 0.004)
    rgb[on] += much[on, None] * colour


def paint(rgb, on, colour, much=1.0):
    """Cover what's there, so the edge stays hard and the colour stays clean."""
    on = np.flatnonzero(on)
    rgb[on] = rgb[on] * (1 - much) + colour * much


def crash(kind, r, since):
    """The chandelier lands. Two shapes, the ivory one and its answer."""
    p = r["p"]
    if kind == 0:  # the whole floor, and the first squares up two of the posts
        up = r["post"] & ~r["floor"] & (r["corner"] % 3 == 0)
        a, b = (r["j"] == 0) | up & (r["j"] == 2), up & (r["j"] == 1)
    elif kind == 1:  # split open: a wedge standing on the floor, opening as it goes
        open_ = p[:, 1] + 1.1 < np.abs(p[:, 0] + 0.35) * (0.7 + 0.4 * since)
        a, b = open_ & (p[:, 0] < -0.35), open_ & (p[:, 0] >= -0.35)
    elif kind == 2:  # two chandeliers through each other, ivory where they meet
        lean = 0.62 - 0.12 * since
        one = np.abs(p[:, 1] - lean * p[:, 0] - 0.45 * p[:, 2]) < 0.42
        two = np.abs(p[:, 1] + lean * p[:, 0] - 0.45 * p[:, 2]) < 0.42
        a, b = one, two & ~one
    else:  # half the room in squares, cut off on the slant
        half = p[:, 0] + 0.6 * p[:, 1] - 0.5 * p[:, 2] < 0.35
        odd = (r["i"] + r["j"] + r["k"]) % 2 == 0
        a, b = half & odd, half & ~odd
    left = r["hash"] >= (since - 1) / 3  # after a beat the squares drop out one lot at a time
    return a & left, b & left


def dancer(p, u, size, tall, y=-HALF):
    x, z = rim(u)
    d = np.sqrt((p[:, 0] - x) ** 2 + (p[:, 2] - z) ** 2 + ((p[:, 1] - y) * size / tall) ** 2)
    return np.clip(2.2 - 2.2 * d / size, 0, 1)


def render(f, rgb):
    st, h, c = f.state, f.state["hero"], f.colour
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    if f.freeze:
        beats = 0.0
    way = -1 if f.reverse else 1
    if f.discontinuity:
        st.update(drop=99.0, dawn=0.0, crowd=1.0, owed=0.0, kick=0.0, gown=0.0, tails=0.0, flare=0.0)

    def ease(name, to, over):
        st[name] += (to - st[name]) * (1 - np.exp(-f.dt / (over * s.span)))

    st["drop"] += beats
    st["rise"] += beats
    if s.drop or f.pad["fall"].pressed:
        st["drop"] = st["dawn"] = 0.0
    if s.ear.beat:
        st["kick"] = 1.0
        st["beats"] += 1
        if st["beats"] % 4 == 0:
            st["rise"] = 0.0
    else:
        st["kick"] *= np.exp(-beats / 0.55)
    st["flare"] *= np.exp(-beats / 0.45)
    if h.note:  # a half turn for each stab, and the skirts fly out
        st["flare"] = 1.0
        st["owed"] = min(st["owed"] + 0.5, 1.0)
    calm = s.calm > 6
    step = st["owed"] * (1 - np.exp(-beats / 0.22))
    st["owed"] -= step
    st["turn"] += way * f.knob["whirl"] * (step + beats * (0.06 if calm else 0.10))
    st["walk"] += way * beats * (0.05 if calm else 0.09 + 0.07 * s.storm)
    st["sway"] += way * beats / 8
    ease("dawn", float(calm or f.pad["dawn"].held), 0.3 if f.pad["dawn"].held else 3)
    ease("held", float(f.pad["dawn"].held), 0.25)
    ease("sun", f.energy, 2)
    storm, since, dawn, act = s.storm, st["drop"], st["dawn"], s.opened // 32
    raging = storm > 0.45 and not calm

    # --- the room rolls over from the second drop on
    turn = 0 if calm or not s.drops else s.scene % 4 if s.drops < 2 else (s.drops - 1 + s.scene) % 4
    r = st["rooms"][turn]
    p = r["p"]

    # --- the giants, from the second drop: a pleated gown the height of the room, then the tailcoat
    # that cuts through it. Each stab whirls them.
    late = raging and since > 4
    ease("gown", float(late and (s.drops == 2 and s.scene % 2 == 1 or s.drops > 2)), 0.6)
    ease("tails", float(late and s.drops > 2 and (s.drops + s.scene) % 2 == 0), 0.6)

    giant = st["gown"] > 0.5  # the rest of the room makes way for them

    # --- parquet: a different set of squares each kick
    base = st["beats"]
    if act >= 1 or s.drops or calm:
        i, k = r["i"], r["k"]
        sets = ((i + 2 * k + base) % 4 == 0, (i + k + base) % 2 == 0, (i * k + i + k + base) % 3 == 0)[
            (s.scene + s.drops) % 3 if raging and not giant else 0]
        lit = (r["floor"] & sets) * (0.12 + 0.88 * st["kick"]) * (1 - dawn) * f.knob["parquet"]
        add(rgb, (lit * (0.65 + 0.35 * storm)), c["oak"])
        if raging and s.scene % 2 and not giant:  # the ballroom's mirror: the other squares answer from above
            other = r["roof"] & ~sets
            add(rgb, (other * 0.5 * st["kick"]), c["coat"])

        if raging and s.drops > 1 and since > 4:  # the stairs: a square on each post climbs with the kick
            step_up = r["post"] & ~r["floor"] & (r["j"] == (base + r["corner"] * (1 + s.drops % 2)) % 5)
            paint(rgb, step_up, c["candle"], 0.35 + 0.55 * st["kick"])

    else:  # only one square at first, moving on round the rim with each kick
        x, z = rim(base * 0.8 + 0.1)
        one = r["floor"] & (r["i"] == int((x + 2.5 * TILE) // TILE)) & (r["k"] == int((z + 2.5 * TILE) // TILE))
        add(rgb, (one * st["kick"]), c["oak"])

    # --- the squares thrown up the posts, landing again after eight beats
    if since < 8:
        up = 2.75 * np.sin(np.pi * np.clip(since / 8, 0, 1)) ** 0.6 * (0.45 + 0.55 * r["hash"])
        high = (p[:, 1] + HALF - up * 0.9) / TILE
        tile = (np.abs(high) < 0.42 + 0.35 * (r["hash"] > 0.5)) & ~r["floor"]
        add(rgb, (tile * (1.0 - 0.06 * since)), (c["candle"] * 0.9 + c["oak"] * 0.1))
    if since < 4:
        ivory, answer = crash(max(s.drops - 1, 0) % 4, r, since)
        paint(rgb, answer, c["coat"] if s.drops % 2 == 0 else c["candle"])
        paint(rgb, ivory, c["gown"])

    # --- the partners: two whole posts across the room from each other, one ivory, one crimson. Every four
    # beats they change places by a corner: the gown rises from the floor, the coat comes down from the roof
    if raging and since > 3 and s.togo > 24:  # and they leave the floor before the next drop
        lead = st["beats"] // 4 % 4
        reach = min(1.0, st["rise"] / 0.75) * 2 * HALF
        rises = r["post"] & (r["corner"] == (0, 1, 3, 2)[lead]) & (p[:, 1] + HALF < reach + 0.05)
        falls = r["post"] & (r["corner"] == (3, 2, 0, 1)[lead]) & (HALF - p[:, 1] < reach + 0.05)
        much = 0.75 + 0.25 * st["kick"]
        paint(rgb, rises, c["candle"] * much if giant else c["gown"] * much)
        paint(rgb, falls, c["coat"] * much)
    elif not calm and not s.drops:  # in the intro, one tall candle on whichever corner the couple is nearest
        tall_one = r["post"] & (r["corner"] == (0, 1, 3, 2)[int(np.round(st["walk"])) % 4])
        add(rgb, (tall_one & (p[:, 1] < 0.35)) * (0.6 + 0.2 * st["flare"]) * min(1.0, 4 * st["sun"] + 0.15), c["candle"])

    if st["gown"] > 0.03:
        gx, gz = 1.05 * np.cos(st["walk"] * 1.2), 1.05 * np.sin(st["walk"] * 1.2)
        dx, dz = p[:, 0] - gx, p[:, 2] - gz
        reach = (0.25 + 0.36 * (HALF - p[:, 1]) + 0.35 * st["flare"]) * st["gown"]
        pleat = (np.arctan2(dz, dx) / np.pi * 4 + p[:, 1] * 0.9 - st["turn"]) % 1 < 0.55
        gown = (np.hypot(dx, dz) < reach) & pleat
        a = np.pi * st["turn"]
        tails = np.abs(p[:, 0] * np.cos(a) + p[:, 2] * np.sin(a) + 0.45 * p[:, 1]) < 0.24 * st["tails"]
        paint(rgb, tails, c["coat"], 0.9)
        paint(rgb, gown & ~tails, c["gown"], 0.6 + 0.4 * st["flare"])
        paint(rgb, gown & tails, c["candle"])

    # --- dawn through a tall window: two panes, leaning, with a hard bar between
    if dawn > 0.03:
        q = p[:, 0] + 0.55 * p[:, 1] - 1.5 * np.sin(st["sway"] * 0.8)
        pane = inside(np.abs(np.abs(q) - 0.27) - 0.19, 0.02) * (p[:, 2] < 1.15)
        much = max(dawn * 0.5 * min(1.0, 2.5 * st["sun"]), st["held"])  # the pad throws it wide open
        rgb *= 1 - 0.7 * st["held"]  # the room dims for the window while the pad is down
        if s.drops == 1:  # the couple go by outside, as a shadow
            pane = pane * (np.abs(p[:, 1] - 1.6 * np.sin(st["walk"] * 4)) > 0.3)
        if s.drops >= 2 or st["held"] > 0.1:  # a red window from the other side, ivory where the two cross
            q = p[:, 2] - 0.6 * p[:, 1] + 1.5 * np.sin(st["sway"] * 0.8 + 1)
            red = np.abs(q) < 0.2
            both = red & (pane > 0.5)
            add(rgb, (red & ~both) * much, c["coat"])
            add(rgb, both * min(1.0, 1.8 * much), c["gown"])
            pane = pane * ~both
        add(rgb, pane * much, c["dawn"])
    rgb *= 1.0 if since < 4 else max(s.light, st["held"])

    # --- the chandelier, a ring of candles that keeps its level as it swings
    falling = s.togo < 2 and s.calm > 4 and since > 4
    if falling:
        st["height"] = 1.22 - 2.5 * np.clip((2 - s.togo) / 1.5, 0, 1) ** 2
    elif since < 2:
        st["height"] = -1.28
    else:
        goal = 1.22 if calm or not raging else 0.35 + 0.55 * np.sin(st["sway"] * np.pi / 2)
        ease("height", goal, 2.5)
    if (act >= 2 or s.drops or calm or falling) and not giant:
        tilt = f.knob["sway"] * (0.42 if raging else 0.0 if falling else 0.12)
        a = st["sway"] * 2 * np.pi
        plane = p[:, 1] - st["height"] - tilt * (p[:, 0] * np.cos(a) + p[:, 2] * np.sin(a)) / HALF
        ring = inside(np.abs(plane) - (0.1 if not falling else 0.07), 0.03) * r["wick"]
        # crystal strings under it. It goes out just before it lands
        tail = 0.45 * np.clip(1 + plane / 0.55, 0, 1) * (plane < 0) * (plane / 0.13 % 1 > 0.5) * raging
        gutter = 1 - dawn * (0.45 + 0.4 * (np.sin(st["sway"] * 40 + 9 * r["hash"]) > 0))
        gain = float(s.togo > 0.5) if falling else 0.0 if since < 2 else s.hero_light * (0.5 + 0.35 * storm) * gutter * min(1.0, 4 * st["sun"] + 0.15)
        add(rgb, (np.maximum(ring, tail) * gain), c["candle"])

    # --- the couples, last and brightest
    couples = 1 if calm or giant or not s.drops and act < 1 else 2 if not raging else 3 + (s.scene % 2)
    ease("crowd", float(couples), 1.5)
    glow = s.hero_light * (0.75 + 0.35 * max(h.level, st["kick"] * 0.5))
    tall = 0.35 + 0.6 * storm + 0.5 * dawn + 0.75 * st["flare"] * (1 - 0.5 * dawn)
    low, near = r["low"], r["near"]
    view = rgb[low]
    for n in range(4):
        here = float(np.clip(st["crowd"] - n, 0, 1))
        if here < 0.05:
            continue
        u = st["walk"] + 4 * n / max(couples, 1)
        a = np.pi * 2 * st["turn"] + 1.3 * n
        apart = 0.23 * np.cos(a)
        for side, name in ((1, "coat"), (-1, "gown")):
            front = 0.5 + 0.5 * side * np.sin(a)  # whoever is nearer is bigger, and hides the other
            m = dancer(near, u + side * apart, 0.30 + 0.14 * front, tall * (1.0 if side < 0 else 0.6))
            m *= here * glow * (0.55 + 0.45 * front)
            on = np.flatnonzero(m > 0.004)
            m = m[on, None]
            view[on] = view[on] * (1 - np.minimum(m, 1)) + m * c[name]
    rgb[low] = view
