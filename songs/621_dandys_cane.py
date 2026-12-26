"""A dandy's cane out on the town. An ivory stick with a gold tip struts end over end along the bottom of
the cube; every tap of the bass puts it down somewhere new and knocks one plum tile out of the dance
floor, leaving a black hole with a gold rim. In the breakdowns it stands on its end on one post and
twirls slowly while the tiles grow back. The drop throws it: it flies up and spins flat round the top,
gold at one end and ivory at the other. The second drop has a partner in rose spinning against it,
and sixteen bars into the first the cane is juggled from floor to roof.
While the drums play the house is full: every kick runs over the dance floor from the middle of the front, tile by
tile, with the footlights in the roof answering; a chorus line of canes snaps from upright on the posts to flat along
the roof on every clap; and velvet curtains drop down the posts as far as the bass is deep."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU
from cube_dance.program import Knob

API = 1
SONG = {"title": "La Funky", "artist": "Destructo/Oliver", "bpm": 125, "seconds": 279}
SWATCHES = {"gold": "#ff9206", "ivory": "#ffe9c4", "plum": "#8a0a5c", "rose": "#ff2f6a"}
KNOBS = {"floor": Knob(1.0, 0, 2), "spin": Knob(1.0, 0.3, 2)}
LONG = 0.62  # the cane, in edges


def ring(x, z):
    """How far round a level square a place is, 0 to 4, a whole number at each post."""
    return np.where((z >= np.abs(x)), (x + 1) / 2,
                    np.where(x >= np.abs(z), 1 + (1 - z) / 2,
                             np.where(-z >= np.abs(x), 2 + (1 - x) / 2, 3 + (z + 1) / 2))) % 4


def setup(cube):
    g = Place(cube)
    way = ring(g.x, g.z)
    q = np.abs(np.stack((g.x, g.y, g.z), 1))
    thin = g.corner | (np.abs(q - 0.95) < 0.02).any(axis=1)  # half the strips, one on every side of a truss
    along = np.minimum(np.abs(g.x), np.abs(g.z))
    # Tiles out from the middle of the front, both ways round to the back: 0 to 7
    steps = np.floor(np.minimum((way - 0.5) % 4, (0.5 - way) % 4) * 4)
    line = [np.where(g.post & thin, g.y, 9.0), np.where((g.y > 0.7) & thin, np.where(np.abs(g.z) > 0.7, g.x, g.z), 9.0)]
    pleat = (np.sin(g.around * 2 * TAU * 11) + 0.9 * np.sign(np.sin(40 * g.lane))) > 0.5
    return {"steps": steps.astype(np.float32), "line": [v.astype(np.float32) for v in line], "pleat": pleat & (g.post | (g.y > 0.7) & ~g.corner & (along < 0.75)),
            "hang": np.where(g.post, 1.0 - g.y, 0.25 + 0.9 * along).astype(np.float32), "floors": g.y < -0.7, "roof": g.y > 0.7,
            "kicks": [], "snapped": 9.0, "flat": 0, "bass": 0.0, "full": 0.0,
            "hero": Hero("bass"), "score": Score(), "at": g, "way": way.astype(np.float32),
            "tile": (way * 4).astype(int) % 16, "seam": np.abs((way * 4) % 1 - 0.5) > 0.42,
            "low": (g.y < -0.7) & thin, "top": (g.y > 0.7) & thin,
            "foot": 0.0, "from": 0.0, "stride": 1.0, "gone": np.full(16, 99.0), "flip": 1,
            "angle": 0.0, "throw": 99.0, "hit": 0.0, "tap": 9.0, "post": 0, "steps": 0, "pose": 0.0}


def render(f, rgb):
    st, c, g, k = f.state, f.colour, f.state["at"], f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span

    def add(tone, much):
        lit = np.flatnonzero(much > 0.004)
        rgb[lit] += (tone * much[lit][:, None]).astype(np.float32)

    alive = min(1.0, 4 * f.energy)
    gold, ivory, plum, rose = c["gold"], c["ivory"], c["plum"], c["rose"]
    way, low, top = st["way"], st["low"], st["top"]
    if f.discontinuity:
        st["gone"][:], st["throw"] = 99, 99.0
        st["kicks"] = []
    if s.drop:
        st["throw"] = 0.0
    st["throw"] += step
    st["tap"] += step
    st["gone"] += step
    st["hit"] = 1.0 if ear.beat else st["hit"] * np.exp(-step / 0.3)
    st["pose"] += (float(s.drive < 0.5) - st["pose"]) * (1 - np.exp(-step / 1.0))
    posing = st["pose"] > 0.5
    up = s.storm > 0.6 and s.drops > 0 and not posing
    act = (s.scene + s.drops - 1) % 3 if s.drops else 0

    # --- the tap: on the bass, no more than twice a beat
    tapped = (h.note or ear.beat) and st["tap"] > 0.45
    if tapped:
        st["tap"], st["from"] = 0.0, st["foot"]
        st["steps"] += 1
        st["flip"] = -st["flip"]
        st["foot"] = (st["foot"] + LONG) % 4
        st["stride"] = 0.0
        hole = int(st["foot"] * 4) % 16 if not up else (st["steps"] * 7) % 16
        st["gone"][hole] = 0.0
        if posing and st["steps"] % 4 == 0:
            st["post"] = (st["post"] + 1) % 4
    st["stride"] = min(1.0, st["stride"] + step / 0.35)

    # --- the dance floor: plum tiles, holes punched out of it
    gone = st["gone"][st["tile"]]
    back = np.clip((gone - 5) / 1.5, 0, 1)
    check = (st["tile"] + (ear.beats % 2)) % 2
    floor = low * ~st["seam"] * back * (0.30 + 0.30 * check * st["hit"]) * k["floor"] * (0.5 if posing else 1)
    add(plum, floor * alive * 1.3)
    rim = low * st["seam"] * np.exp(-gone / 0.8) * (gone < 5)
    add(gold, rim * 0.9)
    if up and act != 1:
        # wainscot: short plum blocks climb the posts, one side stepping against the other
        block = ((g.y * 3 + ear.beats * np.where(g.quarter % 2, 1, -1) * 0.5) % 2 < 0.55) & g.post & (np.abs(g.y) < 0.8)
        add(plum, block * (0.35 + 0.5 * st["hit"]))
    # --- a full house, as strong as the drums
    goal = float(s.drive) * (1.0 if up else 0.40 + 0.20 * min(1.0, s.opened / 48))
    st["full"] += (goal - st["full"]) * (1 - np.exp(-step / (0.1 if s.drop else 1.0)))
    go = float(st["full"]) * alive
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-f.dt / (0.03 if ear.rumble > st["bass"] else 0.15)))
    st["kicks"] = [v + step for v in st["kicks"] if v < 2.0]
    st["snapped"] += step
    if go > 0.08:
        if ear.kick and (not st["kicks"] or st["kicks"][-1] > 0.6):
            st["kicks"].append(0.0)
        if ear.snap and st["snapped"] > 0.7:
            st["snapped"], st["flat"] = 0.0, 1 - st["flat"]
        # curtains: velvet pleats, as long as the bass is deep
        hem = (0.10 + 1.25 * st["bass"]) * min(1.0, 0.35 + go) - st["hang"]
        cloth = st["pleat"] & (hem > 0)
        rgb[cloth] += plum * (0.55 + 0.35 * st["bass"])
        rgb[cloth & (hem < 0.07)] += gold * 0.5
        # the kick, tile by tile
        for v in st["kicks"]:
            late = v / 0.17 - st["steps"]
            on = (late > 0) * np.clip(1 - late / (1.6 + 1.6 * go), 0, 1) * ~st["seam"]
            add(rose, on * st["floors"] * 0.9 * min(1.0, 1.4 * go))
            if go > 0.5:
                add(gold, on * st["roof"] * ((st["steps"] + st["flat"]) % 2 == 0) * 0.55 * go)
        # the chorus line: every clap throws them from upright to flat and back
        at = st["line"][st["flat"]]
        long = 0.15 + 0.48 * (1 - np.exp(-st["snapped"] / 0.10))
        stick = (np.abs(at) < long) * (0.40 + 0.45 * np.exp(-st["snapped"] / 0.6)) * min(1.0, 1.4 * go)
        tip = (at > long - 0.17) & (at < long)
        seen = np.flatnonzero(stick > 0.02)
        rgb[seen] = np.where(tip[seen, None], gold, 0.8 * ivory) * stick[seen, None]
    rgb *= s.light

    # --- the cane
    glow = (0.85 + 0.45 * h.level) * s.hero_light * alive
    if posing:
        # on its end on one post, turning: the gold winds down it like a barber's pole
        here = g.quarter == st["post"]
        st["angle"] += step * 0.25 * k["spin"]
        stick = here & g.post & (g.y > -0.95) & (g.y < 0.55)
        twist = (g.y * 1.6 + st["angle"] * 2) % 1.0 < 0.28
        rgb += ivory * (stick * ~twist * 0.55 * glow)[:, None] + gold * (stick * twist * min(1.0, glow))[:, None]
        knob = here & (g.y > 0.38) & (g.y < 0.62)
        add(gold, knob * min(1.0, 0.5 + 0.5 * h.level))
    elif not up:
        # strutting end over end. While one end swings over, the stick is up the nearest post
        e = st["stride"]
        a = st["from"] + (st["foot"] - st["from"]) % 4 * e
        gap = (way - a) % 4
        stick = low & (gap < LONG)
        tip = low & ((gap if st["flip"] > 0 else LONG - gap) % 4 < 0.15) & (gap < LONG + 0.02)
        rgb[stick] *= 0.0
        rgb += ivory * (stick * ~tip * 0.9 * glow)[:, None] + gold * (tip * np.minimum(1.0, glow))[:, None]
        corner = int(round(a + LONG / 2)) % 4
        off = np.abs((way - corner + 2) % 4 - 2)
        lift = np.sin(np.pi * e) * 1.5 - 0.9
        add(gold, (off < 0.12) * ~low * (np.abs(g.y - lift) < 0.16) * (e < 1) * glow)
    else:
        fly = min(1.0, st["throw"] / 1.0)
        turn = (0.5 if act else 0.375) * k["spin"] * (1 + 1.4 * np.exp(-st["throw"] / 4))
        st["angle"] = (st["angle"] + step * turn * 2) % 4
        if act == 2:  # juggled: a throw every four beats
            y = 1.75 * np.abs(np.sin(np.pi * (st["throw"] % 8) / 8)) ** 0.7 - 0.9
            y = y if st["throw"] > 1 else -1 + 2 * fly
        else:
            y = -1 + 2 * fly
        level = np.abs(g.y - y) < 0.12 if y < 0.7 else top
        for a, tone, tail, on in ((st["angle"], gold, ivory, True), (-st["angle"] * 1.0 + 1, rose, plum * 1.4, act == 1 or s.drops > 1)):
            if not on:
                continue
            side = level if tone is gold else (low if act != 2 else (np.abs(g.y + y) < 0.12 if y < 0.7 else low))
            one = np.abs((way - a + 2) % 4 - 2)
            two = np.abs((way - a) % 4 - 2)
            rgb[side & (one < 0.42)] *= 0.0
            add(tone, side * (one < 0.30) * min(1.05, 1.1 * glow))
            add(tail, side * (two < 0.42) * 0.85 * glow)
            # whirl: a thin blur left behind each end
            blur = np.clip(1 - ((a - way) % 2) / 0.9, 0, 1) ** 2 * side
            add(tone, blur * 0.22)
        if fly < 1:  # the throw itself, a streak up all four posts
            add(ivory, g.post * (g.y < y) * (g.y > y - 0.8) * 0.9)
        # each bass note flashes one post under the spinning tip
        near = np.abs((way - round(st["angle"]) + 2) % 4 - 2) < 0.15
        add(gold, near * g.post * (g.y > 0.9 - 1.5 * h.level) * np.exp(-h.since / (0.5 * s.span)) * 0.8)
