"""Two lodestones, one rose and one slate, travelling on the front square of the frame, with the pull between them drawn in
iron filings over the whole cube: hard curved bands that crowd round each stone and bend as the stones move.
The voice makes them lurch towards each other, with a thin strained thread between them that breaks into
dashes the further it's stretched. The kick tears them apart. The snare lets go: they smack together and a
white ring runs away along the frame from the place where they hit. Before a drop they're held as far apart as they'll go while the
filings fall off, and the drop is the hardest smack of all. Later drops take them to a post, to the roof and then to
two pairs at once. When it's calm there are only the two stones, creeping."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Stay Close", "artist": "Flume", "bpm": 180.0, "seconds": 176}
SWATCHES = {"rose": "#ff2f6e", "slate": "#3f8cb8", "blush": "#ff9db4", "ice": "#b8e4f4", "white": "#fff4ee"}
# where the stones meet, going round the front square: 0.5 is mid floor, 1.5 right post, 2.5 roof, 3.5 left post
PLACES = (0.5, 2.5, 1.5, 3.5)


def setup(cube):
    at = Place(cube)
    front = at.z > 0.78
    x, y = at.x, at.y
    # distance round the front square, 0 to 4 from the bottom left corner
    side = np.where(np.abs(y) >= np.abs(x), np.where(y < 0, 0, 2), np.where(x > 0, 1, 3))
    way = np.select([side == 0, side == 1, side == 2], [(x + 1) / 2, 1 + (y + 1) / 2, 2 + (1 - x) / 2], 3 + (1 - y) / 2)
    return {
        "hero": Hero("lead", 420, 1250), "score": Score(), "at": at, "front": np.flatnonzero(front),
        "round": way.astype(np.float32), "way": way[front].astype(np.float32), "deep": ((1 - at.z) / 2).astype(np.float32),
        "xyz": np.stack((at.x, at.y, at.z), 1).astype(np.float32),
        "gap": 0.9, "speed": 0.0, "pull": 0.9, "mid": 0.5, "home": 0.5, "rings": [], "flow": 0.0, "stuck": 0.0,
        "clock": 0.0, "hit": 0.0, "fill": 0.0,
    }


def spot(p):
    """A place on the front square in x, y, z."""
    p = p % 4
    k, u = int(p), 2 * (p % 1) - 1
    return ((u, -1.0, 1.0), (1.0, u, 1.0), (-u, 1.0, 1.0), (-1.0, -u, 1.0))[k]


def far(a, b):
    """The short way round the square."""
    return np.abs((a - b + 2) % 4 - 2)


def render(f, rgb):
    st, c = f.state, f.colour
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear = s.ear
    b = min(0.12, f.dt / s.span)
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["rings"].clear()
        st.update(gap=0.9, speed=0.0, pull=0.9, fill=0.0)
    busy = float(np.clip((s.drive - 0.35) / 0.4, 0, 1))
    hold = float(np.clip(1 - (s.togo - 1) / 11, 0, 1)) if s.togo < 12 else 0.0
    st["clock"] += b
    act = (int(s.scene) + s.drops - 1) % 4 if s.drops else 0
    twice = s.drops >= 2 and act == 3  # a second pair straight across from the first

    # --- where they are. The gap is measured from the middle to each stone.
    home = PLACES[act]
    st["home"] = home
    st["mid"] += ((home - st["mid"] + 2) % 4 - 2) * (1 - np.exp(-b / 1.2))
    mid = st["mid"] + 0.10 * np.sin(2 * np.pi * st["clock"] / 32)
    smack = 0.0
    if s.drop:
        st["speed"], st["pull"], smack = -4.0, 0.0, 1.5
    elif ear.kick and busy > 0.3:
        st["pull"] = 1.0 if act % 2 == 0 else 0.8
    elif ear.snap and busy > 0.3:
        st["pull"] = 0.0
    elif h.note:
        st["pull"] = max(0.25, st["pull"] - 0.35)
    if busy <= 0.3 and not s.drop:
        st["pull"] += (0.55 + 0.35 * np.sin(2 * np.pi * st["clock"] / 16) - st["pull"]) * (1 - np.exp(-b / 3))
    goal = st["pull"] + (1.45 - st["pull"]) * hold
    st["speed"] += (34 * (goal - st["gap"]) - 7.0 * st["speed"]) * b
    was = st["gap"]
    st["gap"] += st["speed"] * b
    if st["gap"] <= 0.16:
        st["gap"] = 0.16
        if was > 0.30 or st["speed"] < -1.2 or s.drop:
            smack = max(smack, 1.0)
        st["speed"] = 0.0
    st["hit"] *= np.exp(-b / 0.5)
    if smack and (s.since < 1 or not st["rings"] or st["rings"][-1][0] > 0.5):
        st["hit"] = 1.0
        st["rings"] = st["rings"][-3:] + [[0.0, mid, smack * (0.35 + 0.65 * busy)]]
    gap = st["gap"]
    one, two = mid - gap, mid + gap
    shiver = 0.02 * np.sin(2 * np.pi * 5 * st["clock"]) * min(1.0, gap) * (busy + hold)
    one, two = one + shiver, two - shiver

    # --- the filings: bands of equal pull
    xyz = st["xyz"]

    def reach(p):
        d = xyz - np.array(spot(p), np.float32)
        return np.sqrt(np.einsum("ij,ij->i", d, d))

    ra, rb = reach(one), reach(two)
    if twice:
        ra, rb = np.minimum(ra, reach(one + 2)), np.minimum(rb, reach(two + 2))
    st["flow"] += b * (0.10 + 0.55 * busy)
    whole = 1.0 if s.drops or s.storm > 0.6 else 0.45  # the filings only reach right across once it has dropped
    st["fill"] += (busy * whole * (1 - hold) - st["fill"]) * (1 - np.exp(-b / (0.3 if busy > st["fill"] else 1.0)))
    fill = st["fill"]
    near = np.minimum(ra, rb)
    # each stone's own bands gather towards it, and bend where the other one pulls
    curve = 2.6 * near - 1.1 * near * near / (ra + rb + 0.2) + st["flow"]
    thick = 0.23 + 0.20 * ear.rumble * fill + 0.10 * s.storm
    band = (curve % 1.0) < thick
    within = near < 0.55 + 2.1 * fill
    glow = band * within * np.clip(1.15 - 0.33 * near, 0.25, 1) * alive * (0.18 + 0.42 * fill + 0.25 * ear.thump * fill)
    rose = ra < rb
    rgb += np.where(rose[:, None], c["rose"], c["slate"]) * glow[:, None]

    # --- the smack: a white ring leaving the place where they hit
    rings = []
    for ring in st["rings"]:
        ring[0] += b
        out = ring[0] * 1.5  # sides of the frame gone by
        if out < 3.2:
            rings.append(ring)
            run = far(st["round"], ring[1]) + st["deep"]
            edge = (run < out) & (run > out - 0.20 - 0.12 * ring[2])
            rgb[edge] *= 0.2
            rgb += c["white"] * (edge * min(1.0, ring[2]) * (1 - out / 3.4) * alive)[:, None]
    st["rings"] = rings
    rgb *= s.light

    # --- on top: the thread, then the stones
    idx, way = st["front"], st["way"]
    light = alive * s.hero_light
    layer = np.zeros((len(idx), 3), np.float32)
    on = np.zeros(len(idx), bool)
    for turn in ((0, 2) if twice else (0,)):
        off = far(way, mid + turn)
        dash = (off * 7.0 / max(0.4, gap)) % 1.0 < 1.0 - 0.42 * min(1.4, gap)
        thread = (off < gap) & dash
        layer[thread] = c["white"] * (0.16 + 0.40 * h.shine)
        on |= off < gap
        size = 0.17 + 0.05 * st["hit"] + 0.03 * h.level
        for where, body, hot in ((one, "rose", "blush"), (two, "slate", "ice")):
            d = far(way, where + turn)
            stone = d < size
            tone = c[body] + (c[hot] - c[body]) * min(1.0, 0.45 * h.level + 0.8 * st["hit"])
            layer[stone] = tone * (0.75 + 0.25 * max(h.level, st["hit"]))
            layer[(d >= size) & (d < size + 0.035)] = 0  # a dark rim keeps the stone's outline hard
            on |= d < size + 0.035
    rgb[idx[on]] = layer[on] * light
