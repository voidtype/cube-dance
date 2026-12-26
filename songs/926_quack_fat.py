"""A very fat mallard, seen from the crowd. Its orange bill is two solid wedges hinged on one front
post: every fat bass note prises them apart, up over the roof and down to the floor, and they clap
shut again on the other post. The head is bottle green with a white collar and one bead of an eye.

Intro and breakdown: a still pond, the duck asleep on it, bobbing, its eye blinking, rings on the water.
Beat: webbed yellow feet slap along the floor, left, right, and the snare splashes up all four posts.
Drop: one huge quack. The bill flies open and yellow rings of sound shove out through the back of the cube.
Every eight bars the duck does something else: looks the other way, stares straight at the crowd, or
goes tail up, so its feet slap the roof and its bill dabbles along the floor. The second drop starts with the stare.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Quack Fat (Original Mix)", "artist": "Opiuo", "bpm": 172.0, "seconds": 204}
SWATCHES = {"bill": "#ff5a00", "head": "#00a83c", "web": "#ffc400", "pond": "#0a4cff", "collar": "#f4fff0",
            "chest": "#7a1c04", "splash": "#5fd8ff"}


class Part:
    """Some of the lights, with their places. Each piece of the picture only touches its own."""

    def __init__(self, g, where):
        self.i = np.flatnonzero(where)
        self.x, self.y, self.z, self.lane, self.grain = (
            np.asarray(v[self.i], np.float32) for v in (g.x, g.y, g.z, g.lane, g.grain))


def setup(cube):
    g = Place(cube)
    back = Part(g, g.z < -0.8)
    back.out = np.minimum(np.abs(back.x), np.abs(back.y))
    pond = Part(g, (g.y < -0.25) & (g.z > 0.2))
    pond.far = np.hypot(pond.x, pond.z - 0.6)
    pond.wet = 0.6 + 0.4 * pond.grain
    return {"hero": Hero("bass", 60, 400), "score": Score(),
            "gap": np.sqrt(0.64 * (g.x**2 + g.y**2) + (g.z - 1.1) ** 2).astype(np.float32),
            "duck": Part(g, g.z > 0.5), "pond": pond, "back": back, "posts": Part(g, g.post),
            "web": Part(g, (np.abs(g.y) > 0.72) & ((g.z > 0.72) | (np.abs(g.x) > 0.72))),
            "open": 0.0, "steps": 0, "feet": [], "rings": [], "ripples": [], "splash": 9.0, "blink": 0.0,
            "bob": 0.0, "tick": 0.0}


def paint(rgb, mask, colour):
    """Lay a colour over what's there, so nearer things hide what's behind them."""
    mask = np.asarray(mask, np.float32)[:, None]
    rgb *= 1 - np.minimum(mask, 1)
    rgb += mask * np.asarray(colour, np.float32)


def hard(d, soft=0.05):
    return np.clip(0.5 + d / soft, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st["feet"].clear(), st["rings"].clear(), st["ripples"].clear()
        st["splash"], st["open"] = 9.0, 0.0
    alive = min(1.0, 3 * f.energy)
    go = max(s.drive, s.storm) * alive
    awake = go > 0.45
    st["bob"] += beats
    bob = 0.10 * np.sin(st["bob"] * np.pi / 8) * (1 - go)

    # What the duck is up to: right, left, at you, tail up
    order = (0, 1, 2, 3) if s.drops < 2 else (2, 3, 0, 1)
    pose = order[s.scene % 4] if awake else 0
    big = max(0.0, 1 - s.since / 3)  # the drop's own quack
    if s.drop:
        st["rings"] = [[0.0, 1.0]]
    flip = -1.0 if pose == 3 else 1.0
    side = -1.0 if pose in (1, 3) else 1.0

    # --- the pond: full and still while the duck sleeps, only its moving skin once it's up
    w = st["pond"]
    if h.note or ear.beat and not awake:
        st["ripples"] = st["ripples"][-2:] + [0.0]
    st["ripples"] = [r + 0.45 * beats for r in st["ripples"] if r < 2.2]
    level = -0.80 + 0.30 * (1 - go) + 0.10 * np.sin(3 * w.x + 2 * w.z + st["bob"] * 0.8)
    water = hard(level - w.y)
    ring = np.zeros(len(w.i), np.float32)
    for r in st["ripples"]:
        ring += np.clip(1 - np.abs(w.far - r) / 0.13, 0, 1) * (1 - r / 2.4)
    line = np.clip(1.3 - np.abs(level - w.y) / 0.045, 0, 1)
    wet = np.outer(water * w.wet * (0.32 * (1 - go) ** 0.5 * alive), c["pond"])
    wet += np.outer((water * ring * 0.7 + line * 0.55) * alive, c["splash"])
    rgb[w.i] += wet

    # --- the snare throws water up every post, and it falls back
    st["splash"] = 0.0 if ear.snap and awake else st["splash"] + beats
    if st["splash"] < 1.3:
        p, u = st["posts"], st["splash"] / 1.3
        top = -1 + 7 * u * (1 - u) * (0.8 + 0.35 * p.lane)
        jet = hard(top - p.y) * hard(p.y - top + 0.42, 0.3)
        rgb[p.i] += np.outer(jet * (go * 0.85), c["splash"])

    # --- a quack is rings of sound that start at the bill and leave through the back
    if h.note and awake and s.since > 2 and (not st["rings"] or st["rings"][-1][0] > 0.9):
        st["rings"] = st["rings"][-1:] + [[0.0, 0.0]]
    for one in st["rings"]:
        one[0] += beats
    st["rings"] = [r for r in st["rings"] if r[0] < (3.2 if r[1] else 2.2)]
    for age, huge in st["rings"]:
        off = np.abs(st["gap"] - 1.25 * age)
        i = np.flatnonzero(off < (0.42 if huge else 0.13))
        rgb[i] += c["web"] * (1.0 if huge else 0.75 * (1 - age / 2.4) * go)
    if big:  # the back bulges out, middle first, to its corners
        b = st["back"]
        rgb[b.i] += np.outer(hard(1.4 * s.since - b.out) * big * 0.9, c["bill"])

    # --- webbed feet: one slap a kick, left then right, and a print left on the side behind
    if ear.kick and awake:
        st["steps"] += 1
        st["feet"] = st["feet"][-1:] + [[0.0, st["steps"]]]
    w = st["web"]
    sole, y = rgb[w.i], w.y * flip
    for one in st["feet"]:
        one[0] += beats
        age, n = one
        fade = min(1.0, 1.5 - age)
        if fade <= 0:
            continue
        x = w.x * (1 if n % 2 else -1)
        spread = 0.46 * min(1.0, 0.55 + 4 * age)  # it goes flat as it lands
        toes = np.abs((x - 0.5) / spread * 1.5 % 1.0 - 0.5) > 0.12
        front = (w.z > 0.72) & (y < -0.72) & (np.abs(x - 0.5) < spread) & toes
        behind = (x > 0.72) & (y < -0.72) & (np.abs(w.z + 0.35) < spread)
        paint(sole, (front + 0.6 * behind) * fade * go, c["web"] * 1.1)
    rgb[w.i] = sole

    # --- the duck
    want = h.level * (0.35 + 0.65 * h.on) if awake else 0.12 * h.level
    want = max(want, 1.15 * min(1.0, 3 * big))
    st["open"] += (want - st["open"]) * (1 - np.exp(-dt / (0.03 if want > st["open"] else 0.07)))
    gape = st["open"]
    st["blink"] = max(0.0, st["blink"] - 2 * beats)
    st["tick"] += beats
    if st["tick"] > 16:
        st["tick"], st["blink"] = 0.0, 1.0
    d = st["duck"]
    skin, y, px = rgb[d.i], d.y * flip - bob, d.x * side
    duck = alive * (0.55 + 0.45 * go)
    if pose == 2:  # staring straight out: a wide flat bill, and an eye in each top corner
        lift = 0.62 * gape
        head = hard(y - lift - 0.5) * (0.35 + 0.65 * (d.z > 0.75))
        paint(skin, head, c["head"] * duck)
        upper = hard(y - lift) * hard(lift + 0.42 - y)
        lower = hard(-0.75 * lift - 0.05 - y) * hard(y + 0.75 * lift + 0.42)
        eye = np.sqrt((np.abs(d.x) - 0.62) ** 2 + (y - 1.0) ** 2 + (d.z - 1.0) ** 2)
    else:  # from the side: head on one post, bill reaching for the other
        skull = np.hypot(px + 1.0, y - 0.55 + 0.08 * ear.thump * go)
        sheen = 0.6 + 0.4 * np.sin(6 * y + st["bob"])
        paint(skin, hard(0.86 - skull) * (y > -0.22) * (d.z > 0.4), np.outer(sheen, c["head"] * duck))
        paint(skin, (np.abs(y + 0.30) < 0.08) & (px < -0.6), c["collar"] * 0.8 * duck)
        chest = (np.abs(y + 0.58) < 0.18) & (px < -0.6) & (d.z > 0.75)
        paint(skin, chest, c["chest"] * (0.7 + 0.5 * ear.rumble) * duck)
        a = np.arctan2(y - 0.02, px + 0.95)
        reach = px > -0.32
        up, down = 0.62 * gape, -0.48 * gape
        upper = reach * hard(a - up, 0.04) * hard(up + 0.30 - a, 0.04)
        lower = reach * hard(down - 0.03 - a, 0.04) * hard(a - down + 0.24, 0.04)
        eye = np.sqrt((px + 0.55) ** 2 + (y - 1.0) ** 2 + (d.z - 1.0) ** 2)
    skin *= s.light
    rgb *= s.light
    shine = s.hero_light * duck * (0.65 + 0.5 * h.level)
    paint(skin, upper * s.hero_light, c["bill"] * shine)
    paint(skin, lower * s.hero_light, c["bill"] * np.array([1, 0.62, 1]) * shine * 0.9)
    paint(skin, eye < 0.30, c["head"] * 0.0)
    paint(skin, (eye < 0.17) * ((1 - st["blink"]) * s.hero_light), c["collar"] * 1.1 * alive)
    rgb[d.i] = skin
