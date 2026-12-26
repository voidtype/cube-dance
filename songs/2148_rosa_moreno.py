"""Everybody is waiting for Rosa. Straw-yellow dots clap softly round the floor with one gap left in the
ring, and a small red flower dawdles on a front post: a step nearer, half a step away, never in a hurry.
When she finally takes the gap she's in the middle, and wide cream skirts fan open on all four sides,
pleats swinging with the guitar. Then she wanders off to the other post and the band has to ask again.

The hero is the voice and the saxophone: every phrase makes the flower open and glow, and swings the hem.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "06 - Rosa Moreno", "artist": "", "bpm": 129.82, "seconds": 245}
SWATCHES = {"straw": "#ffb52e", "amber": "#c85a08", "cream": "#ffe2b4", "rose": "#c4123a", "red": "#ff1020",
            "leaf": "#0f8a3c"}
DOTS = 24          # hats round the floor, six a side
WAIT, DANCE = 44.0, 52.0   # beats

# How she comes in, as places on the front of the cube: down the post, then along to the gap
PATH = np.array([[1, .95, 1], [1, .35, 1], [1, -.3, 1], [1, -.9, 1], [.5, -1, 1], [0, -1, 1]], np.float32)
# Two steps on and one back, eight beats for each try
STEPS = np.array([0.0, .22, .12, .42, .30, .62, .50, .74, 1.0])


def setup(cube):
    g = Place(cube)
    front = np.abs(g.z) >= np.abs(g.x)
    u = np.where(front, g.x, g.z)
    lap = np.arctan2(g.x, g.z) / (2 * np.pi)          # 0 in the middle of the front, going round
    cell = (lap * DOTS + 0.5)
    return {"hero": Hero("voice", 250, 1100), "score": Score(fade=False), "at": g,
            "u": u.astype(np.float32), "fan": np.degrees(np.arctan2(u, 1.15 - g.y)).astype(np.float32),
            "floor": (g.y < -.72), "roof": (g.y > .72),
            "dot": np.floor(cell).astype(int) % DOTS, "off": np.abs(cell % 1.0 - 0.5).astype(np.float32),
            "xyz": np.stack((g.x, g.y, g.z), 1).astype(np.float32),
            "clock": 0.0, "round": 0, "open": 0.0, "walk": 0.0, "bloom": 0.0, "swing": 0.0, "push": 0.0,
            "clap": np.zeros(2), "count": 0, "full": 0.3}


def paint(rgb, light, tone):
    on = np.flatnonzero(light > 0.004)
    rgb[on] += light[on, None] * tone


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    if f.discontinuity:
        st.update(clock=0.0, open=0.0, walk=0.0, push=0.0)
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    way = 0 if f.freeze else -1 if f.reverse else 1

    def ease(name, to, up, down=None):
        n = up if to > st[name] else down or up
        st[name] += (to - st[name]) * (1 - np.exp(-beats / n))

    # Waiting, then dancing, for as long as there's music
    st["clock"] += beats * (alive > 0.25)
    if s.drop:
        st["clock"] = WAIT
    if st["clock"] >= WAIT + DANCE:
        st["clock"] -= WAIT + DANCE
        st["round"] += 1
        st["walk"] = 0.0
    dancing = WAIT <= st["clock"] < WAIT + DANCE - 5
    side = 1 if st["round"] % 2 == 0 else -1
    try_ = min(st["clock"] / WAIT, 1.0) * (len(STEPS) - 1)
    ease("walk", float(STEPS[min(int(try_ + 0.35), len(STEPS) - 1)]), 1.2)
    ease("open", 1.0 if dancing else 0.0, 1.6, 2.0)
    ease("bloom", h.level * alive, 0.15, 1.2)
    ease("push", 1.0 if h.note else 0.0, 0.1, 1.8)
    st["swing"] += way * beats * (0.35 + 0.5 * st["bloom"])

    # Soft claps: every other hat, then the rest
    st["clap"] *= np.exp(-beats / 0.9)
    if s.ear.beat:
        st["count"] += 1
        st["clap"][st["count"] % 2] = 1.0
    opened = st["open"]
    clap = st["clap"][st["dot"] % 2]
    size = 0.19 + 0.16 * clap
    hat = np.clip((size - st["off"]) * 14, 0, 1)
    gap = np.clip(np.abs(((st["dot"] + DOTS // 2) % DOTS) - DOTS // 2) - 0.5, 0, 1)    # nobody stands in her place
    hats = hat * (0.34 + 0.66 * clap) * alive
    paint(rgb, hats * st["floor"] * gap * (1 - 0.85 * opened), c["straw"])
    # The same people, seen as a lamplit crowd: they lean up the posts on the clap, and sway overhead
    tall = -0.35 + 0.30 * st["bloom"] + 0.16 * (st["clap"][0] - st["clap"][1]) * np.sign(g.x * g.z)
    crowd = np.clip((tall - g.y) * 8, 0, 1) * ~st["floor"] * g.post
    if opened < 0.97:
        paint(rgb, crowd * (0.06 + 0.60 * (np.sin(g.y * 26) > 0)) * alive * (1 - opened), c["amber"])
    lamp = np.clip((0.19 - np.abs((st["u"] * 2 + 0.35 * np.sin(st["swing"] * 1.6)) % 1.0 - 0.5)) * 12, 0, 1)
    paint(rgb, lamp * st["roof"] * (0.26 + 0.34 * st["bloom"]) * alive * (1 - 0.8 * opened), c["straw"])

    # The skirts: a fan of pleats from the middle of the top of each side, hem on the floor and up the posts
    if opened > 0.01:
        lift = 0.5 + 0.5 * np.sin(st["swing"] * 0.9)
        wide = opened * (27 + 16 * lift + 13 * st["push"])      # up and out on every phrase
        lean = 7 * np.sin(st["swing"] * 1.8)               # hips
        fan = st["fan"] - lean
        cloth = np.clip((wide - np.abs(fan)) * 0.5, 0, 1)
        pleat = (fan / 17.0 + 0.7 * np.sin(st["swing"] * 1.8 + 0.6)) % 1.0
        fold = np.clip((0.27 - np.abs(pleat - 0.5)) * 14, 0, 1)
        hem = np.clip(1 - np.abs(np.abs(fan) - wide + 3) / 4.0, 0, 1)
        body = cloth * alive * ~st["roof"]
        paint(rgb, body * fold * (0.62 + 0.38 * s.ear.thump * 0.6 + 0.2 * st["bloom"]), c["cream"])
        paint(rgb, body * (1 - fold) * 0.085, c["rose"])
        paint(rgb, hem * alive * ~st["roof"] * opened, c["red"])
    rgb *= s.light

    # Rosa
    spot = st["walk"] * (len(PATH) - 1)
    k = min(int(spot), len(PATH) - 2)
    here = (PATH[k] + (PATH[k + 1] - PATH[k]) * (spot - k)) * np.array([side, 1, 1], np.float32)
    far = np.sqrt(np.square(st["xyz"] - here).sum(1))
    small = (0.30 + 0.12 * st["bloom"] + 0.05 * st["push"]) * (1 - opened) * f.size
    glow = (0.75 + 0.35 * st["bloom"]) * min(1.0, alive + 0.2) * s.hero_light
    if opened < 0.95:
        flower = np.clip((small - far) * 14, 0, 1)
        heart = np.clip((0.4 * small - far) * 20, 0, 1)
        stem = np.clip((small + 0.22 - far) * 9, 0, 1) * (1 - flower)
        rgb *= (1 - 0.9 * np.maximum(flower, stem))[:, None]
        paint(rgb, flower * (1 - heart) * glow, c["red"])
        paint(rgb, stem * 0.35 * glow, c["leaf"])
        paint(rgb, heart * glow, c["cream"])
    if opened > 0.05:      # in the middle: her flower is at the waist of every skirt
        waist = 0.34 + 0.22 * st["bloom"]
        d = np.abs(st["u"] - 0.10 * np.sin(st["swing"] * 1.8))
        bud = np.clip((waist * opened - d) * 12, 0, 1) * st["roof"]
        core = np.clip((0.3 * waist * opened - d) * 16, 0, 1) * st["roof"]
        paint(rgb, bud * (1 - core) * glow, c["red"])
        paint(rgb, core * glow, c["cream"])
