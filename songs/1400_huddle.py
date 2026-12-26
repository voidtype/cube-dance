"""Emperor penguins at sixty below. Thin blue lines of blizzard scour the cube from one side, and low
on the front a tight black block of bodies stands against them with one amber ember at its core. Each
kick shuffles the outer row along to the lee. On the drop the wind swings right round, the block breaks
into tall black figures that waddle across the whole front, cut clean out of the snow, and the ember
jumps from one body to the next on every snare. The MC's voice is the heat: when he speaks, it swells.
Later in a drop the wind reverses, then the figures split and cross, then the snow closes to a whiteout
with only their shapes left. In a lull the huddle packs tight again and the frost sinks round it.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Cold Harsh Air", "artist": "S.P.Y, Total Science, Grimm", "bpm": 175.01, "seconds": 293}
SWATCHES = {"ice": "#2f8cff", "deep": "#0626b8", "frost": "#d4efff", "ember": "#ff5200", "gold": "#ffb040"}
GAP = 0.86     # between two figures, where 1 is half the cube's width


def setup(cube):
    at, rng = Place(cube), cube.rng
    noise = np.fft.rfft(rng.standard_normal((64, 1024)), axis=1)
    k = np.fft.rfftfreq(1024) * 1024
    tex = np.fft.irfft(noise * np.exp(-np.square(k / 42)), axis=1)
    tex = (np.argsort(np.argsort(tex.ravel())) / tex.size).reshape(tex.shape)     # 0 to 1, evenly spread
    front, side = at.z > 0.75, (np.abs(at.z) <= 0.75)
    return {"hero": Hero("voice", 280, 1200), "score": Score(), "at": at, "tex": tex.astype(np.float32),
            "row": (at.run * 7) % 64, "pace": (0.8 + 0.5 * at.lane).astype(np.float32),
            "face": np.where(front, 1.0, np.where(side, 0.30, 0.07)).astype(np.float32),
            # Bodies walk along x on the front, and the sides carry on round the corner
            "walk": np.where(front | (at.z < -0.75), at.x, np.sign(at.x) * (1 + (1 - at.z))).astype(np.float32),
            "front": front, "blow": 0.0, "wind": 1.0, "to": 1.0, "step": 0.0, "goal": 0.0, "n": 0,
            "carry": 0, "was": 0, "pass": 9.0, "thump": 0.0, "loose": 0.0, "gust": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    g, h = st["at"], st["hero"]
    s = st["score"].follow(f, h)
    ear, b = s.ear, dt / s.span
    if f.discontinuity:
        st.update(step=0.0, goal=0.0, loose=0.0, carry=0, was=0)
    alive, drive = min(1.0, 3.5 * f.energy), s.drive
    x, y = g.x, g.y

    def ease(name, to, beats):
        st[name] += (to - st[name]) * (1 - np.exp(-b / beats))

    near = float(np.clip(1 - s.togo / 12, 0, 1)) if s.togo < 90 else 0.0
    out = s.since < 24 or s.storm > 0.62
    scene = int(s.scene) % 4 if out else 0
    if s.drop:
        st["to"] = -st["to"]
    st["thump"] = 1.0 if ear.beat else st["thump"] * np.exp(-b / 0.45)
    if ear.beat:
        st["n"] += 1
        if st["n"] % 32 == 0 and out and s.since > 8:
            st["to"] = -st["to"]
        if drive > 0.35:
            st["goal"] += 0.5 if out else 0.25
    ease("wind", st["to"], 0.8)
    ease("loose", float(out), 0.06 if s.since < 3 else 2.0)
    ease("step", st["goal"], 0.14)
    ease("gust", 1.0 if ear.snap and drive > 0.4 else 0.0, 0.05 if ear.snap else 0.5)
    loose = st["loose"]

    # --- the figures -------------------------------------------------------------
    waddle = 0.10 * np.sin(np.pi * st["step"] / (0.5 if out else 0.25)) * loose * y
    way = np.where(y > 0, -1.0, 1.0) if scene == 2 else 1.0      # split: heads one way, feet the other
    lane = (st["walk"] - waddle) / GAP - way * st["step"] * 0.5 * loose
    who = np.floor(lane + 0.5)
    off = np.abs(lane - who) * GAP                                  # from the middle of the nearest figure
    wide = 0.25 + 0.03 * (scene == 3)
    tall = np.clip((0.98 + 0.3 * loose - y) * 20, 0, 1)
    bodies = np.clip((wide - off) * 40, 0, 1) * tall
    # the huddle: while the drums play, one side of it then the other jumps up the posts
    hop = 0.55 * st["thump"] * drive * (np.sign(x) == (1 if st["n"] % 2 else -1)) * (np.abs(x) > 0.8)
    # a block on the floor whose top row is heads, shuffling round
    heads = 0.11 * np.abs(np.cos(np.pi * 2.5 * (st["walk"] - 0.4 * st["step"])))
    crown = -0.28 - 0.30 * near + heads + hop
    block = np.clip((crown - y) * 25, 0, 1) * np.clip((1.22 - np.abs(st["walk"])) * 25, 0, 1)
    dark = block * (1 - loose) + bodies * loose

    # --- the blizzard --------------------------------------------------------------
    st["blow"] += b * st["wind"] * (0.35 + 0.65 * drive + 0.35 * ear.rumble) * (1 + 0.5 * loose)
    along = st["walk"] * 0.17 + 0.10 * y * st["wind"] - 0.30 * st["blow"] * st["pace"]
    line = st["tex"][st["row"], (along * 1024).astype(int) % 1024]
    share = (0.28 + 0.24 * drive) * (1 - loose) + (0.62 + 0.16 * (scene == 3)) * loose - 0.18 * near * (1 - loose)
    snow = np.clip((line - (1 - share)) * 16, 0, 1)
    hot = np.clip((line - (1 - 0.35 * share)) * 12, 0, 1)
    lee = 0.5 + 0.5 * np.clip(0.5 - st["wind"] * x, 0, 1)            # strongest where it comes from
    push = (0.42 + 0.20 * ear.rumble + 0.22 * st["thump"] * drive) * (1 - 0.5 * near * (1 - loose))
    lit = st["face"] * lee * alive * push * (1 - dark) * (0.62 + 0.32 * drive * (1 - loose) + 0.75 * loose)
    rgb += c["ice"] * (snow * lit * 1.3)[:, None]
    rgb += c["frost"] * (hot * lit * (0.55 + 0.8 * loose))[:, None]
    rgb += c["deep"] * (lit * (0.35 + 0.5 * loose))[:, None]
    # the snare is a gust: one hard white slap down the windward front post
    slap = st["front"] * np.clip((-x * np.sign(st["wind"]) - 0.8) * 12, 0, 1) * (1 - dark)
    rgb += c["frost"] * (slap * st["gust"] * alive * 0.55 * (0.5 + 0.5 * loose))[:, None]

    rgb *= s.light
    # --- the ember --------------------------------------------------------------------
    heat = 0.62 + 0.25 * st["thump"] * drive + 0.35 * h.level * h.shine
    glow = alive * s.hero_light
    core = (1 - loose) * glow * heat
    if core > 0.01:
        r = np.hypot(x, (y + 1.0) * 1.1)
        size = 0.34 + 0.16 * h.level * h.shine + 0.05 * st["thump"] - 0.10 * near
        rgb += c["ember"] * (np.clip((size + 0.22 - r) * 7, 0, 1) * st["front"] * core)[:, None]
        rgb += c["gold"] * (np.clip((size - 0.08 - r) * 14, 0, 1) * st["front"] * core)[:, None]
        # and the warmth runs up the inside of whoever just jumped
        feet = st["front"] * (np.abs(x) > 0.8) * np.clip((crown - 0.12 - y) * 14, 0, 1) * (np.sign(x) == (1 if st["n"] % 2 else -1))
        rgb += c["ember"] * (feet * st["thump"] * drive * core * 0.7)[:, None]
    if loose > 0.02:
        # who has it: always somebody on the front
        lo = st["step"] * 0.5
        st["pass"] += b
        place = st["carry"]
        middle = lambda k: (k + lo) * GAP
        if (ear.snap and st["pass"] > 0.8) or abs(middle(place)) > 1.12:
            spots = [k for k in range(int(np.floor(-1.1 / GAP - lo)), int(np.ceil(1.1 / GAP - lo)) + 1)
                     if abs(middle(k)) <= 1.02 and k != st["carry"]]
            if spots:
                st["was"], st["pass"] = st["carry"], 0.0
                st["carry"] = spots[st["n"] % len(spots)]
        go = min(1.0, st["pass"] / 0.35)
        body = np.clip((wide - 0.03 - np.abs(x - waddle - middle(st["carry"]))) * 40, 0, 1) * st["front"] * go
        rgb *= 1 - (body * loose * 0.95)[:, None]
        lick = 0.75 + 0.25 * np.sin(5 * y - 2 * np.pi * f.t / s.span)
        rgb += c["ember"] * (body * lick * loose * glow * heat * 1.25)[:, None]
        rgb += c["gold"] * (body * np.clip((0.5 - np.abs(y + 0.2)) * 3 + (np.abs(y) > 0.75), 0, 1) * loose * glow * heat * 0.6)[:, None]
        if go < 1:      # the throw, over the top rail and under along the floor
            spot = middle(st["was"]) + (middle(st["carry"]) - middle(st["was"])) * go
            rgb += c["gold"] * (np.clip((0.16 - np.abs(x - spot)) * 20, 0, 1) * st["front"] * loose * glow)[:, None]
        # the last one to have it stays warm for a moment
        old = np.clip((wide - 0.05 - np.abs(x - waddle - middle(st["was"]))) * 40, 0, 1) * st["front"]
        rgb += c["ember"] * (old * np.exp(-st["pass"] / 0.7) * loose * glow * 0.4)[:, None]
