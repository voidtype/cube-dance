"""A porcelain girl in a kiln, seen through a spyhole. She is one slim, cool white figure (a head, a neck, a
long gown) standing on a front post, and she never flickers: everything else here is fire. Her voice is the hero: it
brightens her glaze, and each sung note is a bright slip line at its own height on her body.

Three clay cones stand at the feet of the other posts and are the clock. As the kiln goes from plum to cherry to
apricot the first softens and bows its tip along the floor, then the second. The third folds flat on the drop and
the firebox leaps to straw: hard-sided tongues of flame, dark only in the cool shadow round her. Every eight bars the
draught changes: tongues from the floor, a stream up the back, over the roof and down the front, burning shelves that
climb. In the second firing the flames hang from the roof and the potter's wheel carries her from one front post to the
other and back.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Girl In The Fire", "artist": "Pendulum", "bpm": 174.0, "seconds": 293}
SWATCHES = {"plum": "#8a0c62", "cherry": "#d00a12", "apricot": "#ff5a0c", "straw": "#ffc94a",
            "slip": "#dff0ff", "glaze": "#5fb4ff", "clay": "#ff9a6a"}
POSTS = ((1, 1), (1, -1), (-1, -1), (-1, 1))  # hers first, then round the wheel


def _fire(rng):
    """Tall noise, every level equally common, wraps both ways: (up, round)."""
    noise = np.fft.rfft2(rng.standard_normal((256, 256)))
    fy, fx = np.fft.fftfreq(256)[:, None] * 256, np.fft.rfftfreq(256)[None] * 256
    tex = np.fft.irfft2(noise * np.exp(-np.square(fy / 5) - np.square(fx / 13)))
    return (np.argsort(np.argsort(tex.ravel())).reshape(tex.shape) / tex.size).astype(np.float32)


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T
    away = [np.hypot(x - 1.3 * a, z - 1.3 * b) for a, b in POSTS]
    cones = []
    for (a, b), along_x in zip(POSTS[1:], (False, True, True)):  # each bows towards a different neighbour
        near = np.hypot(x - 1.3 * a, z - 1.3 * b) < 0.46 - 0.36 * np.clip((y + 1.0) / 0.55, 0, 1)  # wide foot, thin tip
        out = 1.3 - a * x if along_x else 1.3 - b * z
        rail = (np.abs((z - 1.3 * b) if along_x else (x - 1.3 * a)) < 0.40) & (y < -1.0)
        cones.append((near, rail, out.astype(np.float32)))
    # The draught: up the back posts, over the roof, down both front ones, home along the floor. Distance along that way in metres.
    stream = np.where(y > 0.95, 3.9 + z, np.where(z > 0.9, 6.5 - y, np.where(z < -0.9, y + 1.3, 9.1 - z)))
    return {"hero": Hero("voice", 260, 1200), "score": Score(), "at": at, "y": y.astype(np.float32), "away": away,
            "cones": cones, "tex": _fire(cube.rng), "round": (at.around * 256).astype(int), "stream": stream.astype(np.float32),
            "hole": np.hypot(x, y).astype(np.float32), "fired": 0.0, "heat": 0.1,
            "blaze": 0.0, "rise": 0.0, "slip": [], "bend": np.zeros(3), "who": 0, "turn": 0.0, "kick": 0.0, "ring": 0.0, "step": 0.0, "ramp": None,
            "shelf": ((np.abs(y - 0.42) < 0.035) | (np.abs(y + 0.42) < 0.035)) & (away[0] > 0.3) & (at.post | at.corner)}


def ramp(c, v):
    """The colour of a kiln at every heat from 0 to 1.25: plum, cherry, apricot, straw."""
    v = np.linspace(0, 1.25, 128)
    stops = np.stack([c["plum"] * 0.55, c["plum"], c["cherry"], c["apricot"], c["straw"], c["straw"]])
    return np.stack([np.interp(v, (0, 0.18, 0.42, 0.68, 0.93, 1.5), stops[:, j]) for j in range(3)], -1).astype(np.float32)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g, y = st["hero"], st["at"], st["y"]
    s = st["score"].follow(f, h)
    beats = dt / s.span
    if st["ramp"] is None:
        st["ramp"] = ramp(c, None)
    if f.discontinuity:
        st.update(fired=0.0, slip=[], bend=np.zeros(3), who=0, blaze=0.0)
    alive = min(1.0, 4 * f.energy)

    def ease(name, to, slow):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / slow))

    # --- how far this firing has got ---
    storming = s.storm > 0.75 and s.drops > 0 or s.since < 20
    if s.drop:
        st["fired"], st["who"] = 0.0, 0
        st["turn"] = 0.0
    elif not storming:
        st["fired"] += beats * alive
    long = 230.0 if s.drops == 0 else 62.0  # beats in the first firing, and in the quick one after a breakdown
    done = min(1.0, st["fired"] / long)
    ease("blaze", 1.0 if storming else 0.0, 0.15 if storming else 5.0)
    blaze = st["blaze"]
    ease("heat", 1.0 if storming else 0.34 + 0.38 * done, 0.08 if storming else 6.0)
    heat = st["heat"]
    st["kick"] = 1.0 if s.ear.beat and s.drive > 0.3 else st["kick"] * np.exp(-beats / 0.45)
    kick = st["kick"]
    st["rise"] += beats * (0.05 + 0.13 * blaze + 0.04 * heat)

    # --- she turns on the wheel in the second firing ---
    if storming and s.drops >= 2:
        st["turn"] += beats
        st["who"] = 3 * (int(st["turn"] // 16) % 2)
    elif not storming:
        st["who"] = 0
    away = st["away"][st["who"]]

    # --- the fire ---
    act = (s.scene + (s.drops >= 2)) % 3 if storming else 0
    hang = storming and s.drops >= 2 and act != 1
    up = (1.3 - y if hang else y + 1.3) / 2.6  # 0 where the flames start
    turn = st["round"] + int(3 * st["rise"])
    lick = st["tex"][((up * 90 - st["rise"] * 256).astype(int)) % 256, turn % 256]
    burst = np.exp(-s.since / 3.0) if s.since < 40 else 0.0
    if act == 0 or not storming:
        draw = (0.25 + 0.85 * heat * (0.35 + 0.65 * s.drive) + 0.16 * kick * s.drive) * np.clip(s.togo / 8, 0.3, 1)
        tall = draw * (1 - blaze) + blaze * (0.74 + 0.20 * kick + 0.5 * burst)
        body = lick * 1.25 - 0.42 - 0.75 * up / tall * (0.5 + 0.5 * up)
    elif act == 1:  # up the back, over the roof and down the front
        flow = (st["stream"] - 2.6 * st["ring"]) % 5.2
        body = 0.42 - flow / 4.4 + 0.35 * (lick - 0.5)
        body = np.where(flow > 2.6, -1.0, body)
    else:  # three burning shelves climb a step on every beat
        flow = (up * 3 - st["ring"] * 0.75) % 1.0
        body = 0.34 - np.abs(flow - 0.5) * 2.0 + 0.55 * (lick - 0.55)
    if s.ear.beat:
        st["step"] += 0.5
    st["ring"] += (st["step"] - st["ring"]) * (1 - np.exp(-beats / 0.16))
    lit = np.clip(body * 14, 0, 1)
    cool = np.clip((away - 0.42) * 6, 0, 1) if storming else np.clip((away - 0.16) * 9, 0, 1)
    glow = (0.55 + 0.40 * kick) * (1 - blaze) + blaze * (0.72 + 0.38 * kick)
    on = np.flatnonzero(lit * cool > 0.004)
    hot = heat * 0.62 + 1.15 * np.clip(body[on], 0, 0.45) * (0.4 + 0.6 * heat)
    rgb[on] += st["ramp"][np.minimum(hot * 101.6, 127).astype(int)] * (lit[on] * cool[on] * glow * alive)[:, None]

    # The spyhole: at first there's only a small round view, and it opens as the kiln warms
    if s.drops == 0 and not storming:
        rgb *= np.clip((1.12 + 0.9 * min(1.0, done * 3.0) - st["hole"]) * 14, 0, 1)[:, None]

    # --- before the drop: shelves, and three cones telling the time ---
    calm = 1 - blaze
    if calm > 0.02:
        rgb[st["shelf"]] += st["ramp"][int(heat * 0.9 * 101)] * (calm * alive * (0.35 + 0.65 * kick))
        want = np.clip((done - np.array([0.28, 0.62, 9.0])) / 0.16, 0, 1)
        want[2] = 0.45 * np.clip(1 - s.togo / 24, 0, 1)
        st["bend"] += (want - st["bend"]) * (1 - np.exp(-beats / 1.5))
    else:
        st["bend"] += (1.0 - st["bend"]) * (1 - np.exp(-beats / 0.35))
    keep = max(calm, burst)
    if keep > 0.03:
        for (post, rail, out), bow in zip(st["cones"], st["bend"]):
            bow = bow * bow * (3 - 2 * bow)
            size = 1.15
            stand, lie = size * (1 - bow), size * bow
            tip = post & (y + 1.33 < stand) if stand > 0.05 else np.zeros_like(post)
            flat = rail & (out < lie)
            taper = np.where(post, 1.0 - 0.6 * (y + 1.3) / size, 1.0 - 0.5 * out / size)
            rgb += (c["clay"] * (1 - 0.5 * bow) + c["straw"] * 0.7 * bow) * ((tip | flat) * taper * keep * alive * 0.95)[:, None]

    rgb *= (1 - 0.30 * h.shine * (0.6 + 0.4 * calm)) * s.light

    # --- the girl ---
    if h.note:
        st["slip"] = st["slip"][-3:] + [[0.0, -0.75 + 1.25 * h.pitch]]
    head = (np.abs(y - 0.80) < 0.17)
    robe = (y < 0.53) & (y > -1.02)
    her = away < np.where(y < -0.25, 0.32, 0.12)  # slim above, a gown below
    form = her * (head * 1.0 + robe * (0.62 + 0.25 * np.clip(-y, 0, 1)))
    shine = 0.50 + 0.55 * h.level + 0.25 * blaze
    rgb += (c["slip"] * 0.85 + c["glaze"] * 0.15) * (form * shine * s.hero_light * (0.25 + 0.75 * alive))[:, None]
    line = np.zeros_like(y)
    for one in st["slip"]:
        one[0] += beats
        line += np.clip(1.5 - np.abs(y - one[1]) / 0.06, 0, 1) * np.exp(-one[0] / 0.7)
    rgb += c["slip"] * (line * her * robe * s.hero_light)[:, None]
    if blaze > 0.05:  # the fire reflected down her side, once every two beats
        fall = 0.95 - 2.0 * ((s.ear.beats + f.audio.beat) % 2) / 2
        mirror = np.clip(1.4 - np.abs(y - fall) / 0.12, 0, 1) * her * (robe | head) * blaze * s.hero_light
        rgb *= (1 - 0.75 * mirror)[:, None]
        rgb += c["apricot"] * (mirror * 0.9)[:, None]
    # her hem, a small cool pool in the corner piece she stands on
    rgb += c["glaze"] * ((g.corner & (y < -1.0) & (away < 0.45)) * (0.08 + 0.25 * h.level) * alive * s.hero_light)[:, None]
