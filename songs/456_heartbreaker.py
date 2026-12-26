"""The buzzing tweezers game. Two mint prongs come down the front posts holding a cracked pink heart, trembling, and it's
too big to get out without touching the sides. You only see the heart where the frame cuts it: a cheek on each post,
its two lobes on the top rail and its point on the floor.

Each kick is a heartbeat that swells it into the frame. A snare is a touch: the rails buzz red from the posts to the
middle. Every note of the tune sends a heart-shaped outline out through the frame. At the drop the crack flashes, the
heart slips and splits, and each half falls down its own post and hits the floor, again and again as the prongs pick
them up. At the second drop the halves fly up off the floor and slam together instead.
"""
from types import SimpleNamespace

import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Heartbreaker", "artist": "Metronomy", "bpm": 126.98, "seconds": 252}
SWATCHES = {"heart": "#ff2f7e", "deep": "#c4003c", "mint": "#43ffb4", "buzz": "#ff1400", "crack": "#fff0f4"}


def setup(cube):
    all_ = Place(cube)
    here = np.flatnonzero(all_.z > -.8)                     # the front, and the edges running back from it
    x, y, z = (np.asarray(v[here], np.float32) for v in (all_.x, all_.y, all_.z))
    p = SimpleNamespace(n=len(here), here=here, x=x, y=y, z=z, post=np.asarray(cube.posts)[here] | (np.abs(y) < .8) & (np.abs(x) > .8) & (np.abs(z) > .8))
    depth = np.where(p.z > .8, 1.0, .6).astype(np.float32)
    return {"hero": Hero("lead", 500, 1200), "score": Score(), "at": p, "depth": depth, "face": (p.z > .72).astype(np.float32),
            "rail": ~p.post & (np.abs(p.y) > .86), "jag": (.07 * np.sign(np.sin(9 * p.y)) * (np.abs(p.y) < .9)).astype(np.float32),
            "pulse": 0.0, "buzz": 9.0, "side": 1, "time": 0.0, "echo": [], "step": 0, "phase": 9.0,
            "left": np.zeros(2), "right": np.zeros(2), "crash": [9.0, 9.0]}


def heart(x, y, size):
    """Below 1 inside the heart. It's about as wide and as high as twice its size."""
    x, y = x / float(size), y / float(size) + .08
    r = x * x + y * y - 1
    return r * r * r - x * x * y * y * y


def render(f, out_):
    st, c = f.state, f.colour
    h, p = st["hero"], st["at"]
    rgb = np.zeros((p.n, 3), np.float32)
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["echo"].clear()
        st.update(phase=9.0, crash=[9.0, 9.0])
    alive = min(1.0, 4 * f.energy)
    drive, storm = s.drive, s.storm
    st["time"] += beats * (-1 if f.reverse else 1)
    st["phase"] += beats
    st["buzz"] += beats
    t = st["time"]

    if ear.kick or ear.beat and drive > .5:
        st["pulse"] = 1.0
    st["pulse"] = pulse = float(st["pulse"] * np.exp(-beats / .38))
    if ear.snap and drive > .4 and st["buzz"] > .7:
        st["buzz"], st["side"] = 0.0, -st["side"]
    if h.note and (not st["echo"] or st["echo"][-1] > .3):
        st["echo"] = st["echo"][-3:] + [0.0]

    # --- where the two halves are: [out, up] for each ------------------------------------
    split = storm > .5 and s.drops > 0
    scene = s.scene % 4
    mend = s.drops % 2 == 0
    if s.drop:
        st["step"], st["phase"] = 0, 0.0
    elif split and ear.beat:
        st["step"] += 1
        if st["step"] % 2 == 0:
            st["phase"] = 0.0
    tremble = .035 * np.sin(23 * t) * np.sin(3.1 * t)
    lower = float(-.17 + .13 * np.sin(t * np.pi / 8))                    # let down and drawn back up over four bars
    where = []
    for i, side in enumerate((-1, 1)):
        out, up = 0.0, lower + tremble * side
        if split and not (scene == 3 and s.since > 8):
            turn = st["phase"] % 2
            mine = scene in (1,) or s.since < 2 or (st["step"] // 2 + i) % 2 == 0
            if mine:                                       # down like a stone, and picked up on the second beat
                fall = min(1.0, turn / .75) ** 2
                lift = np.clip((turn - 1.25) / .7, 0, 1)
                drop = fall * (1 - lift * lift * (3 - 2 * lift))
                if turn - beats < .75 <= turn:
                    st["crash"][i] = 0.0
            else:
                drop = 0.0
            if mend:
                drop = 1 - drop if mine else 1.0
            out, up = .12 + .10 * drop, .30 - 1.12 * drop
        st["crash"][i] += beats
        now = st[("left", "right")[i]]
        now += (np.array([out, up]) - now) * (1 - np.exp(-beats / .06))
        where.append((side, now))

    # --- the heart ---------------------------------------------------------------------------
    size = .84 + .02 * drive + .17 * pulse * (.35 + .65 * drive)
    pink = c["deep"] + (c["heart"] - c["deep"]) * min(1.0, .45 + .6 * st["pulse"])
    world = np.zeros((p.n, 3), np.float32)
    body, skin = np.zeros(p.n, bool), np.zeros(p.n, bool)
    for side, (out, up) in where:
        out, up = float(out), float(up)
        half = (p.x * side > 0)
        mine = half & (heart(p.x - side * out, p.y - up, size) < 0) & (np.abs(p.x + st["jag"]) > .05 + out * .5)
        body |= mine
        skin |= mine & (heart(p.x - side * out, p.y - up, size - .13) > 0)
        # The prong: mint, from the roof down to the cheek it's holding
        tip = up + size * .72
        prong = p.post & half & (p.y > tip) & ~mine
        world += c["mint"] * (prong * (.55 + .25 * st["pulse"]))[:, None]
        grip = p.post & half & (np.abs(p.y - tip) < .07)
        world += c["mint"] * (grip * 1.0)[:, None]
    # Its skin always shows. The inside is dark until a beat fills it, or it's been torn open
    fill = max(1.05 * pulse ** 1.5 * (.3 + .7 * drive), .5 * storm if split else 0.0)
    # It lives in the front of the frame. Only when it breaks does the red go right through
    deep = st["face"] + (1 - st["face"]) * float(np.exp(-s.since / 2.5))
    world += pink * deep[:, None] * np.where(skin, max(.8, fill), fill * body).astype(np.float32)[:, None]
    # The arms of the tweezers meet in the middle of the roof
    arm = st["rail"] & (p.y > 0) & ~body & (np.abs(p.x) > .1) & (np.abs(p.z) > .8)
    world += c["mint"] * (arm * (.22 + .22 * drive))[:, None]
    world *= st["depth"][:, None]

    # --- touching the sides -------------------------------------------------------------------
    if st["buzz"] < 1.1:
        gone = 1 - np.abs(p.x)                              # from the posts to the middle
        front = st["buzz"] * 1.9
        teeth = (p.x * 7 * st["side"] + 9 * st["buzz"]) % 1.0 < .62
        shock = st["rail"] * (gone < front) * teeth * np.clip(1.15 - st["buzz"], 0, 1)
        world *= (1 - .8 * (shock > .1))[:, None]
        world += c["buzz"] * (shock * st["depth"] * 1.25 * max(.3, drive))[:, None]
    # Half a heart hitting the floor
    for i, side in enumerate((-1, 1)):
        age = st["crash"][i]
        if age < 1.2:
            away = np.abs(p.x - side) + .8 * np.abs(p.z - 1) + 1.2 * (p.y + 1)
            wave = np.clip(1.5 - np.abs(away - 2.2 * age) / .12, 0, 1) * (1 - age / 1.2)
            world += c["crack"] * (wave * .95)[:, None]
    # The bass is the battery: a red hum at the foot of the frame
    hum = (p.y < -.88) & (p.z > .5) & ~body & (np.abs(p.x) > 1 - .9 * ear.rumble)
    world += c["deep"] * (hum * .55 * drive * ear.rumble)[:, None]
    rgb += world * (alive * s.light * (1 - .15 * h.shine))

    # --- the split -----------------------------------------------------------------------------
    if s.since < 3:
        bolt = np.abs(p.x + st["jag"]) < .06 + .75 * s.since
        rgb += c["crack"] * (bolt * (np.abs(p.x) > .75 * s.since - .22) * st["rail"] * np.clip(1.5 - s.since, 0, 1) * 1.3)[:, None]
        blood = p.post & (p.z > 0) & (np.abs(p.y) < 1.05)
        rgb += c["heart"] * (blood * np.exp(-s.since / .5) * .9)[:, None]

    # --- the tune: heart-shaped outlines leaving the heart -----------------------------------------
    for i, age in enumerate(st["echo"]):
        st["echo"][i] = age = age + beats
        big = .74 + .52 * age
        line = (heart(p.x, p.y - lower, big) < 0) & (heart(p.x, p.y - lower, big - .11) > 0)
        rgb += c["crack"] * (line * st["face"] * np.clip(1.2 - age / 1.3, 0, 1) * alive * s.hero_light * .95)[:, None]
    st["echo"] = [a for a in st["echo"] if a < 1.5]
    out_[p.here] += rgb
