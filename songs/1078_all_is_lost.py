"""A mining town the desert has moved into. Pale ochre drifts lie in sloping layers against the
front of the house and stand a little higher every phrase. One door still hangs open, a tired
lavender bracket on one side of the front, and it swings on its hinge with every word that's sung.

The drop bursts the windows: lavender panes fly out along the lintel and sand pours down all four
posts, a slab of it on every kick, while the drifts heave with the bass and slump from side to side.
Every eight bars it comes in another way. When it stops, only one bedstead rail and the top of a
lamp are showing. The second drop starts deeper and buries the house nearly to the roof.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "All Is Lost (Memtrix remix)", "artist": "Black Sun Empire feat. Thomas Oliver & Youthstar",
        "bpm": 174.0, "seconds": 365}
SWATCHES = {"ochre": "#e39a3c", "crest": "#ffe2a4", "umber": "#6e2f10", "lavender": "#8f62ff"}


def setup(cube):
    g = Place(cube)
    x, z, up = (v.astype(np.float32) for v in (g.x, g.z, g.up))
    front = z > 0.75
    lintel = (up > 0.88) & ~g.post
    return {
        "hero": Hero("voice"), "score": Score(),
        "x": x, "z": z, "up": up, "post": g.post, "front": front, "lintel": lintel,
        "lane": g.lane.astype(np.float32), "wide": np.maximum(np.abs(x), np.abs(z) * (~front & (z > -0.75))),
        "ripple": (0.055 * np.sin(4.1 * x + 1.7 * z) + 0.035 * np.sin(7.3 * x - 3.1 * z)).astype(np.float32),
        "pane": np.floor((x + 1) * 3.999).astype(int),
        # the bedstead rail and the lamp that stay above the sand
        "rail": front & lintel & (x > -0.55) & (x < 0.35), "lamp": front & (up > 0.80) & (x > 0.80),
        "level": 0.08, "tilt": 0.25, "drift": 0.0, "fall": 0.0, "heave": 0.0, "played": 0.0,
        "slabs": [], "burst": 99.0, "from": 0.0, "door": 0.0, "swing": 0.0, "side": -1.0, "still": 0.0, "kicks": 0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["slabs"].clear()
        st.update(burst=99.0, played=0.0, level=0.08, still=0.0)

    def ease(name, to, time):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / time))

    x, up, front, post = st["x"], st["up"], st["front"], st["post"]
    alive = min(1.0, 3 * f.energy)
    playing = s.storm > 0.5 and s.since < 900
    late = s.drops >= 2
    part = s.scene % 4 if playing else 0
    st["played"] += beats * (s.drive > 0.3)
    st["burst"] += beats

    # --- how deep it is, and which way it lies ------------------------------------------
    if playing:
        deep = (0.46 if late else 0.32) + 0.07 * min(3, s.scene)
        swing = (0.50 if part == 1 else 0.30) * np.sin(np.pi * s.since / 4)
        ease("tilt", swing, 0.5)
    else:
        deep = 0.20 + 0.06 * min(4, int(st["played"] // 32)) + 0.12 * (s.drops > 0)
        ease("tilt", (0.26 + 0.10 * np.sin(np.pi * st["played"] / 16)) * -st["side"], 5.0)
    ease("level", deep, 0.8 if playing else 5.0)
    if ear.kick:
        st["heave"] = 1.0
    st["heave"] *= np.exp(-beats / 0.55)
    way = 0 if f.freeze else -1 if f.reverse else 1
    st["drift"] += way * beats * (0.10 + 0.25 * s.drive + 0.25 * s.storm * ear.rumble)
    st["fall"] += way * beats * (1.0 + 0.5 * ear.rumble)

    top = st["level"] + st["tilt"] * x + st["ripple"] * (1 + s.storm)
    top = top + (0.13 * s.storm + 0.05) * st["heave"] * (0.5 + 0.5 * np.abs(x))
    depth = np.maximum(top, 0.035) - up
    layer = (depth * 5.5 + st["drift"] + 0.8 * x * np.sign(st["tilt"] + 1e-3)) % 1
    sand = (depth > 0) & (layer < 0.54)
    glow = (0.30 + 0.20 * s.drive + 0.55 * s.storm * ear.rumble) * np.clip(1.15 - 1.3 * depth, 0.35, 1)
    pale = np.clip(1 - layer / 0.54, 0, 1)
    rgb += c["umber"] * (sand * glow)[:, None] + c["ochre"] * (sand * glow * (0.35 + 0.65 * pale))[:, None]
    crest = np.abs(depth - 0.02) < 0.028
    rgb += c["crest"] * (crest * (0.35 + 0.35 * s.drive + 0.3 * st["heave"]))[:, None]

    # --- it comes down in slabs, one on each kick -----------------------------------------
    if s.drop:
        st["burst"], st["from"] = 0.0, 0.0
    if ear.kick and (s.drive > 0.35 or playing):
        st["kicks"] += 1
        st["slabs"] = st["slabs"][-3:] + [[0.0, 0.0 if playing else (-1.0) ** st["kicks"]]]
    for slab in st["slabs"]:
        slab[0] += beats
        at = 1.05 - (slab[0] / 1.1) ** 2
        if at < -0.2:
            continue
        where = post & (np.abs(up - at) < (0.17 if playing else 0.10)) & (up > top - 0.05)
        if slab[1]:
            where &= x * slab[1] > 0
        rgb[where] = c["crest"] * (0.95 if playing else 0.6)

    # --- and the drop lets the rest in ------------------------------------------------------
    if s.storm > 0.05 and s.since < 900:
        loose = up > top
        stream = np.zeros_like(up)
        if part != 1:
            p = (up * 1.6 + st["fall"] + 0.5 * st["lane"]) % 1
            stream = np.clip(1.15 - p / 0.60, 0, 1) * post
        else:  # it only runs off the high side
            p = (up * 1.6 + 1.4 * st["fall"] + 0.5 * st["lane"]) % 1
            stream = np.clip(1 - p / 0.6, 0, 1) * post * (x * st["tilt"] > 0)
        if part >= 2:  # through the windows as well, from the middle of the lintel to the posts
            p = (st["fall"] - 1.3 * st["wide"] + 0.3 * st["lane"]) % 1
            stream = np.maximum(stream, np.clip(1.15 - p / 0.60, 0, 1) * st["lintel"])
        curtain = up > 1 - s.since / 1.2 if s.since < 1.3 else 1.0
        flow = stream * loose * curtain * s.storm * (0.55 + 0.6 * ear.rumble)
        rgb += (c["ochre"] + (c["crest"] - c["ochre"]) * (stream > 0.7)[:, None]) * flow[:, None]

    # --- the windows ---------------------------------------------------------------------------
    if ear.snap and playing and st["burst"] > 0.9:
        st["burst"], st["from"] = 0.0, float(f.cube.rng.choice((-0.5, 0.0, 0.5)))
    if st["burst"] < 1.3:
        b = st["burst"]
        far = np.abs(x - st["from"]) + 1.3 * (1 - up)
        shard = (np.abs(far - 1.9 * b) < 0.30) & (up > 0.45) & (np.abs(st["z"]) > 0.75)
        shard &= up > top
        fade = 1.0 - b / 1.3
        rgb[shard] = rgb[shard] * (1 - fade) + (0.7 * c["lavender"] + 0.4 * c["crest"]) * fade
    elif s.drive > 0.35 and not playing and ear.crack > 0.05:
        lit = st["lintel"] & front & (st["pane"] == (ear.beats * 3) % 8)  # one pane rattles
        rgb += c["lavender"] * (lit * ear.crack * 0.8)[:, None]

    # --- what's left when it stops ---------------------------------------------------------------
    ease("still", float(s.drops > 0 and not playing and s.storm < 0.4), 3.0)
    if st["still"] > 0.02:
        breath = st["still"] * (0.75 + 0.25 * np.sin(0.5 * f.t))
        rgb += c["crest"] * ((st["rail"] * 0.45 + st["lamp"] * 0.8) * breath)[:, None]
    rgb *= s.light * alive

    # --- the door, and the voice that swings it -----------------------------------------------------
    if h.note and st["door"] < 0.12:
        st["side"] = -1.0 if int(st["played"] // 64) % 2 == 0 else 1.0
    ease("door", h.level * h.shine, 0.25 if h.on else 0.9)
    st["swing"] = 1.0 if h.note else st["swing"] * np.exp(-beats / 0.8)
    open_ = st["door"]
    size = 0.14 + open_ * (0.10 + 0.55 * h.pitch) + 0.40 * st["swing"]
    edge = 1 - x * st["side"]  # 0 at the hinge
    door = front & (edge < size * 1.3) & (up > top - 0.03)
    if playing:  # both doors blow open
        door = front & (1 - np.abs(x) < 0.55 * size) & (up > 0.80)
    much = (0.20 + 0.60 * open_ + 0.35 * st["swing"]) * (1 - 0.4 * s.storm) * alive * s.hero_light
    hard = np.where(door, much, 0)[:, None]
    rgb *= 1 - np.minimum(hard, 1) * 0.9
    rgb += c["lavender"] * hard + c["crest"] * hard * 0.25 * open_
