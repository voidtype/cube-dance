"""The little man in the crossing signal. A black lamp box hangs on one front post: a red man standing stiff, then a
green man striding on the spot, going nowhere to the bass. Every eight bars another post gets the same box, the same
hat, the same walk. In a breakdown everybody stands on red. The drop turns him loose: as tall as the frame, hat on the
top rail, feet on the bottom one, hands on the posts, he marches round the four faces while red twins at the posts hold
their arms out to stop him and give way as he comes. In the second drop there are two of him, the same man."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "03. Till West & DJ Delicious \u2013 Same Man (Original Club Mix)", "artist": "", "bpm": 125.59, "seconds": 409}
SWATCHES = {"green": "#00c840", "mint": "#8effc0", "red": "#ff1408", "amber": "#ff9a1a", "paint": "#dfe6ff"}
KNOBS = {"march": Knob(1.0, 0.25, 2.0)}
PADS = {"walk": Pad("hold", "green"), "stop": Pad("hold", "red")}


def setup(cube):
    at = Place(cube)
    # Once round the frame is 4: front left post 0, front right 1, back right 2, back left 3
    x, z = at.x, at.z
    side = np.where(np.abs(z) >= np.abs(x), np.where(z > 0, 0, 2), np.where(x > 0, 1, 3))
    walk = np.choose(side, [x, -z, -x, z])
    way = (side + (walk + 1) / 2) % 4
    post = np.round(way).astype(int) % 4
    lean = (way - post + 2) % 4 - 2  # which side of its own post a strip is on
    y = at.up
    return {"hero": Hero("bass"), "score": Score(), "at": at, "way": way.astype(np.float32), "post": post, "lean": lean,
            "top": np.flatnonzero(y > 0.88), "low": np.flatnonzero((y < 0.12) & (~at.post)),
            "posts": np.flatnonzero(at.post | at.corner),
            "place": 1.0, "step": 0, "ticks": 0, "count": 0}


def gap(way, there):
    return (way - there + 2) % 4 - 2


def lamp(y, lean, base, stride):
    """A little man 0.6 m tall inside a lamp whose floor is at ``base``. Stiff if stride is 0."""
    h = (y - base) / 0.24
    man = (h > 0.83) & (h < 0.97) | (h > 0.46) & (h < 0.76)
    legs = (h > 0.06) & (h < 0.44)
    if stride:  # one leg is planted, the other is lifted
        up = lean * stride > 0
        legs = legs & np.where(up, h > 0.27, True)
        man = man & ~((h > 0.46) & (h < 0.60) & ~up)  # and the arms swing
    return man | legs


def render(f, rgb):
    st, c, at = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(place=1.0)
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = 0.3 + 0.7 * min(1.0, 3 * f.energy)
    loose = float(np.clip((max(s.storm, float(f.pad["walk"].held)) - 0.45) * 3, 0, 1))
    if f.pad["stop"].held:
        loose = 0.0
    calm = float(np.clip((0.5 - s.drive) * 3, 0, 1))
    if h.note:
        st["ticks"] += 1
    if ear.beat:
        st["step"] += 1
        st["count"] += 1
    if s.drop:
        st["place"], st["step"], st["count"] = 1.0, 0, 0
    punch = 0.6 + 0.4 * max(h.level, ear.thump)
    y, posts, top, low = at.up, st["posts"], st["top"], st["low"]
    py, plean, ppost = y[posts], st["lean"][posts], st["post"][posts]

    # --- the lamps: one more post every eight bars
    small = (1 - loose) * alive * s.hero_light
    if small > 0.01:
        boxes = 4 if s.drops or calm > 0.5 and s.opened > 16 else min(4, 1 + s.opened // 32)
        shown = np.isin(ppost, [1, 0, 2, 3][:boxes])
        go = calm < 0.5 and st["count"] % 16 >= 4
        frame = (np.abs(py - 0.30) < 0.006) | (np.abs(py - 0.555) < 0.006) | (np.abs(py - 0.81) < 0.006)
        rgb[posts] += c["paint"] * (frame * shown * 0.20 * small)[:, None]
        if go:
            stride = 1 if st["ticks"] % 2 else -1
            man = lamp(py, plean, 0.31, stride)
            rgb[posts] += c["green"] * (man * shown * small * punch * 1.5)[:, None]
        else:
            man = lamp(py, plean, 0.56, 0)
            hum = 0.45 + 0.55 * (ear.voice if calm > 0.5 else 1.0)
            rgb[posts] += c["red"] * (man * shown * small * hum)[:, None]
            button = np.abs(py - 0.19) < 0.022  # somebody has pressed it
            rgb[posts] += c["amber"] * (button * shown * small * (0.15 + 0.85 * (f.audio.beat % 1.0 < 0.5)))[:, None]

    # --- turned loose
    if loose > 0.01:
        # He goes a step at a time: a quick push, then the foot is down
        beat = f.audio.beat % 1.0
        stage = s.scene % 4
        turn = 1 if stage in (2, 3) else -1  # across the front first
        if s.since > 2:
            push = 2.0 * (1 - beat) if beat < 1 else 0.0
            st["place"] = (st["place"] + way * turn * beats * 0.25 * push * f.knob["march"]) % 4
        grown = min(1.0, 0.35 + s.since * 0.65) if s.since < 1 else 1.0
        swing = np.cos(np.pi * (st["step"] % 2 + min(1.0, beat * 2.2)))
        men = [st["place"]] + ([(st["place"] + 2) % 4] if s.drops >= 2 else [])
        ways = st["way"]
        near = np.min([np.abs(gap(np.arange(4.0), m)) for m in men], axis=0)
        stop = np.clip((near - 0.62) * 6, 0, 1) * loose * min(1.0, max(0.0, s.since - 0.8))

        # The red twins: a head in the corner, arms out along the top rail, feet together
        still = stop[ppost]
        twin = (py > 0.45) & (py < 0.84) | (py > 0.12) & (py < 0.41) & (np.abs(plean) < 0.09)
        rgb[posts] += c["red"] * (twin * still * (0.45 + 0.35 * ear.crack))[:, None]
        arms = np.abs(st["lean"][top]) < 0.31
        rgb[top] += c["red"] * (arms * stop[st["post"][top]] * (0.45 + 0.35 * ear.crack))[:, None]
        if stage % 2:  # a zebra crossing is painted just where he treads
            for m in men:
                d = gap(ways[low], m)
                bars = (ways[low] * 7 % 1.0 < 0.45) & (np.abs(d) < 1.0)
                rgb[low] += c["paint"] * (bars * 0.28 * loose)[:, None]
        rgb *= s.light

        for m in men:
            glow = loose * alive * s.hero_light * punch
            tone = c["green"] * 0.95 + c["mint"] * (0.2 * h.level)
            d = np.abs(gap(ways[top], m))
            ty = y[top]
            hat = np.where(ty > 0.95, d < 0.13, d < 0.25) & (ty < 0.2 + grown)
            rgb[top] *= (d > 0.36)[:, None]
            rgb[top] += tone * (hat * glow)[:, None]
            d = gap(ways[low], m)
            feet = (np.abs(d - 0.24 * swing) < 0.085) | (np.abs(d + 0.24 * swing) < 0.085)
            rgb[low] *= (~((np.abs(d) < 0.40) & feet))[:, None]
            rgb[low] += tone * (feet * glow)[:, None]
            d = gap(ways[posts], m)
            body = (np.abs(d) < 0.28) & (py > 0.36) & (py < 0.84)
            legs = (np.abs(d) < 0.28) & (py > 0.03) & (py < 0.33) & ((plean * swing > 0) | (py < 0.18))
            hand = (np.abs(d) >= 0.28) & (np.abs(d) < 0.66) & (np.abs(py - 0.55 - 0.13 * swing * np.sign(d)) < 0.06)
            man = (body | legs | hand) & (np.abs(py - 0.42) < 0.6 * grown)
            rgb[posts] *= (~man)[:, None]
            rgb[posts] += tone * (man * glow)[:, None]
    f.light("walk", c["green"], 0.2 + 0.8 * loose)
    f.light("stop", c["red"], 0.2 + 0.8 * calm)
