"""A feather that falls upwards, over one long dull grey bar lying on the floor at the front.

While the beat runs in the intro a scarlet and gold plume rocks to and fro across the cube, one end up and one end
down, and the kick makes the bar hop. In a breakdown it's alone: it sinks like any feather, thinks better of it and
rocks back up, a little lower each time, never quite touching. At the drop it does. The bar jolts white, swings
upright on one end like a drawbridge and stands as a blazing post, with hot orange quills bursting out of its top on
every kick and gold barbs shaken down the empty post by the snare. Every two bars it falls and gets up on its other end. Every other eight bars the bird itself is there, two barbed
wings beating with the drums. The second drop raises two drawbridges that cross, and the third adds the wings to them.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "07 - Phoenix up", "artist": "", "bpm": 128, "seconds": 283}
SWATCHES = {"grey": "#5c6680", "scarlet": "#f0100c", "gold": "#ffb412", "quill": "#ff5a06", "hot": "#fff0d0"}
KNOBS = {"rock": Knob(1.0, 0.3, 2.0), "quills": Knob(1.0, 0.0, 1.5)}
PADS = {"burst": Pad("fire", "quill"), "bird": Pad("hold", "gold")}


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    front = np.flatnonzero(z > 0.68)
    tops = [np.sqrt((x - side) ** 2 + (y - 0.9) ** 2 + (z - 0.9) ** 2) for side in (-0.9, 0.9)]
    return {"hero": Hero("stab", 300, 1800), "score": Score(), "x": x, "y": y, "z": z, "wide": np.abs(x),
            "front": front, "fx": x[front], "fy": y[front], "tops": tops, "deep": 0.45 + 0.55 * (z + 1) / 2,
            "floor": np.flatnonzero((z > 0.68) & (y < -0.68)),
            "tail": np.flatnonzero((z > 0.0) & (y < -0.68)), "crown": np.flatnonzero((z > 0.0) & (y > 0.68)),
            "rock": 0.0, "flap": 0.0, "ruffle": 0.0, "jolt": 0.0, "steady": 0.0, "quills": [], "low": 0.0}


def _plume(rgb, c, along, off, wide, open_, power):
    """A feather: a bright shaft and slanted barbs, scarlet at the quill and gold at the tip."""
    out = np.abs(off)
    here = np.flatnonzero(out < wide)
    out, along = out[here], along[here]
    body = np.clip((wide - out) * 22, 0, 1)
    barbs = np.clip((np.abs((along * 2.6 - out * 1.8) % 1.0 - 0.5) - 0.12 + 0.12 * open_) * 14, 0, 1)
    shaft = np.clip((0.07 - out) * 30, 0, 1)
    tip = np.clip(0.5 + along * 0.55, 0, 1)[:, None]
    power = power[here][:, None]
    rgb[here] += ((c["scarlet"] * (1 - tip) + c["gold"] * tip) * (body * barbs)[:, None]
                  + c["hot"] * (0.5 * shaft)[:, None]) * power


def _bridge(st, c, rgb, side, turn, heat, power):
    """The bar, hinged at one front foot. turn 0 lies on the floor, 1 stands up."""
    a = turn * TAU / 4
    u, v = 0.85 - side * st["fx"], st["fy"] + 0.85   # side -1: hinged at the left foot
    off = v * np.cos(a) - u * np.sin(a)
    bar = np.clip((0.17 - np.abs(off)) * 22, 0, 1)
    wake = np.clip((off + 0.75) * 1.3, 0, 1) * (off < 0) * (0.02 < turn < 0.98) * 0.7
    tint = c["quill"] * (1 - heat) + c["hot"] * heat
    burn = 1 - 0.45 * (1 - heat) * np.clip((0.9 - st["fy"]) / 1.8, 0, 1)  # hottest at the top
    here = st["front"]
    rgb[here] += tint * (bar * burn * power)[:, None] + c["scarlet"] * (wake * power)[:, None]


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats, alive = s.ear, f.dt / s.span, min(1.0, 3 * f.energy)
    way = 0 if f.freeze else -1 if f.reverse else 1
    if f.discontinuity:
        st["quills"].clear()
        st["steady"] = 0.0
    st["ruffle"] = 1.0 if ear.snap else st["ruffle"] * np.exp(-beats / 0.45)
    st["jolt"] = 1.0 if ear.kick else st["jolt"] * np.exp(-beats / 0.40)
    st["rock"] += way * beats * f.knob["rock"]
    busy = np.clip(s.drive * 1.4 - 0.2, 0, 1) * alive
    st["steady"] = st["steady"] + beats if s.drive > 0.7 else 0.0
    drops, since = (s.drops, s.since) if s.drops else (int(st["steady"] > 136), st["steady"] - 136)
    fire = min(1.0, 1.5 * s.storm) if drops else 0.0   # it only burns once it has touched the bar
    if fire < 0.25:
        fire = 0.0
    x, y, z = st["x"], st["y"], st["z"]
    kind = (drops - 1) % 3 if drops else 0
    bird = fire > 0 and since > 30 and int(since // 32) % 2 == 1

    # --- the feather, and the grey bar waiting underneath
    if fire < 1:
        power = (1 - fire) * alive
        q = st["rock"] / (4 if busy > 0.5 else 8) * TAU / 2
        sink = 1 - np.exp(-s.calm / 45) if s.calm > 0 else 0.0
        st["low"] += (sink - st["low"]) * min(1.0, beats / 3)
        hop = 0.10 * st["jolt"] * busy
        grey = c["grey"] * (0.30 + 0.15 * ear.rumble) + c["hot"] * (0.5 * st["jolt"] * busy)
        rgb[st["floor"]] += grey * power
        if busy > 0.05:                      # it hops up both front posts on the kick
            leap = np.clip((0.05 + 0.75 * st["jolt"] - (st["fy"] + 0.68)) * 20, 0, 1) * (st["fy"] > -0.68)
            rgb[st["front"]] += c["grey"] * (leap * busy * power * 0.9)[:, None]
        rgb *= s.light
        # the plume, trailing behind itself towards the back
        late = q - 0.55 * (1 - z)
        tilt = 0.62 * np.sin(late)
        height = 0.42 - 0.80 * st["low"] - 0.22 * np.cos(2 * late) + hop
        off = (y - height) * (1 - 0.18 * np.abs(tilt)) - x * tilt - 0.16 * x * x
        wide = 0.23 + 0.07 * h.level + 0.07 * ear.rumble * busy
        _plume(rgb, c, x, off, wide, 0.5 * st["ruffle"],
               st["deep"] * (power * s.hero_light * (0.72 + 0.28 * max(h.level, st["jolt"] * busy))))
        if busy > 0.05:                      # with the beat on, a second one rocks against it
            off = (y + 0.25 + 0.22 * np.cos(2 * late)) + x * tilt * 1.1 + 0.16 * x * x
            _plume(rgb, c, -x, off, wide - 0.06, 0.5 * st["ruffle"],
                   st["deep"] * (power * busy * s.hero_light * (0.55 + 0.45 * st["ruffle"])))

    # --- the fire
    if fire > 0:
        step = max(0.0, since)
        lap = step % 8
        turn = np.clip(lap / 2.0, 0, 1) ** 1.6 if lap < 6.8 else np.clip((8 - lap) / 1.2, 0, 1) ** 0.6
        side = -1 if int(step // 8) % 2 == 0 else 1
        sides = (side,) if kind == 0 else (side, -side)
        heat = min(1.0, 0.25 + 0.75 * st["jolt"] + np.exp(-lap / 1.2))
        if not bird or kind == 2:
            for one in sides:
                _bridge(st, c, rgb, one, turn, heat, fire * (0.80 + 0.2 * st["jolt"]))
            if kind == 0:                    # the snare sends barbs down the empty post and over to it
                here = st["front"]
                down = np.clip((st["ruffle"] * 2.4 - (0.99 - st["fy"])) * 12, 0, 1) * (-side * st["fx"] > 0.1)
                slat = np.abs((st["fy"] * 2.4 + side * st["fx"] * 1.6) % 1.0 - 0.5) > 0.17
                rgb[here] += c["gold"] * (down * slat * fire * (0.3 + 0.7 * st["ruffle"]))[:, None]
            # the floor glows with the bass from the foot of the post outwards
            here = st["tail"]
            reach = 0.25 + 1.5 * ear.rumble
            foot = np.clip((reach - np.abs(x[here] - side * 0.9)) * 12, 0, 1) if kind == 0 else \
                np.clip((reach * 0.6 - 0.9 + st["wide"][here]) * 12, 0, 1)
            rgb[here] += c["scarlet"] * (foot * fire * 0.75)[:, None]
        if bird or kind == 2 or f.pad["bird"].held:
            st["flap"] += way * beats / 2
            climb = -0.25 + 0.55 * ((step % 32) / 32)
            late = st["flap"] * TAU - 0.7 * (1 - z)
            lift = climb + (0.95 * np.cos(late) - 0.10) * (st["wide"] - 0.25)
            _plume(rgb, c, st["wide"] * 2 - 1, y - lift, 0.32 + 0.10 * ear.rumble, 0.6 * st["ruffle"],
                   st["deep"] * fire)
            here = st["tail"]                # tail with the bass, crest with the snare
            fan = np.clip((0.12 + 0.75 * ear.rumble - st["wide"][here]) * 14, 0, 1)
            rgb[here] += c["scarlet"] * (fan * fire * 0.9)[:, None]
            here = st["crown"]
            fan = np.clip((0.10 + 0.55 * st["ruffle"] - st["wide"][here]) * 14, 0, 1)
            rgb[here] += c["gold"] * (fan * fire * (0.35 + 0.65 * st["ruffle"]))[:, None]
        if ear.kick or f.pad["burst"].pressed or s.drop:
            st["quills"] = st["quills"][-3:] + [[0.0, sides]]
        rgb *= s.light
        # quills: they fly out of the top of whatever is standing
        flying = np.zeros(f.cube.n, np.float32)
        for quill in st["quills"]:
            quill[0] += beats
            head = 2.3 * quill[0] ** 0.8
            size = 0.72 - 0.12 * min(quill[0], 2)
            for one in quill[1]:
                if bird and one != quill[1][0]:
                    continue
                behind = head - st["tops"][0 if one < 0 else 1]
                flying = np.maximum(flying, np.clip(behind * 18, 0, 1) * np.clip((size - behind) * 5, 0, 1)
                                    * max(0.0, 1 - quill[0] / 2.2))
        st["quills"] = [v for v in st["quills"] if v[0] < 2.2]
        crack = 0.5 + 0.5 * st["ruffle"]
        tint = c["quill"] * (1 - 0.6 * crack) + c["gold"] * (0.6 * crack)
        rgb += tint * (flying * st["deep"] * fire * s.hero_light * f.knob["quills"] * (0.4 if bird else 1.0))[:, None]
    np.clip(rgb, 0, 1, out=rgb)
