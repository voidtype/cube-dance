"""A wedding-cake skyscraper, served. A stepped tower of cream stone stands dead centre, every storey thinner than the
one below, with thick white icing on each ledge, and it wobbles rudely on the sub. A silver blade as tall as the cube
leans over it, thinking. The drop cuts: one corner of the building slides out sideways on the wet bass and shows
raspberry and dark sponge where the offices should be, then the next corner, and the next. In the second drop the
knife comes back between slices, and the floors of the cake slide against each other."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Cake (Shades Remix)", "artist": "Ivy Lab", "bpm": 150.06, "seconds": 199}
SWATCHES = {"stone": "#c98f4e", "icing": "#fff4e2", "jam": "#ff0a3c", "sponge": "#3a1206", "blade": "#a9d4ff"}
LEDGES = np.array([-0.62, 0.10, 0.78], np.float32)  # the top of each storey, and then the top tier


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    # Four slices, one round each post, in the order they're served
    quarter = (x > 0) * 1 + (z > 0) * 2
    order = np.array([2, 1, 3, 0])[quarter]
    out = np.minimum(np.abs(x), np.abs(z))  # how near the post, 1.35 there and 0 in the middle of a side
    return {"hero": Hero("bass", 40, 240), "score": Score(), "x": x, "y": y, "z": z, "slice": order, "out": out,
            "wide": np.maximum(np.abs(x), np.abs(z)), "wob": 0.0, "speed": 0.0, "lean": 0.0, "slid": np.zeros(4), "goal": np.zeros(4),
            "beat": 0.0, "cut": 9.0, "next": 0, "think": 0.0, "knife": 0.0, "side": 1.0, "squash": 0.0, "last": -1}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, x, y, z = s.ear, st["x"], st["y"], st["z"]
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["goal"][:] = st["slid"][:] = 0
        st.update(cut=9.0, next=0)
    st["beat"] += beats
    if ear.beat:
        st["beat"] += (round(st["beat"]) - st["beat"]) * 0.6
    if s.drop:
        st["beat"], st["cut"], st["next"], st["last"] = 0.0, 0.0, 0, 0
        st["goal"][:] = 0
        st["goal"][[0, 2] if s.drops % 2 == 0 else [0]] = 1.0
    st["cut"] += beats
    eating = s.storm > 0.45 and s.since < 900
    second = s.drops > 0 and s.drops % 2 == 0
    scene = s.scene % 3
    bar = int(np.floor((st["beat"] + 0.02) / 8))
    if eating and bar != st["last"]:  # every two bars, another slice
        st["last"] = bar
        st["next"] = (st["next"] + 1) % 4
        st["cut"] = 0.0
        if st["next"] == 0:
            st["goal"][:] = 0
        st["goal"][st["next"]] = 1.0
        if second:  # two at a time, across from each other
            st["goal"][:] = np.arange(4) % 2 == st["next"] % 2
    elif not eating:
        st["goal"][:], st["last"] = 0, bar

    # --- the sub makes it wobble, like jelly --------------------------------------------------------
    if h.note:
        st["speed"] += 3.4 * st["side"]
        st["side"] *= -1
        if eating:
            st["goal"][st["next"]] = 1.0 if st["goal"][st["next"]] < 0.6 else 0.45  # in and out on the wet bass
    step = min(beats, 0.12) / 2
    for _ in range(2):
        st["speed"] += (-42 * st["wob"] - 3.0 * st["speed"]) * step
        st["wob"] += st["speed"] * step
    st["slid"] += (st["goal"] - st["slid"]) * (1 - np.exp(-beats / 0.22))
    wob = float(np.clip(st["wob"], -0.6, 0.6))

    # --- the tower: each storey is a thinner square, swaying more the higher it is ----------------------
    high = (y + 1.35) / 2.7
    bend = wob * high * (0.35 + 0.65 * high)
    wide = np.maximum(np.abs(x - bend), np.abs(z + 0.6 * bend))
    drop_ = st["slid"][st["slice"]] if eating or st["slid"].max() > 0.02 else np.zeros_like(y)
    yy = y + 0.34 * drop_  # a slice that comes out also sinks
    storey = np.searchsorted(LEDGES, yy)
    size = np.array([1.40, 1.31, 1.17, 1.02], np.float32)[storey]
    inside = wide < size
    # Below the ledge: icing, dripping a little at the foot of each storey's posts
    top = np.append(LEDGES, 1.36)[storey] - yy
    drip = 0.13 + 0.07 * np.sin(9 * x + 7 * z)
    icing = (top < drip) & inside
    windows = (np.floor(yy / 0.12) % 2 == 0) & (yy > -1.1) & ~icing
    grow = np.clip((s.opened + 8) / 24, 0, 1) if not s.drops else 1.0  # built a storey at a time in the intro
    built = y < -1.4 + 2.9 * np.ceil(grow * 4) / 4
    stand = inside & built
    calm = np.clip(s.calm / 4, 0, 1)
    glow = (0.30 + 0.35 * h.level) * (1 - 0.5 * calm)
    whole = stand * (drop_ < 0.03) if eating else stand
    quiet = 0.6 if eating else 1.0
    rgb += c["stone"] * (whole * windows * glow * quiet * alive)[:, None]
    rgb += c["icing"] * (whole * icing * (0.42 + 0.45 * h.level) * (1 - 0.4 * calm) * quiet * alive)[:, None]

    # --- the cut slices: layers of raspberry and dark sponge ---------------------------------------------
    if eating:
        slide = 0.55 * drop_
        cut = (drop_ >= 0.03) & (st["out"] > 0.10 + slide)  # a dark gap opens either side of it
        flow = 0.18 * np.sin(np.pi * st["beat"] / 2) * (storey % 2 * 2 - 1) if second or scene == 2 else 0.0
        layer = (yy + flow + 0.25 * wob * x) / (0.44 if scene != 1 else 0.62) % 1
        jam, cream = layer < 0.42, (layer > 0.62) & (layer < 0.76)
        fresh = (st["slice"] == st["next"]) | second & (st["slice"] == (st["next"] + 2) % 4)
        power = np.where(fresh, 0.80 + 0.50 * h.level, 0.42) * alive
        rgb += c["jam"] * (cut * jam * power)[:, None]
        rgb += c["icing"] * (cut * cream * power * 0.8)[:, None]
        rgb += c["sponge"] * (cut & ~jam & ~cream)[:, None] * 0.8

    # --- the blade: a thin upright sheet as tall as the cube --------------------------------------------
    st["think"] += beats / 16
    show = 0.0
    if eating:
        if st["cut"] < 2.0:  # falls through the cake from above, along one side of the slice
            edge = 1.45 - 5.5 * st["cut"]  # its point is on the floor in half a beat
            keen = fresh & (st["out"] > 0.9) & (y > edge) & (y < edge + 4.2 - 1.2 * st["cut"])
            rgb[keen] = 0
            fade = np.clip(2.0 - st["cut"], 0, 1)
            rgb += c["blade"] * (keen * 1.15)[:, None]
            # the flash runs off its edge, out along the plates
            ring = np.abs(np.hypot(x, z) - 0.2 - 1.9 * st["cut"]) < 0.10 + 0.2 * (st["cut"] < 0.5)
            rgb += c["icing"] * (ring * (y < -0.9) * fade * (1.2 if s.since < 3 else 0.7))[:, None]
    elif s.opened >= 24 or s.drops or calm > 0.5:
        # It leans over the tower, thinks, tries another angle
        show = 0.55 + 0.35 * np.clip(1 - s.togo / 16, 0, 1)
        turn = 0.9 * np.sin(6.283 * st["think"] / 2) + 0.4 * np.sin(6.283 * st["think"] / 3)
        tip = 0.40 * np.sin(6.283 * st["think"] / 1.5) * np.clip(s.togo / 16, 0, 1)
        gap = np.cos(turn) * x + np.sin(turn) * z - tip * (y + 1.35) - 0.15
        keen = np.abs(gap) < 0.075
        shine = 0.65 + 0.35 * np.sin(4 * y - 6.283 * st["think"] * 4)
        rgb[keen] *= 0.1
        rgb += c["blade"] * (keen * show * shine * alive * s.hero_light / max(s.light, 0.05) if s.light > 0.05 else keen * show * shine * alive)[:, None]
    rgb *= max(s.light, 0.0)
    if s.light <= 0.05 and not eating and show:  # the last thing you see is the knife
        rgb += c["blade"] * (keen * 0.7 * s.hero_light * alive)[:, None]
