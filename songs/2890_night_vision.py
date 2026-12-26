"""How an eye goes over to the dark, on a fruit barrow at sunset. Left, big scarlet apples outshine everything;
right, small plums and leaves look dull. Kicks roll the apples along, snares roll the plums back the other way.
A low gold sun slides down the front, and as it goes the two trade places: reds sink through brown to black
while plums and leaves come up a strange silver blue. At the drop colour is gone. The frame stands there finely
drawn in moonlit pewter, and black apples with bright skins roll through it, swelling with the kick. The second
night is nearly over: the first red comes back on the skins.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Technimatic - Night Vision", "artist": "", "bpm": 175.0, "seconds": 316}
SWATCHES = {"apple": "#ff1408", "rot": "#5a1c00", "plum": "#2a3cff", "silver": "#a8c4ff", "leaf": "#28d08a",
            "pewter": "#8fa3bd", "moon": "#f2f6ff", "sun": "#ffae30"}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    axis = np.abs(cube.xyz).argmin(axis=1)
    along = np.where(g.corner, y, np.take_along_axis(np.asarray(cube.xyz), axis[:, None], 1)[:, 0]) + 3.0
    tall = np.abs(y) > np.abs(x)
    loop = np.where(tall, np.where(y > 0, (x + 1) / 2, 2 + (1 - x) / 2), np.where(x > 0, 1 + (1 - y) / 2, 3 + (1 + y) / 2)) % 4
    comb = np.zeros(cube.n)
    for part in cube.runs:  # a fine engraver's line: three lights on, four off
        comb[part] = np.arange(part.stop - part.start) % 7 < 3
    front = np.where(z > 0.75, 1.0, np.where(z > -0.75, 0.75, 0.5))
    st = {
        "hero": Hero("bass"), "score": Score(), "y": y, "x": x, "along": along, "loop": loop, "comb": comb,
        "front": front, "face": np.where(z > 0.75, 1.0, 0.0), "left": np.where(x < 0, 1.0, 0.0),
        "turn": np.arctan2(x, y), "top": np.where((z > 0.75) & (y > 0.86), 1.0, 0.0),
        "day": 0.0, "roll": 0.0, "roll_to": 0.0, "back": 0.0, "back_to": 0.0, "kick": 0.0, "snap": 0.0,
        "pos": 0.0, "push": 0.0, "moon": 0.0,
    }
    return {k: v.astype(np.float32) if isinstance(v, np.ndarray) else v for k, v in st.items()}


def fruit(along, shift, pitch, size):
    """Hard-edged fruit in a row. ``size`` is the share of the row that is fruit."""
    u = along / pitch + float(shift)
    n = np.floor(u)
    return np.clip((size / 2 - np.abs(u - n - 0.5)) / 0.05 + 0.5, 0, 1), n


def render(f, rgb):
    st, c, a, dt = f.state, f.colour, f.audio, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, y, front = s.ear, st["y"], st["front"]
    beats = dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["day"] = 0.0
    storm = s.storm > 0.6
    hold = float(np.clip(s.togo / 6, 0, 1))

    if ear.kick:
        st["kick"], st["push"] = 1.0, 1.0
        st["roll_to"] += 0.5
    if ear.snap:
        st["snap"] = 1.0
        st["back_to"] -= 0.5
    st["kick"] *= np.exp(-beats / 0.6)
    st["snap"] *= np.exp(-beats / 0.6)
    st["push"] *= np.exp(-beats / 0.5)
    st["roll"] += (st["roll_to"] - st["roll"]) * (1 - np.exp(-beats / 0.16)) + 0.02 * beats
    st["back"] += (st["back_to"] - st["back"]) * (1 - np.exp(-beats / 0.16)) - 0.02 * beats
    kick, snap = st["kick"], st["snap"]

    # The day only passes while there's no drop, and is always over when one is near
    if storm:
        st["day"] = 0.0 if s.since > 4 else st["day"]
    else:
        st["day"] = min(1.0, st["day"] + beats / 110)
        if s.togo < 24:
            st["day"] += (1 - st["day"]) * (1 - np.exp(-beats / 7))
    dusk = st["day"]

    if not storm:
        busy = 0.35 + 0.65 * s.drive
        # Apples, all the way round, but the ones behind only when they're rolling
        near = np.maximum(st["face"], front * (0.05 + 0.8 * kick * busy))
        ripe = (1 - dusk) ** 1.3
        ball, n = fruit(st["along"], st["roll"], 0.56, (0.46 + 0.32 * kick * busy) * (0.5 + 0.5 * hold))
        red = c["apple"] * ripe + c["rot"] * (0.9 * np.sin(np.pi * min(1, dusk * 1.15)) if dusk < 0.87 else 0)
        glow = ball * st["left"] * near * alive * (0.62 + 0.38 * kick)
        rgb += glow[:, None] * red
        # Plums and leaves, dull by day and lit from inside by night
        near = np.maximum(st["face"], front * (0.05 + 0.9 * snap * busy))
        ball, n = fruit(st["along"], st["back"], 0.27, (0.42 + 0.32 * snap * busy) * (0.35 + 0.65 * hold))
        leaf = n % 3 == 1
        night = 0.22 + 0.78 * dusk ** 1.2
        side = np.maximum(1 - st["left"], np.clip(dusk * 1.6 - 0.8, 0, 1) * (n % 2 == 0))  # they spread as the apples go
        glow = ball * side * near * alive * night * (0.65 + 0.35 * snap)
        blue = c["plum"] * (1 - 0.65 * dusk) + c["silver"] * 0.65 * dusk
        rgb += (glow * ~leaf)[:, None] * blue
        rgb += (glow * leaf)[:, None] * (c["leaf"] * (0.6 + 0.4 * dusk))
        # The sun, a hard gold bar going down the front
        level = 1.0 - 2.1 * dusk
        sun = st["face"] * np.clip((0.13 + 0.05 * h.level - np.abs(y - level)) / 0.03, 0, 1) * (1 - 0.6 * dusk)
        rgb *= (1 - 0.8 * sun)[:, None]
        rgb += (sun * alive * hold)[:, None] * c["sun"]
    else:
        scene, dawn = s.scene % 4, s.drops > 1
        # Pewter: every line of the frame, finely drawn, with moonlight moving over it
        st["push"] = min(1.0, st["push"])
        st["pos"] += beats * (0.10 + 0.42 * st["push"])
        st["moon"] += beats / 8
        pos, loop = st["pos"], st["loop"]
        sheen = np.cos(st["turn"] - float(TAU * st["moon"] / 2)) > 0.35
        metal = st["comb"] * (st["face"] * 0.45 + front * (0.05 + 0.5 * sheen + 0.2 * snap))
        if scene == 3:  # the barrow wheel: the drawing breaks into turning spokes
            metal = metal * (np.sin(5 * st["turn"] - float(pos * TAU / 2)) > -0.35) * 1.15
        count, size = ((3, 0.22), (4, 0.17), (2, 0.40), (4, 0.15))[scene]
        size = size * (0.8 + 0.55 * kick + 0.25 * h.level)
        spots = [(pos + 4 * i / count) for i in range(count)]
        if scene in (1, 3):  # every other one rolls the other way
            spots = [p if i % 2 else -1.0 * pos + 4 * i / count for i, p in enumerate(spots)]
        gap = np.full(len(y), 9.0, np.float32)
        for p in spots:
            gap = np.minimum(gap, np.abs((loop - float(p) + 2) % 4 - 2))
        hole = np.clip((gap - size) / 0.015, 0, 1)
        skin = np.clip(1.4 - np.abs(gap - size - 0.035) / 0.04, 0, 1) * front
        rgb += (metal * hole * alive)[:, None] * c["pewter"]
        tint = 0.35 * c["moon"] + 0.9 * c["apple"] if dawn else c["silver"]
        rgb *= (1 - 0.7 * skin)[:, None]
        rgb += (skin * alive * (0.65 + 0.35 * kick))[:, None] * np.minimum(1, tint)
        # Snare: plum light flares up from the bottom of the front and is gone
        flare = st["face"] * (y < -1.0 + 1.3 * snap) * snap
        rgb += (flare * 0.7 * alive)[:, None] * (c["leaf"] if scene % 2 else c["plum"])
        # The moon itself, sliding along the top of the front
        at = float((st["moon"] / 4 % 1) * 2.4 - 1.2)
        rgb += (st["top"] * (np.abs(st["x"] - at) < 0.16) * alive)[:, None] * c["moon"]
    rgb *= max(s.light, 0.3 * s.hero_light if not storm else 0)
    np.minimum(rgb, 1, out=rgb)
