"""One enormous purple leaf hangs across the front of the cube, stem in the bottom left corner and tip in the top
right. Its two margins are the ways round the square, and orchid side veins climb both at once towards the tip. The
bass presses on it and the two loose corners curl over, showing a silver underside; the kick pushes sap up from the
stem and the snare lights every vein. It grows through the intro and stands half open in the breakdown. At the drop it
lets go of its stem and falls, one thick leaf after another sideslipping across the front, a lime stem trailing above
each and silver flashing beneath as it tips. Then it flaps along its
midrib, spins like a sycamore key and breaks into scraps that every snare blows back up. The second drop starts with
the spin, two leaves crossed.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Purple Foliage", "artist": "Posij", "bpm": 172.0, "seconds": 291}
SWATCHES = {"flesh": "#5a10b8", "orchid": "#d34dff", "silver": "#a8b2ff", "stem": "#a4ff3a"}
# 0 falling, 1 flapping, 2 spinning, 3 scraps
FIRST, AGAIN = (0, 1, 2, 3), (2, 3, 0, 1)


def setup(cube):
    x, y, z = np.clip(cube.xyz / 1.3, -1, 1).astype(np.float32).T
    lane = np.zeros(cube.n, np.float32)
    for run in cube.runs:
        lane[run] = cube.rng.random()
    # Along the midrib and out from it. Deeper lights hang back a little, so the leaf has a droop to it.
    along, out = (x + y) / 2, (x - y) / 2
    depth = np.where(z > 0.8, 1.0, np.where(z > -0.8, 0.10, 0.05)).astype(np.float32)
    return {"hero": Hero("bass"), "score": Score(), "x": x, "y": y, "z": z, "lane": lane, "along": along,
            "out": out, "wide": np.abs(out), "depth": depth, "deep": np.where(z > 0.8, 1.0, 0.24).astype(np.float32), "side": np.abs(z) <= 0.8, "rise": along + 0.5 * np.abs(out) - 0.10 * (1 - z),
            "clock": 0.0, "flow": 0.0, "sap": 9.0, "kick": 0.0, "snap": 0.0, "curl": 0.0, "grown": 0.35,
            "turn": 0.6, "goal": 0.6, "face": 1, "fall": 0.0,
            "usual": 0.5, "push": 0.0}


def paint(rgb, colour, light):
    rgb += colour * light.astype(np.float32)[:, None]


def hanging(rgb, st, c, power, veins, sap):
    """The whole leaf on its stem, as far as it has grown."""
    tip = -1.05 + 2.1 * st["grown"]
    here = np.clip((tip - st["along"]) * 14, 0, 1) * st["depth"] * power
    vein = (st["rise"] * 2.7 - st["flow"]) % 1.0 < 0.36
    over = np.clip((st["wide"] - (1.02 - 0.50 * st["curl"])) * 16, 0, 1)      # the part that's curled over
    paint(rgb, c["orchid"], here * (1 - over) * vein * veins)
    paint(rgb, c["orchid"], (st["along"] < tip) * st["side"] * vein * 0.7 * st["snap"] * power)   # the snare shakes the whole leaf
    paint(rgb, c["flesh"], here * (1 - over) * ~vein * (0.08 + 0.60 * st["kick"]))
    paint(rgb, c["silver"], here * over * (0.25 + 0.75 * st["curl"]))
    if sap < 1.4:
        front = np.clip(1 - np.abs(st["along"] + 1 - 2 * sap) * 5, 0, 1)
        paint(rgb, c["silver"], here * front * 0.9 * (1.4 - sap))
    paint(rgb, c["stem"], (st["along"] < -0.86) * st["depth"] * power * 0.9)


def falling(rgb, st, c, where, lean, power):
    """A leaf edge on: purple on top, silver beneath, tipping as it slips from side to side."""
    s, k = np.sin(lean), np.cos(lean)
    height = st["y"] * k + (st["x"] - 0.5 * s) * s + 0.18 * st["z"] * s - where
    along = st["x"] * k - st["y"] * s
    vein = (np.abs(along) * 3.0 + height * 1.5) % 1.0 < 0.45
    power = power * st["deep"]
    top = np.clip(height * 30, 0, 1) * np.clip((0.70 - height) * 30, 0, 1)
    under = np.clip(-height * 30, 0, 1) * np.clip((0.20 + 0.26 * abs(s) + height) * 30, 0, 1)
    rib = np.clip(1.5 - np.abs(height - 0.80) / 0.06, 0, 1)
    paint(rgb, c["stem"], rib * 1.1 * power)
    paint(rgb, c["orchid"], top * vein * 1.1 * power)
    paint(rgb, c["flesh"], top * ~vein * 0.75 * power)
    paint(rgb, c["silver"], under * (0.35 + 0.9 * abs(s)) * power)


def spinning(rgb, st, c, angle, power):
    """A leaf turning about the middle of the front: one half its face, the other its underside."""
    s, k = np.sin(angle), np.cos(angle)
    along, out = st["x"] * k + st["y"] * s, np.abs(st["y"] * k - st["x"] * s)
    blade = np.clip((0.75 - out) * 25, 0, 1) * st["deep"] * power
    rib = np.clip((0.15 - out) * 25, 0, 1) * st["deep"] * power
    paint(rgb, c["stem"], rib * 1.1)
    blade = blade - rib
    vein = (np.abs(along) * 2.5 + out * 2.5 - st["flow"]) % 1.0 < 0.6
    paint(rgb, c["orchid"], blade * (along > 0) * np.where(vein, 1.15, 0.20))
    paint(rgb, c["silver"], blade * (along <= 0) * np.where(vein, 0.75 + 0.4 * st["curl"], 0.06))


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    b = 0.0 if f.freeze else f.dt / s.span
    way = -1 if f.reverse else 1
    if f.discontinuity:
        st["kick"] = st["snap"] = st["curl"] = 0.0
        st["sap"] = 9.0
    alive = min(1.0, 3 * f.energy)
    busy = s.drive > 0.4
    show = s.storm > 0.4 and s.drops > 0
    st["clock"] += b
    st["sap"] += b / 1.6
    st["kick"] *= np.exp(-b / 0.4)
    st["snap"] *= np.exp(-b / 0.45)
    if s.drop:
        st["clock"] = st["fall"] = 0.0
    if (s.ear.kick or s.ear.beat) and busy:
        if st["kick"] < 0.4:
            st["sap"] = 0.0
            st["goal"] += way * np.pi / 4
        st["kick"] = 1.0
    if s.ear.snap and busy and st["snap"] < 0.4:
        st["snap"] = 1.0
        st["face"] = -st["face"]
    # A new bass note, or one swelling past how loud it's been lately, presses. A steady drone lets go again.
    st["push"] = 1.0 if h.note else st["push"] * np.exp(-b / 0.5)
    st["usual"] += (h.level - st["usual"]) * (1 - np.exp(-b / 3))
    press = min(1.0, 0.75 * st["push"] + 2.0 * max(0.0, h.level - st["usual"])) * (1.0 if busy else 0.5)
    st["curl"] += (press - st["curl"]) * (1 - np.exp(-b / (0.12 if press > st["curl"] else 0.45)))
    st["flow"] += way * b * (0.12 + 0.38 * s.drive)
    st["turn"] += (st["goal"] - st["turn"]) * (1 - np.exp(-b / 0.25))
    # It opens a little more with every bar of the intro, and half closes when the drums go away
    goal = min(1.0, 0.5 + s.opened / 64) if busy else 0.62 + 0.10 * np.sin(st["clock"] * np.pi / 8)
    st["grown"] += (goal - st["grown"]) * (1 - np.exp(-b / 4))

    if not show:
        veins = 0.62 + 0.45 * st["snap"] if busy else 0.55 + 0.35 * h.level
        hanging(rgb, st, c, alive, veins, st["sap"] if busy else 9.0)
        rgb *= np.float32(s.light)
        return

    again = s.drops > 1
    scene = (AGAIN if again and s.drops % 2 == 0 else FIRST)[int(s.scene) % 4]
    power = alive * (0.9 + 0.35 * st["kick"])
    if s.since < 4:                                    # the stem snaps: veins blaze from tip to stem as it goes
        st["grown"] = 1.0
        left = np.clip(1 - s.since / 4, 0, 1)
        vein = (st["rise"] * 2.7 + s.since) % 1.0 < 0.5
        paint(rgb, c["orchid"], vein * (st["along"] < 1.1 - 2.2 * (1 - left)) * st["depth"] * 1.3 * alive)
    if scene == 0:
        st["fall"] += way * b / (6 if again else 8) * (0.8 + 0.6 * st["kick"])
        count = 2
        for i in range(count):
            part = (st["fall"] + i / count) % 1.0
            lean = 0.85 * np.sin(2 * np.pi * (st["clock"] / 4 + i / count))
            falling(rgb, st, c, 1.45 - 2.9 * part, lean, power)
    elif scene == 1:                                   # it flaps along the midrib, over on every snare
        reach = 0.62 + 0.38 * max(st["kick"], st["snap"])
        lit = np.clip((reach - st["wide"]) * 20, 0, 1) * st["deep"] * alive
        paint(rgb, c["stem"], (st["wide"] < 0.16) * st["deep"] * (0.6 + 0.5 * st["kick"]) * alive)  # the midrib it hinges on
        lit = lit * (st["wide"] >= 0.16)
        near = st["out"] * st["face"] > 0
        vein = (st["rise"] * 2.7 - st["flow"] * 2) % 1.0 < 0.62
        paint(rgb, c["orchid"], lit * near * np.where(vein, 1.2, 0.14))
        paint(rgb, c["silver"], lit * ~near * np.where(vein, 0.55 + 0.6 * st["snap"], 0.06))
        rim = (np.abs(st["wide"] - reach) < 0.07) * st["depth"]
        paint(rgb, c["silver"], rim * (0.4 + h.level) * alive)
    elif scene == 2:
        spinning(rgb, st, c, st["turn"], power)
        if again:
            spinning(rgb, st, c, -st["turn"] + np.pi / 2, power * 0.75)
    else:                                              # scraps: down on their own, up on a snare
        st["fall"] += way * b * (0.35 - 1.5 * st["snap"])
        lane = st["lane"]
        place = ((st["y"] + 0.35 * st["x"]) * (0.7 + 0.3 * lane) + st["fall"] + 7 * lane) % 1.0
        scrap = (place < 0.52 + 0.15 * st["kick"]) * st["deep"] * power
        kind = (lane * 97) % 1.0
        paint(rgb, c["orchid"], scrap * (kind < 0.45) * 1.1)
        paint(rgb, c["flesh"], scrap * ((kind >= 0.45) & (kind < 0.75)) * 1.2)
        paint(rgb, c["silver"], scrap * ((kind >= 0.75) & (kind < 0.88)) * (0.45 + 0.6 * st["curl"]))
        paint(rgb, c["stem"], scrap * (kind >= 0.88) * 1.1)
    # The bass still presses on the two loose corners, whatever the leaf is doing
    fold = np.clip((st["wide"] - (1.02 - 0.34 * st["curl"])) * 16, 0, 1) * (st["z"] > 0.8)
    paint(rgb, c["silver"], fold * 0.9 * st["curl"] * alive)
    rgb *= np.float32(s.light)
