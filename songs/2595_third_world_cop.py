"""The red seam. A yard in Kingston with no streetlight working: all you can make out of the policeman is
the scarlet stripe down his trouser leg, dead straight on one front post. Every bar it's on the other one.

The kick scatters low khaki shapes along the floor, the snare slams a crate lid down the posts and a gold
tooth glints in one corner. On the drop he turns side on: two stripes and a wide black stance as big as the
front face, legs snapping shut and open with the bass, and a lemon torch beam kicked flat across the floor.
Whoever it catches turns gold. Then he walks the yard, the torch climbs to the roof and looks down, and he
turns on his heel. The second drop has two torches that cross. In a breakdown one thin seam waits and breathes.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Third World Cop", "artist": "Ivy Lab", "bpm": 174, "seconds": 277}
SWATCHES = {"seam": "#ff0c14", "khaki": "#8c7424", "gold": "#ffa310", "torch": "#f2ff2e"}
FOLK = 7
# Where the torch points, in turns of the half circle over the floor: 0 is flat right, 1 flat left
LOOKS = (0.03, 0.97, 0.25, 0.97, 0.03, 0.75, 0.5, 0.03)


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    front = np.where(z > 0.7, 1.0, np.where(z < -0.7, 0.45, 0.0)).astype(np.float32)
    side = np.where(z > 0.7, 1.0, np.where((z > -0.1) & (y < 0), 0.6, 0.0)).astype(np.float32)  # the torch also spills on the side rails
    post = (np.abs(x) > 0.7) & (np.abs(z) > 0.7)
    low = np.arctan2(y + 0.86, x) / np.pi
    high = np.arctan2(0.86 - y, x) / np.pi
    # The floor rail sits level with the torch, so it belongs to whichever flat side it's on
    low = np.where(y < -0.7, np.where(x > 0, 0.03, 0.97), low).astype(np.float32)
    high = np.where(y > 0.7, np.where(x > 0, 0.03, 0.97), high).astype(np.float32)
    corners = [(at.near == c) & (at.gaps[:, c] < 0.24) for c in (7, 1, 3, 5)]  # front ones, crossing over
    return {
        "hero": Hero("bass", 45, 260), "score": Score(), "x": x, "y": y, "z": z, "ax": np.abs(x), "front": front,
        "side": side, "post": post, "seam": post & (np.abs(x) > 0.9), "low": low, "high": high,
        "around": at.around.astype(np.float32), "corners": corners, "floor": (y < -0.7).astype(np.float32),
        "fp": [post & (x < 0) & (z > 0), post & (x > 0) & (z > 0)], "bp": [post & (x > 0) & (z < 0), post & (x < 0) & (z < 0)],
        "spot": np.arange(FOLK) / FOLK + 0.06, "run": np.zeros(FOLK), "tall": 0.35 + 0.65 * cube.rng.random(FOLK),
        "kick": 0.0, "snare": 0.0, "bass": 0.0, "lid": 1.0, "wide": 0.86, "aim": 0.03, "look": 0, "step": 0,
        "tooth": 0, "beats": 0, "face": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    x, y, front = st["x"], st["y"], st["front"]
    alive, drive, storm = min(1.0, 3 * f.energy), s.drive, s.storm
    scene, second = s.scene % 4, s.drops >= 2
    if f.discontinuity:
        st.update(kick=0.0, snare=0.0, bass=0.0, wide=0.86, lid=1.0)

    st["kick"] = 1.0 if ear.kick else st["kick"] * np.exp(-beats / 0.8)
    st["snare"] = 1.0 if ear.snap else st["snare"] * np.exp(-beats / 0.9)
    st["bass"] = 1.0 if h.note else st["bass"] * np.exp(-beats / 0.9)
    if ear.beat:
        st["beats"] += 1
        if st["beats"] % 4 == 0:
            st["step"] ^= 1
    if ear.kick:  # they scatter
        st["run"] = f.cube.rng.uniform(0.05, 0.16, FOLK) * f.cube.rng.choice([-1, 1], FOLK)
    if ear.snap and st["lid"] > 0.6:
        st["lid"], st["tooth"] = 0.0, (st["tooth"] + 1) % 4
    if h.note or s.drop:
        st["look"] = 0 if s.drop else st["look"] + 1
        st["wide"] = 0.12 if h.note and not s.drop else 0.86
    st["lid"] = min(1.0, st["lid"] + beats / 1.5)
    st["wide"] += (0.86 - st["wide"]) * (1 - np.exp(-beats / 0.35))
    st["aim"] += (LOOKS[st["look"] % len(LOOKS)] - st["aim"]) * (1 - np.exp(-beats / 0.14))
    st["spot"] = (st["spot"] + st["run"] * beats) % 1.0
    st["run"] = st["run"] * np.exp(-beats / 0.8)
    build = np.clip(s.togo / 4, 0.15, 1.0)  # the yard empties in the last bar before a drop

    # The torch first, since it decides who's caught
    caught = np.zeros_like(x)
    if storm > 0.05:
        ang = st["high"] if scene == 2 else st["low"]
        half = 0.13 + 0.05 * st["bass"]
        caught = np.clip((half - np.abs(ang - st["aim"])) * 30, 0, 1)
        if second or scene == 3:
            caught = np.maximum(caught, np.clip((half - np.abs(ang - 1 + st["aim"])) * 30, 0, 1))
        caught = caught * st["side"] * storm
        rgb += (caught * (0.62 + 0.38 * st["bass"]))[:, None] * c["torch"]

    # People, low down. A kick makes them jump up
    folk = np.zeros_like(x)
    for i in range(FOLK):
        off = np.abs((st["around"] - st["spot"][i] + 0.5) % 1.0 - 0.5)
        top = -0.72 + (0.35 + 1.0 * st["kick"] * drive) * st["tall"][i]
        folk = np.maximum(folk, (off < 0.036) & (y < top))
    rgb += (folk * (1 - caught) * alive * (0.35 + 0.65 * drive * (0.4 + 0.6 * st["kick"])))[:, None] * c["khaki"]
    rgb += (folk * caught * 0.9)[:, None] * c["gold"]
    rgb += (st["floor"] * (1 - folk) * (1 - caught) * alive * (front > 0.5) * 0.45 * drive * np.clip(2 * st["kick"] - 1, 0, 1))[:, None] * c["khaki"]

    # The crate lid falls down the posts and lands, then it's lifted again
    if drive > 0.1:
        fall = st["lid"]
        where = 0.86 - 1.45 * min(1.0, fall / 0.22) if fall < 0.5 else -0.59 + 1.45 * (fall - 0.5) / 0.5
        lid = (np.abs(y - where) < 0.15) & (front > 0.5 if fall > 0.4 else front > 0)
        rgb += (lid * (1 - caught) * drive * front * (0.75 * st["snare"] + 0.4 * (fall < 0.97)))[:, None] * (0.5 * c["khaki"] + 0.5 * c["gold"])
        tooth = st["corners"][st["tooth"]]
        rgb[tooth] += c["gold"] * (1.2 * st["snare"] * drive)
    rgb *= s.light * build

    # The seam, last and on top
    glow = alive * (0.55 + 0.45 * max(st["bass"], h.level))
    if storm > 0.4:
        if scene == 1:  # he walks the yard, a post for every bass note
            leg = st["look"] % 2
            red = 1.0 * st["fp"][leg] + 0.7 * st["bp"][leg] + 0.32 * st["fp"][1 - leg]
        elif scene == 3:  # turns on his heel: the stance sweeps through the cube
            st["face"] += beats * np.pi / 8
            a = np.cos(st["face"]) * x + np.sin(st["face"]) * st["z"]
            red = np.maximum(np.clip((0.17 - np.abs(np.abs(a) - 0.86 * st["wide"] / 0.86)) * 25, 0, 1),
                             0.4 * st["seam"] * front)
        else:
            red = np.clip((0.17 - np.abs(st["ax"] - st["wide"])) * 25, 0, 1) * np.where(front > 0.5, 1.0, front * st["bass"])
            red = np.maximum(red, 0.4 * st["seam"] * front)  # where he stood a moment ago
        red = red * np.where(st["ax"] > 0.9, 1.0, np.clip(2.2 * st["bass"] - 0.3, 0, 1))  # the bass fills the stripe out
        rgb *= (1 - red)[:, None]
        rgb += (red * glow * s.hero_light)[:, None] * c["seam"] * 1.1
    else:
        leg = st["step"]
        whole = st["fp"][leg] if drive > 0.5 else st["fp"][leg] & st["seam"]
        red = 1.0 * whole + 0.55 * drive * st["bass"] * st["bp"][leg] + 0.3 * drive * (st["fp"][1 - leg] & st["seam"])
        rgb *= (1 - 0.9 * np.minimum(1, red))[:, None]
        rgb += (red * glow * s.hero_light * max(0.4, build))[:, None] * c["seam"]
