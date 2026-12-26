"""The little wooden weather house. The two front posts are its doors. An amber woman in a wide skirt comes
out when it's fair and a pewter man under his umbrella when it rains, both fixed to one bar along the
floor, so as one swings out the other swings in, every four bars, with the weather changing over them.
Each lead note is a bead of sun or a raindrop, and the figure who's out nods to it. The drop jams the bar
halfway: both stand in their doorways, half the house in slanting sun and half in drizzle, trembling.
Then it comes unstuck and they swing back as ever, or the whole house slowly turns on its shelf. Next time
it jams she's the one in the rain."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Creatures of Habit", "artist": "dBridge", "bpm": 172.0, "seconds": 468}
SWATCHES = {"amber": "#ff7a0a", "straw": "#ffc02e", "pewter": "#3c70b8", "rain": "#b9d4ea", "wood": "#a8390c",
            "lamp": "#fff0cf"}
DOOR = np.pi / 4


def setup(cube):
    at, p = Place(cube), np.asarray(cube.xyz, np.float32)
    x, y, z = p.T
    # rays of a sun sitting above the back left corner, counted round the line to the middle
    sun = np.array([-1.7, 1.9, -1.0], np.float32)
    aim = -sun / np.linalg.norm(sun)
    side = np.cross(aim, [0, 1, 0])
    side /= np.linalg.norm(side)
    over = np.cross(side, aim)
    off = p - sun
    gable = np.abs(y - (1.42 - 0.78 * np.abs(x))) < 0.13                    # the roof line, front and back
    return {"hero": Hero("lead", 300, 1150), "score": Score(), "at": at, "lane": at.lane.astype(np.float32), "x": x, "y": y, "z": z,
            "turn": np.arctan2(z, x).astype(np.float32), "gable": (gable & (np.abs(z) > 1.0)).astype(np.float32),
            "ray": (np.arctan2(off @ over, off @ side) / (2 * np.pi)).astype(np.float32),
            "far": np.linalg.norm(off, axis=1).astype(np.float32), "floor": y < -1.0, "roof": y > 1.0,
            "pace": (0.75 + 0.5 * at.lane).astype(np.float32), "drops": [], "beads": [],
            "swing": 1.0, "speed": 0.0, "clock": 0.0, "fall": 0.0, "nod": 0.0, "house": 0.0, "knock": 0.0}


def paint(rgb, tone, light, hide=0.0):
    i = np.flatnonzero(light > 0.004)
    if len(i):
        v = light[i, None].astype(np.float32)
        rgb[i] = rgb[i] * (1 - hide * np.minimum(v, 1)) + tone * v


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["drops"].clear(), st["beads"].clear()
        st.update(swing=1.0, speed=0.0, clock=0.0, house=0.0, knock=0.0)
    if s.drop:
        st.update(clock=0.0, knock=1.0, speed=0.0, swing=0.0, house=0.0)
        st["drops"].clear(), st["beads"].clear()
    st["clock"] += beats
    st["fall"] += beats * (0.30 + 0.12 * s.storm)
    st["knock"] *= np.exp(-beats / 3.0)
    st["nod"] *= np.exp(-beats / 0.7)
    alive = 0.12 + 0.88 * min(1.0, 3 * f.energy)
    big = float(np.clip((s.storm - 0.36) / 0.2, 0, 1))
    scene = s.scene % 5 if s.drops else 1

    # --- the bar: a heavy pendulum between fair (1) and rain (-1)
    jam = big > 0.3 and scene == 0 and s.drops > 0
    every = 4 if scene == 3 and big > 0.5 else 32 if s.calm > 8 else 16
    goal = 0.0 if jam else 1.0 if int(st["clock"] // every) % 2 == 0 else -1.0
    left = min(beats, 1.0)
    stiff = 1.1 if every == 4 else 0.22                                    # beats, not seconds
    st["speed"] += ((goal - st["swing"]) * stiff - st["speed"] * 0.62 * stiff**0.5) * left
    st["swing"] = float(np.clip(st["swing"] + st["speed"] * left, -1.25, 1.25))
    shake = 0.05 * np.sin(st["clock"] * 2 * np.pi * 2) * ear.thump if jam else 0.0
    swing = st["swing"] + shake
    if scene == 2 and big > 0.5:
        st["house"] += beats / 32                                          # once round on the shelf
    else:
        st["house"] += (round(st["house"]) - st["house"]) * (1 - np.exp(-beats / 2))
    woman = 3 * DOOR - 2 * DOOR * swing + 2 * np.pi * st["house"]
    man = woman - 2 * DOOR

    def beside(where):                                                    # metres round the house from there
        return ((st["turn"] - float(where - np.pi)) % (2 * np.pi) - np.pi) * 1.75

    y = st["y"]
    hers, his = beside(woman), beside(man)

    # --- the weather
    fair = float(np.clip(0.5 + 0.5 * swing, 0, 1))
    if jam:
        half = st["x"] < 0 if s.drops % 2 else st["x"] >= 0                # his weather and hers, a hard seam
        sunny, wet = half.astype(np.float32), (~half).astype(np.float32)
    else:
        sunny, wet = fair**2, (1 - fair) ** 2
    calm = 1 - min(1.0, 1.4 * s.drive)
    beam = np.abs((st["ray"] * 9 + float(st["clock"]) / 48) % 1.0 - 0.5) < 0.12
    long = st["far"] < 1.9 + 3.6 * big + 0.8 * s.drive
    paint(rgb, c["straw"], beam * long * sunny * alive * (0.09 + 0.46 * big + 0.12 * ear.rumble * big))
    lane = st["lane"]
    streak = (y / 1.7 + float(st["fall"]) * st["pace"] + lane * 7) % 1.0
    many = lane < 0.20 + 0.36 * big - 0.12 * calm
    line = np.where(st["at"].post, streak < 0.20, streak < 0.11)
    paint(rgb, c["rain"], line * many * wet * alive * (0.20 + 0.45 * big))
    # a note is a bead of sun rolling out along the roof, or a drop landing in a ring on the floor
    if h.note:
        st["nod"] = 1.0
        spot = (h.pitch * 2 - 1) * 1.1
        if fair > 0.5 and not jam or jam and len(st["beads"]) <= len(st["drops"]):
            st["beads"] = st["beads"][-3:] + [[0.0, spot]]
        else:
            st["drops"] = st["drops"][-3:] + [[0.0, spot]]
    for one in st["beads"]:
        one[0] += beats
    for one in st["drops"]:
        one[0] += beats
    st["beads"] = [o for o in st["beads"] if o[0] < 4]
    st["drops"] = [o for o in st["drops"] if o[0] < 4]
    rgb *= 1 - 0.4 * h.shine

    # --- the house: a gable and the bar they stand on
    paint(rgb, c["wood"], st["gable"] * alive * (0.26 + 0.24 * ear.rumble * s.drive))
    if st["knock"] > 0.02:                                                # clunk
        paint(rgb, c["lamp"], st["gable"] * st["knock"], 0.8)
    bar = st["floor"] & (hers < 0) & (his > 0)
    paint(rgb, c["wood"], bar * alive * (0.5 + 0.5 * st["knock"]), 0.6)
    rgb *= s.light

    for age, spot in st["beads"]:
        gap = np.abs(st["x"] - spot - 0.25 * age * np.sign(spot + 0.01))
        paint(rgb, c["lamp"], ((gap < 0.17) & st["roof"]) * np.exp(-age / 1.1) * alive * s.hero_light, 0.9)
    for age, spot in st["drops"]:
        ring = np.abs(np.hypot(st["x"] - spot, st["z"] - 1.2) - 0.15 - 0.75 * age)
        paint(rgb, c["rain"], ((ring < 0.13) & st["floor"]) * np.exp(-age / 1.1) * alive * s.hero_light, 0.9)

    # --- the two of them. Whoever is out at the front is lit, whoever is in is a shadow
    nod = float(0.10 * st["nod"])
    glow = (0.62 + 0.26 * st["nod"] + 0.30 * st["knock"]) * alive * s.hero_light
    turning = 2 * np.pi * st["house"]
    out = [0.10 + 0.90 * float(np.clip(0.75 + 1.1 * np.sin(a - turning), 0, 1)) for a in (woman, man)]
    wide = np.abs(hers)
    skirt = 0.24 + 0.62 * np.clip((-0.35 - y) / 0.75, 0, 1)
    her = (wide < skirt) & (y < 0.42) | (wide < 0.24) & (np.abs(y - 0.78 + nod) < 0.17)
    paint(rgb, c["amber"], her * glow * out[0], 1.0)
    paint(rgb, c["lamp"], ((wide < skirt) & (np.abs(y + 0.02) < 0.06)) * glow * out[0] * 0.8, 1.0)     # apron string
    wide = np.abs(his)
    him = (wide < 0.24) & ((y < 0.22) | (np.abs(y - 0.58 + nod) < 0.17))
    dome = (y > 1.0 + 0.5 * np.maximum(wide - 0.75, 0)) & (wide < 1.05)
    paint(rgb, c["pewter"], him * glow * out[1], 1.0)
    paint(rgb, c["pewter"], dome * glow * out[1] * (0.45 + 0.55 * (wide * 2.86 % 1.0 < 0.72)), 1.0)
    np.minimum(rgb, 1.0, out=rgb)
