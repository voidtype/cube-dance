"""A bronze bell swings in a glass jar while the air is pumped out.

The bell is a wedge of bronze light hung from the middle of the top rail, thrown from post to post across
the front. Each snare is a stroke: rings leave the lip and light the pale blue glass where they cross it.
As the air goes the rings reach less and less far and the glass goes out, until the bell swings in silence.
The drop cracks a front corner. Every unheard stroke arrives in one stack of rings and air howls in behind it.
Then the bell gets a twin, swings right over the top, and the glass breaks into tumbling shards.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Infinity's Silence", "artist": "ShockOne", "bpm": 175.0, "seconds": 362}
SWATCHES = {"bronze": "#ff8420", "lip": "#ffe0a8", "glass": "#78c4ff", "deep": "#0c3cc8", "verdigris": "#28d8a0"}


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T.astype(np.float32)
    front = z > 1.0
    twin = np.where(z > 0, 1.0, -1.0)  # the back half swings the other way
    pane = np.floor((x + 1.4) / 0.34) + 9 * np.floor((y + 1.4) / 0.34) + 81 * np.floor((z + 1.4) / 0.34)
    return {
        "hero": Hero("lead", 330, 1100), "score": Score(), "at": at,
        "x": x, "y": y, "z": z, "front": front, "depth": np.where(front, 1.0, np.where(z > 0, 0.6, 0.4)),
        "hung": np.arctan2(x * twin, 1.38 - y), "hub": np.arctan2(x * twin, -y),
        "crack": np.linalg.norm(cube.xyz - np.array([1.3, -1.3, 1.3]), axis=1).astype(np.float32),
        "pane": pane.astype(int) % 997, "shards": cube.rng.random((16, 997)).astype(np.float32),
        "swing": 0.0, "air": 1.0, "unheard": 0, "rings": [], "notes": [], "ring": 0.0, "thud": 9.0,
        "howl": 0.0, "blow": 0.0, "burst": 0.0, "fresh": 9.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["rings"].clear(), st["notes"].clear()
        st.update(air=1.0, unheard=0, thud=9.0, burst=0.0, howl=0.0)
    x, y, front, depth = st["x"], st["y"], st["front"], st["depth"]
    alive = min(1.0, 3 * f.energy)
    storm, drive = s.storm, s.drive
    hold = float(np.clip(s.togo / 10, 0, 1)) if s.togo < 90 else 1.0  # the last bars before a drop
    scene = (s.scene + max(0, s.drops - 1)) % 4 if storm > 0.6 else 0

    # --- the pump -----------------------------------------------------------------
    if storm > 0.6:
        goal, rate = 1.0, 2.0
    elif drive > 0.5:
        goal, rate = 0.45, 40.0
    else:
        goal, rate = 0.0, 24.0
    if hold < 1:
        goal, rate = 0.0, 3.0
    st["air"] += (goal - st["air"]) * (1 - np.exp(-beats / rate))
    air = st["air"]

    # --- the bell -----------------------------------------------------------------
    pace = 0.5 if storm > 0.6 or drive > 0.5 else 0.25  # swings a beat
    st["swing"] += beats * pace
    if ear.beat:  # lean gently towards arriving on the beat
        off = (st["swing"] / pace + 0.5) % 1.0 - 0.5
        st["swing"] -= 0.25 * off * pace
    over = scene == 2
    if over:
        theta = st["swing"] * np.pi
        gap = np.abs((st["hub"] - theta + np.pi) % (2 * np.pi) - np.pi)
        edge = 0.42
    else:
        theta = 1.15 * np.cos(np.pi * st["swing"]) * (0.75 + 0.25 * max(drive, storm))
        side = 1.0 if scene != 1 else np.where(st["z"] > 1.0, 1.0, -1.0)
        gap = np.abs(st["hung"] - theta * side)
        if scene == 1:  # the twin crosses it on the same front face
            gap = np.minimum(gap, np.abs(st["hung"] + theta * side))
        edge = 0.30
    edge = edge + 0.10 * ear.rumble * max(drive, storm)
    st["ring"] = 1.0 if ear.snap else st["ring"] * np.exp(-beats / 0.6)

    # --- strokes, and how far they carry ------------------------------------------
    st["fresh"] += beats
    if (ear.snap or ear.beat and drive < 0.5 and ear.beats % 4 == 0) and st["fresh"] > 0.8:
        st["fresh"] = 0.0
        if over:
            start = (1.3 * np.sin(theta), -1.3 * np.cos(theta), 1.3)
        else:
            start = (1.3 * np.sign(np.sin(theta) + 1e-6), 1.38 - 1.3 / max(0.55, abs(np.tan(theta))), 1.3)
        if air < 0.3:
            st["unheard"] = min(6, st["unheard"] + 1)
        away = np.sqrt((x - start[0]) ** 2 + (y - start[1]) ** 2 + (st["z"] - start[2]) ** 2)
        st["rings"] = st["rings"][-6:] + [[0.0, away, False]]
    if s.drop:
        st["rings"] = [[-0.5 * k, st["crack"], True] for k in range(max(4, st["unheard"]))]
        st["unheard"], st["burst"] = 0, 1.0
    for ring in st["rings"]:
        ring[0] += beats * (2.6 if ring[2] else 1.9)
        reach = 5.0 if ring[2] else 0.35 + 3.6 * air
        if ring[0] <= 0:
            continue
        behind = ring[0] - ring[1]
        tail = 0.3 if ring[2] else 0.45
        skin = np.clip(behind * 14, 0, 1) * np.clip(1 - behind / tail, 0, 1) * np.clip((reach - ring[1]) * 4, 0, 1)
        tone = c["lip"] if ring[2] else c["glass"]
        rgb += tone * (skin * (0.95 if ring[2] else 0.75) * alive * (0.55 + 0.45 * depth))[:, None]
    st["rings"] = [r for r in st["rings"] if r[0] < 5.2]
    st["burst"] *= np.exp(-beats / 2)

    # --- the glass, and the kick on its foot ----------------------------------------
    rgb += c["deep"] * ((front * 0.14) * air * alive)[:, None]
    st["thud"] = 0.0 if ear.kick else st["thud"] + beats
    if st["thud"] < 1 and drive > 0.4:  # a bar on the floor that bursts open from the middle
        wide = 0.25 + 3.2 * st["thud"]
        foot = (y < -1.0) & (np.abs(x) < wide) & (np.abs(x) > wide - 0.8)
        rgb += c["glass"] * (foot * depth * (1 - st["thud"]) * (0.5 + 0.5 * air) * drive * hold)[:, None]

    # --- air howling in through the crack ---------------------------------------------
    st["howl"] += (storm - st["howl"]) * (1 - np.exp(-beats / 1.0))
    if st["howl"] > 0.03 and s.drops:
        st["blow"] += beats * (0.55 + 0.35 * ear.air)
        streak = (st["crack"] * 0.55 - st["blow"] + 0.35 * at.lane) % 1.0
        wide = (0.22 if scene in (0, 3) else 0.12) + 0.10 * ear.rumble
        gust = np.clip((streak - 1 + wide) * 12, 0, 1)
        rgb += (c["deep"] * 0.5 + c["glass"] * 0.35) * (gust * st["howl"] * (0.45 + 0.55 * ear.thump) * (0.5 + 0.5 * depth))[:, None]
        jag = st["crack"] < 0.34 + 0.12 * ear.thump
        rgb += c["lip"] * (jag * st["howl"] * 0.8)[:, None]
    if scene == 3:  # broken panes, thrown again on every beat
        row = st["shards"][ear.beats % 16][st["pane"]]
        rgb += c["glass"] * ((row > 0.80) * (0.35 + 0.65 * ear.thump) * storm)[:, None]

    # --- the bell itself, in front of everything -----------------------------------------
    body = np.clip((edge - gap) * 25, 0, 1)
    lip = np.clip(1 - np.abs(gap - edge) / 0.05, 0, 1)
    metal = c["bronze"] if s.drops < 2 else c["bronze"] * 0.45 + c["verdigris"] * 0.55 if scene == 1 else c["bronze"]
    glow = (0.42 + 0.58 * st["ring"]) * alive * (0.45 + 0.55 * hold)
    rgb *= (1 - 0.94 * body * np.minimum(1, 1.6 * depth))[:, None]  # bronze stays bronze whatever is behind it
    rgb += metal * (body * depth * glow)[:, None]
    rgb += c["lip"] * (lip * depth * alive * (0.6 + 0.4 * st["ring"]))[:, None]
    crown = front & (np.abs(x) < 0.16) & (y > 1.0)
    rgb[crown] += c["lip"] * (0.7 * alive)

    rgb *= s.light * (1 - 0.35 * h.shine * (storm < 0.5))

    # --- the tune: chimes on the two front posts ---------------
    if h.note:
        st["notes"] = st["notes"][-3:] + [[0.0, 0.1 + 0.8 * float(np.clip(h.pitch, 0, 1))]]
    for k, note in enumerate(st["notes"]):
        note[0] += 0 if h.on and k == len(st["notes"]) - 1 else beats
        lit = np.exp(-note[0] / 0.5)
        if lit > 0.04:
            level = 2.6 * note[1] - 1.3
            bar = front & ((np.abs(y - level) < 0.13) & at.post)
            rgb[bar] += c["lip"] * (lit * alive * s.hero_light)
