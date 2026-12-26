"""A yellow megaphone. It hangs off one top corner and points into the frame: a cone you only see where it
crosses the wire, swelling with the bassline, barking a square ring out of its mouth on every bass note.
Later it swings round to other corners. When the bass goes, four pale windmill sails turn slowly
round the frame and the singer puffs them along. The drop turns the megaphone to face the crowd and the rings come out
jagged, with soot black between them. After that two megaphones argue from opposite corners, one shouts
straight down from the roof, and one spins as it barks. Every snare pulls the red trigger, and a corner jumps.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Feel Good Inc. - Stanton Warriors Remix", "artist": "Gorillaz/Stanton Warriors", "bpm": 129.99, "seconds": 444}
SWATCHES = {"yellow": "#ffb800", "hot": "#fff2a8", "trigger": "#ff2200", "sail": "#7fc4ff"}
KNOBS = {"bark": Knob(1.0, 0.2, 1.5), "teeth": Knob(1.0, 0, 1.6)}
PADS = {"bark": Pad("fire", "hot"), "sails": Pad("hold", "sail")}
# Where the small end is, and where it points
CORNERS = [((-1.5, 1.5, -1.5), (1, -1, 1)), ((1.5, 1.5, -1.5), (-1, -1, 1)),
           ((1.5, 1.5, 1.5), (-1, -1, -1)), ((-1.5, 1.5, 1.5), (1, -1, -1))]
CROWD = ((0.0, 0.25, -2.1), (0.0, -0.10, 1.0))
ROOF = ((0.0, 2.1, 0.0), (0.12, -1.0, 0.08))


def setup(cube):
    x, y = cube.xyz[:, 0], cube.xyz[:, 1]
    return {"hero": Hero("bass", 50, 260), "voice": Hero("voice"), "score": Score(), "at": Place(cube),
            "rings": [], "place": np.array(CORNERS[0][0]), "aim": np.array(CORNERS[0][1]) / 3 ** 0.5,
            "turn": 0.0, "wide": 0.3, "since": 9.0, "trigger": 0.0, "sail": 0.0, "blow": 0.0, "calm": 0.0,
            "angle": np.arctan2(y, x) / (2 * np.pi), "barks": 0, "roll": 0.0, "snaps": 0,
            "corner": np.asarray(cube.corner_xyz)}


def horn(xyz, place, aim, roll):
    """Along the megaphone, how far off its middle line, and the direction round it (0-1)."""
    side = np.cross(aim, (0.0, 1.0, 0.0) if abs(aim[1]) < 0.9 else (0.0, 0.0, 1.0))
    side = side / np.linalg.norm(side)
    up = np.cross(side, aim)
    q = (xyz - place) @ np.stack((aim, side, up), 1)
    return q[:, 0], np.hypot(q[:, 1], q[:, 2]), np.arctan2(q[:, 2], q[:, 1]) / (2 * np.pi) + roll


def render(f, rgb):
    st, c, h, v = f.state, f.colour, f.state["hero"], f.state["voice"]
    s = st["score"].follow(f, h)
    ear, b = s.ear, f.dt / s.span * (0 if f.freeze else 1)
    v.hear(f.audio, ear, f.dt, s.span)
    if f.discontinuity:
        st["rings"], st["since"] = [], 9.0
    alive = min(1.0, 3 * f.energy)
    storm = s.storm > 0.45 and s.since < 900
    scene = (s.scene + (s.drops - 1) * 2) % 4 if storm else -1
    st["since"] += b
    ease = lambda now, to, beats: now + (to - now) * (1 - np.exp(-b / beats))
    st["calm"] = ease(st["calm"], max(float(s.drive < 0.45), f.pad["sails"].held), 2.0 if s.drive < 0.45 else 0.4)

    # --- where it points
    bar4 = ear.beats // 4
    if scene in (0, 3):
        place, aim = CROWD
        nod = 0.32 * np.sin(np.pi * ear.beats / 4)
        aim = (aim[0] + nod, aim[1] + 0.12 * np.cos(np.pi * ear.beats / 2), aim[2])
    elif scene == 1:  # two of them, taking turns: the other one is drawn when it's its go
        place, aim = CORNERS[0 if bar4 % 2 else 2]
    elif scene == 2:
        place, aim = ROOF
    else:
        place, aim = CORNERS[(s.opened // 32) % 4]
    aim = np.array(aim, float) / np.linalg.norm(aim)
    quick = 0.12 if scene == 1 else 0.35 if storm else 1.5
    st["place"] = ease(st["place"], np.array(place), quick)
    aim = ease(st["aim"], aim, quick)
    size = np.linalg.norm(aim)
    st["aim"] = aim / size if size > 0.05 else np.array([0.0, 0.0, 1.0])
    st["roll"] += b * (0.10 if scene == 3 else 0.0)
    kick = st["place"] - st["aim"] * 0.22 * ear.thump * s.drive  # it recoils
    far, off, turn = horn(f.cube.xyz, kick, st["aim"], st["roll"])

    # --- the cone itself, swelling with the bass
    st["wide"] = ease(st["wide"], 0.24 + 0.36 * h.level, 0.10 if h.level > 0.5 else 0.35)
    wide = st["wide"] * f.size
    wall = off - wide * far
    front = far > 0.05
    here = alive * (1 - 0.85 * st["calm"])
    shell = np.clip(1.5 - np.abs(wall) / (0.075 + 0.02 * far), 0, 1) * front
    mouth = (wall < 0) & front
    rgb += c["yellow"] * ((shell * (0.55 + 0.35 * h.level) + mouth * 0.10 * h.level * (not storm)) * here)[:, None]

    # --- the trigger: a snare lights the corner nearest the hand
    if ear.snap:
        st["trigger"], st["snaps"] = 1.0, st["snaps"] + 1
    st["trigger"] *= np.exp(-b / 0.28)
    if st["trigger"] > 0.02:
        gap = np.linalg.norm(st["corner"] - st["place"], axis=1) + 0.01 * np.arange(8)
        near = np.argsort(-gap if scene in (0, 2, 3) else gap)[:2 if scene in (0, 3, 2) else 1]
        near = near[st["snaps"] % len(near)]
        hand = f.cube.corner[int(near)]
        rgb[hand] = rgb[hand] * (1 - st["trigger"]) + c["trigger"] * st["trigger"] * here

    # --- windmill sails when the bass goes
    if st["calm"] > 0.02:
        if v.note:
            st["blow"] = 1.0
        st["blow"] *= np.exp(-b / 1.5)
        st["sail"] += b * (0.022 + 0.05 * st["blow"] + 0.10 * ear.lift)
        lean = st["at"].z * 0.05
        arm = ((st["angle"] - st["sail"] + lean) * 4) % 1.0
        # each sail has one hard straight edge and a cloth that thins out behind it
        cloth = np.clip((0.34 - arm) * 40, 0, 1) * (0.25 + 0.75 * np.exp(-arm / 0.10))
        rgb += c["sail"] * (cloth * st["calm"] * alive * (0.45 + 0.55 * max(v.level, st["blow"])) * 0.8)[:, None]
    rgb *= s.light

    # --- the bark
    if s.drop:
        st["rings"], st["calm"] = [[0.0, 1.3], [0.9, 1.1]], 0.0
        st["place"] = np.array(CROWD[0]) if scene in (0, 3) else st["place"]
    shout = h.note and st["since"] > 0.22 or storm and ear.beat and st["since"] > 0.45
    if shout or f.pad["bark"].pressed:
        st["since"] = 0.0
        st["barks"] += 1
        st["rings"] = st["rings"][-5:] + [[0.0, 0.75 + 0.35 * h.level]]
    glow = np.zeros(len(far), np.float32)
    teeth = f.knob["teeth"] * (0.30 if storm else 0.0) * (1.0 if scene != 2 else 0.7)
    saw = np.abs((turn * 14) % 1.0 - 0.5) * 2 if teeth else 0.0
    near = 0.75 if scene in (0, 2, 3) else 0.2
    for ring in st["rings"]:
        ring[0] += b * (1.9 if storm else 2.3)
        at = near + ring[0]
        d = np.abs(far - at - teeth * (saw - 0.5) * min(1.0, ring[0] * 2))
        thick = 0.165 if storm else 0.09
        reach = 1.0 if storm else np.clip(1 - (wall - 0.12) * 10, 0, 1)  # calm barks stay in the cone
        glow = np.maximum(glow, np.clip(1.6 - d / thick, 0, 1) * reach * ring[1] * np.exp(-0.13 * ring[0]))
    st["rings"] = [r for r in st["rings"] if r[0] < 4.6]
    if storm:  # soot: nothing shows between the teeth but the rings
        rgb *= (0.55 + 0.45 * np.clip(glow * 2, 0, 1))[:, None]
    glow *= f.knob["bark"] * alive * s.hero_light * (1 - 0.8 * st["calm"])
    white = np.clip(glow - 0.62, 0, 1)[:, None] * 2.0
    rgb += c["yellow"] * glow[:, None] + (c["hot"] - c["yellow"]) * white * glow[:, None]
    f.light("bark", c["hot"], 0.2 + 0.8 * h.level)
