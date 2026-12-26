"""The log that rings the temple bell. A bronze-green bell too heavy ever to swing fills the front left of the cube, and
a thick cedar beam hangs level with its shoulder. Saffron dots leaning on a rope down the front right post haul it back,
further each phrase, and it swings in and stops a finger short. Once the drums mean it, it hits: the bell doesn't move,
but a slow bronze wall of sound walks out through every edge and the studs glow like coals. The melody lights the studs
row by row. At the drop it's struck twice as often, and all the saffron dots are lifted off their feet by the rope."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Temple of Fervor", "artist": "KOAN Sound", "bpm": 123.0, "seconds": 448}
SWATCHES = {"verdigris": "#1f8f72", "bronze": "#e07a1c", "gold": "#ffd27a", "cedar": "#b8401a", "coal": "#ff3412",
            "saffron": "#ffb000"}
BELL = np.array([-1.0, 0.0, 0.95])  # the bell's axis. A twin stands behind, half a turn round
LONG = 0.95  # the beam, in metres


def setup(cube):
    at, half = Place(cube), 1.3
    xyz = np.asarray(cube.xyz, np.float32)
    up = at.up
    wide = 0.70 + 0.22 * (1 - up) + 0.62 * (1 - up) ** 3
    skins, hits, lines, ropes = [], [], [], []
    for turn in (1, -1):
        p = xyz * np.array([turn, 1, turn], np.float32)  # as seen from this side
        skins.append(np.hypot(p[:, 0] - BELL[0], p[:, 2] - BELL[2]) - wide)
        hits.append(np.linalg.norm(p - np.array([-0.28, half, half]), axis=1))
        # Metres back from the bell's shoulder, along the front of the roof and round the corner
        line = np.full(cube.n, 99.0)
        roof = up > 0.86
        side = roof & (p[:, 0] > 0.94)
        line[side] = 1.58 + (half - p[side, 2])
        front = roof & (p[:, 2] > 0.94)
        line[front] = p[front, 0] + 0.28
        lines.append(line)
        # The rope comes over the corner, down the post and along the floor towards the crowd's middle
        rope = np.full(cube.n, 99.0)
        floor = (up < 0.14) & (p[:, 2] > 0.94) & (p[:, 0] > 0.0)
        rope[floor] = 2.6 + (half - p[floor, 0])
        post = (p[:, 0] > 0.94) & (p[:, 2] > 0.94) & (up <= 0.86) & (up >= 0.14)
        rope[post] = half - xyz[post, 1]
        ropes.append(rope)
    small = lambda v: np.asarray(v, np.float32)
    skin = small(np.minimum(*skins))
    studs = (np.sin(up * 2 * np.pi * 6) > 0.1) & (np.sin((at.x - at.z) * 11) > -0.75)
    return {"hero": Hero("lead", 300, 850), "score": Score(), "at": at, "up": small(up), "skin": skin,
            "body": small(np.clip(-skin * 25, 0, 1)), "lip": small(np.clip((0.07 - np.abs(skin)) * 30, 0, 1)),
            "front": small(np.where(skins[0] < skins[1], 1.0, 0.6)), "studs": small(studs), "bands": small(np.sin(up * 2 * np.pi * 6) < 0.35), "row": (up * 5.99).astype(int),
            "far": small(np.minimum(*hits)), "line": small(np.minimum(*lines)), "rope": small(np.minimum(*ropes)),
            "post": (at.post | at.corner) & (skin > 0), "lane": small(at.lane), "rows": np.zeros(6), "waves": [], "first": 0,
            "since": 0.0, "last": 0, "beam": 0.5, "coals": 0.0, "fly": 0.0, "flung": 0.0, "tremble": 0.0, "hard": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    alive = min(1.0, 5 * f.energy)
    if f.discontinuity:
        st["waves"], st["first"], st["last"], st["since"], st["coals"], st["flung"] = [], 0, 0, 0.0, 0.0, 0.0
    ringing = s.drops > 0 and s.drive > 0.5 or s.drive > 0.65 and s.opened > 40
    st["hard"] += (float(ringing) - st["hard"]) * (1 - np.exp(-beats / 1.0))
    storm = ringing and s.drops > 0 and s.storm > 0.5

    # --- the swing. The beam goes back in steps, then comes in over the last beat
    length = 2 if storm and s.scene % 2 == 0 else 4 if ringing else 8
    st["since"] = 0.0 if ear.beat else min(0.98, st["since"] + beats)
    n = ear.beats - st["first"]
    struck = False
    if ear.beat and n >= length or s.drop:
        st["first"], n, struck = ear.beats, 0, True
    phase = min(length - 0.01, n + st["since"])
    pull = 0.45 + 0.20 * min(6, s.opened // 32) + 0.5 * ear.lift
    pull = pull if length > 2 else 1.0
    if phase < length - 1:
        step = int(phase) + min(1.0, 2.5 * (phase % 1))  # heave, and rest
        goal = pull * step / (length - 1)
    else:
        goal = pull * (1 - (phase - length + 1) ** 2)
    st["beam"] += (goal + (0.0 if ringing else 0.16) - st["beam"]) * (1 - np.exp(-beats / 0.07))
    if struck and alive > 0.3:
        if ringing or s.drop:
            st["waves"] = st["waves"][-2:] + [[0.0, 1.0 if s.drops else 0.85]]
            st["coals"] = 1.0
            st["flung"] = 1.0 if s.drops else 0.0
        else:
            st["tremble"] = 1.0  # a finger short, but the bell heard it coming
    st["coals"] *= np.exp(-beats / 1.1)
    st["tremble"] *= np.exp(-beats / 1.2)
    st["flung"] *= np.exp(-beats / 3.0)

    # --- the bell, dark and still
    body = st["body"] * st["front"] * alive
    calm = 0.13 + 0.13 * ear.rumble
    rung = min(1.0, 1.25 * st["coals"])  # struck, the old green goes to hot bronze
    rgb += (body * (calm * (1 - 0.6 * rung) + 0.55 * rung * st["bands"]))[:, None] * (c["verdigris"] + (c["bronze"] - c["verdigris"]) * rung)
    rgb += (st["lip"] * alive * (0.30 + 0.45 * ear.thump * s.drive + 0.5 * st["tremble"]))[:, None] * c["bronze"]
    # Studs: the melody finds its row, the kick warms the lowest, a strike heats the lot
    st["rows"] *= np.exp(-beats / 0.7)
    if h.note:
        st["rows"][1 + int(np.clip(h.pitch, 0, 0.99) * 5)] = 1.0
    heat = np.maximum(st["rows"], 0.9 * st["coals"] ** 3)
    heat[0] = max(heat[0], 0.9 * ear.thump * s.drive)
    hot = st["studs"] * st["body"] * heat[st["row"]].astype(np.float32) * alive

    # --- the wall of sound
    for wave in st["waves"]:
        wave[0] += beats
        gone = 1.15 * wave[0] - st["far"]
        fade = float(np.clip(1.3 - wave[0] / 3.6, 0, 1)) * wave[1]
        wall = np.clip((0.30 - np.abs(gone - 0.24)) * 16, 0, 1) * fade
        after = (gone > 0.5) * np.square(np.clip(1 - (gone - 0.5) / 0.9, 0, 1)) * fade
        rgb *= (1 - 0.9 * wall)[:, None]
        rgb += (wall * 1.0 + after * 0.18)[:, None] * c["bronze"]
        rgb += (np.clip((0.05 - np.abs(gone - 0.06)) * 30, 0, 1) * fade * 0.8)[:, None] * c["gold"]
    st["waves"] = [w for w in st["waves"] if w[0] < 4.2]
    rgb *= (1 - 0.8 * hot)[:, None]
    rgb += hot[:, None] * c["coal"]

    # --- the row of saffron dots, leaning on the rope. A snare makes them stamp
    rope, beam = st["rope"], st["beam"]
    held = rope < 9
    gap = (rope - beam * 1.3) % 0.30
    size = 0.045 + 0.035 * ear.crack
    dots = held * np.clip((size - np.abs(gap - 0.15)) * 60, 0, 1) * alive
    rgb += (dots * (1 - st["flung"]) * (0.75 + 0.25 * ear.crack))[:, None] * c["saffron"]
    rgb += (held * 0.13 * alive * (1 - st["flung"]))[:, None] * c["cedar"]
    # Struck hard enough, the rope takes them up every post
    st["fly"] += beats * (0.25 + 0.75 * st["flung"])
    if st["flung"] > 0.04:
        rise = (st["up"] * 2.6 - 1.1 * st["fly"] + 0.45 * st["lane"]) % 0.45
        up = st["post"] * np.clip((0.07 - np.abs(rise - 0.2)) * 40, 0, 1) * alive
        rgb += (up * min(1.0, 1.4 * st["flung"]))[:, None] * c["saffron"]
    rgb *= s.light * (1 - 0.6 * ear.lift**2)

    # --- the beam, always on top, its nose pale where it's about to touch
    along = st["line"] - beam
    log = np.clip(along * 40, 0, 1) * np.clip((LONG - along) * 40, 0, 1) * alive * s.hero_light
    nose = np.clip((0.13 - np.abs(along - 0.12)) * 30, 0, 1) * alive * s.hero_light
    rgb *= (1 - log)[:, None]
    rgb += (log * 0.85)[:, None] * c["cedar"]
    rgb += (nose * (0.45 + 0.5 * ear.thump))[:, None] * c["gold"]
