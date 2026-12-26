"""A dancer cut out of black paper on a flat slab of colour, with a white wire swinging from her ears.
The front of the frame is one hard sheet of acid lime, then hot pink, then violet. She is the holes
in it: a head bobbing along the top rail, two fists punched through the posts, two big boots on the
floor that stamp turn about with the beat. The wire is the brightest thing there, a thin white line
from her head down one post, thrown to the other side a beat behind her, with a lash running down it.

When the guitars stop she freezes, the colour falls away and only the wire swings. Before the drop
the sheet is pulled shut from one side. The drop yanks the plug out: the sheet tears open from the
middle, and there are three of her, one per colour, on the front and both sides, stamping.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Are You Gonna Be My Girl", "artist": "Jet", "bpm": 104.74, "seconds": 213}
SWATCHES = {"lime": "#a8ff00", "pink": "#ff1480", "violet": "#6a1cff", "wire": "#ffffff"}
SHEETS = ("lime", "pink", "violet")


def setup(cube):
    at = Place(cube)
    x, y, z = (np.asarray(v, np.float32) for v in (at.x, at.y, at.z))
    cards = []  # each sheet: its lights, and across and up on it as she sees it
    for on, across in ((z > 0.72, x), ((x < -0.72) & (z < 0.72), z), ((x > 0.72) & (z < 0.72), -z)):
        idx = np.flatnonzero(on)
        q, v = across[idx], y[idx]
        cards.append({"idx": idx, "q": q, "y": v, "top": v > 0.55, "floor": v < -0.55,
                      "left": q < -0.55, "right": q > 0.55})
    face = z > 0.9
    side = [np.flatnonzero(face & (x * w > 0.9)) for w in (-1, 1)]
    rail = np.flatnonzero(face & (y > 0.9))
    ground = np.flatnonzero((z > 0.72) & (y < -0.72))
    return {
        "hero": Hero("stab"), "score": Score(), "x": x, "y": y, "z": z, "cards": cards,
        "side": side, "rail": rail, "ground": ground,
        "posts": [np.flatnonzero((z > 0.72) & (x * w > 0.72)) for w in (-1, 1)], "rng": cube.rng,
        # her pose now and the one she's going to: head, two fists, two boots, two knees
        "pose": np.array([0.0, 0.3, 0.3, 1.0, 1.0, 0.0, 0.0]), "goal": np.array([0.0, 0.3, 0.3, 1.0, 1.0, 0.0, 0.0]),
        "wire": 0.9, "push": 0.0, "throw": 1.0, "lash": 9.0, "beats": 0, "colour": 0, "sheet": 0.0, "stamp": 0.0, "clap": 0.0,
        "clock": 0.0,
    }


def _cut(card, pose, flip=1):
    """True where her black shape covers this sheet."""
    head, left, right, boot_l, boot_r, knee_l, knee_r = pose
    if flip < 0:
        head, left, right, boot_l, boot_r, knee_l, knee_r = -head, right, left, boot_r, boot_l, knee_r, knee_l
    q, y = card["q"], card["y"]
    cut = card["top"] & (np.abs(q - head) < 0.27)
    cut |= card["left"] & ((np.abs(y - left) < 0.21) | (y > -0.62) & (y < -0.62 + 0.42 * knee_l))
    cut |= card["right"] & ((np.abs(y - right) < 0.21) | (y > -0.62) & (y < -0.62 + 0.42 * knee_r))
    cut |= card["floor"] & ((np.abs(q + 0.42) < 0.23 * boot_l) | (np.abs(q - 0.42) < 0.23 * boot_r))
    return cut


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    step = min(f.dt / s.span, 0.5)  # beats
    if f.discontinuity:
        st.update(wire=0.9, push=0.0, throw=1.0, lash=9.0, stamp=0.0, clap=0.0)
    alive = min(1.0, 3 * f.energy)
    storm, drive = s.storm, s.drive
    playing = drive > 0.4 or h.held > 0.35
    st["clock"] += step

    # --- she dances: boots on the beat, fists on the snare, head on the guitar ---
    goal, rng = st["goal"], st["rng"]
    if playing and ear.beat:
        st["beats"] += 1
        n = st["beats"] % 2
        goal[3:7] = (1.35, 0.35, 0.0, 1.0) if n else (0.35, 1.35, 1.0, 0.0)
        st["stamp"], st["lash"] = 1.0, 0.0
        st["throw"] = 1.0 if (st["beats"] // 2) % 2 else -1.0  # the wire follows two beats at a time
        if st["beats"] % 16 == 0:
            st["colour"] += 1
    if playing and ear.snap:
        up = float(rng.uniform(0.25, 0.6))
        goal[1:3] = (up, up - 0.55) if rng.random() < 0.5 else (up - 0.55, up)
        st["clap"] = 1.0
    if playing and h.note:
        goal[0] = float(np.clip(-np.sign(goal[0] or 1) * rng.uniform(0.12, 0.5), -0.5, 0.5))
    if s.drop:
        st["colour"] += 1
        goal[1:3] = 0.55
    st["pose"] += (goal - st["pose"]) * (1 - np.exp(-step / 0.10))
    pose = st["pose"]
    st["stamp"] *= np.exp(-step / 0.35)
    st["clap"] *= np.exp(-step / 0.40)
    st["lash"] += step

    # --- the sheets of colour ---
    want = (0.36 + 0.24 * h.level) * (0.55 + 0.45 * max(storm, drive)) if playing else 0.13
    want = max(want, 0.62 * storm)
    st["sheet"] += (want - st["sheet"]) * (1 - np.exp(-step / (0.15 if want > st["sheet"] else 0.6)))
    show = st["sheet"] * alive
    for k, card in enumerate(st["cards"]):
        if k:
            # the other two of her only come out for the chorus, all at once and then by turns
            turn = s.since < 16 or (st["beats"] // 2) % 2 == k - 1
            much = show * storm * (0.72 if turn else 0.0) if storm > 0.4 and s.drops else 0.0
            if much < 0.02:
                continue
        else:
            much = show
        q, y = card["q"], card["y"]
        lit = ~_cut(card, pose, -1 if k == 1 else 1)
        edge = None
        if k == 0 and s.since < 3:
            tear = 0.15 + 1.6 * s.since
            edge = np.abs(np.abs(q) - tear) < 0.07
            lit &= np.abs(q) < tear
        elif k and s.since < 3:
            tear = 1.2 - 2.4 * (s.since - 0.4)  # from the front corner to the back
            lit &= (q if k == 1 else -q) > tear
        elif k == 0 and s.togo < 8 and storm < 0.6:
            lit &= q < -1.05 + 2.1 * max(0.0, (s.togo - 0.5) / 7.5)  # pulled shut
        tone = c[SHEETS[(st["colour"] + k) % 3]]
        beat = 1 + 0.35 * st["clap"] + 0.55 * st["stamp"] * card["floor"]
        rgb[card["idx"]] = (lit * beat * float(much))[:, None] * tone
        if edge is not None:
            rgb[card["idx"]] += edge[:, None] * c["wire"] * 0.9

    rgb *= s.light

    # --- the wire: from her head to one post, down it, and loose on the floor ---
    reach = 1.15 if playing else 0.95
    aim = st["throw"] * reach if playing else reach * np.sin(np.pi * 0.25 * st["clock"])
    st["push"] += ((2.6 if playing else 1.2) * (aim - st["wire"]) - 1.3 * st["push"]) * step
    st["wire"] = float(np.clip(st["wire"] + st["push"] * step * 1.6, -1.3, 1.3))
    end, x, y = st["wire"], st["x"], st["y"]
    way = 1 if end > 0 else -1
    taut = float(np.clip((abs(end) - 0.72) * 6, 0, 1))
    glow = float((0.55 + 0.45 * max(h.level, 1 - min(1.0, st["lash"]))) * alive * s.hero_light)
    white = c["wire"]
    head = float(pose[0])
    if taut > 0.02:
        post = st["posts"][way > 0]
        rgb[post] *= 1 - 0.92 * taut  # it hangs in front of a black strip, so it shows
        line = st["side"][way > 0]
        rgb[line] = white * (taut * glow)
        rail = st["rail"]
        run = rail[(x[rail] - head) * way > 0]
        rgb[run] = white * (taut * glow)
        down = 2.6 * st["lash"] - (1 - head * way)  # the lash: a fat bright bend that runs to the floor
        if playing and -0.2 < down < 2.4:
            bend = post[np.abs(1 - y[post] - down) < 0.17]
            rgb[bend] = white * (glow * 1.0)
    ground = st["ground"]
    tail = ground[np.abs(x[ground] - np.clip(end, -0.95, 0.95)) < 0.09]
    rgb[tail] = white * glow
    rail = st["rail"]
    ears = rail[np.abs(x[rail] - head) < 0.07]  # the buds in her ears
    rgb[ears] = white * glow
    np.clip(rgb, 0, 1, out=rgb)
