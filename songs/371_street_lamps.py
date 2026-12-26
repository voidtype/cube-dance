"""Asleep against the window of a night train. The head is never drawn: it's the shadow left when a
street lamp slides past, amber on the frame with a round bite missing and a thin rim of light round it.
Every sung note is a glint that slips down a post the way light slips down a face, slowing at the brow,
the nose and the chin. The drop is a tunnel: raked sodium bars rush at you, left wall, right wall, with
two red tail lights holding still ahead. Later a train comes the other way, a row of cold windows, and
the second time the whole tunnel rolls over. It ends on two soft white eyes, opening."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The lights on your face.", "artist": "The Caracal Project", "bpm": 175, "seconds": 231}
SWATCHES = {"sodium": "#ff8a12", "ember": "#c42a00", "glass": "#1a2c7a", "skin": "#ffd9a0", "cold": "#cfe4ff",
            "tail": "#ff0a08", "iris": "#2f6dff"}
HEAD = np.array([0.1, -0.05, 0.15], np.float32)
# Down a face: how far a glint has slid, against time. It lingers on the brow, the nose and the chin.
SLIDE_T = np.array([0, 0.22, 0.32, 0.52, 0.64, 0.86, 1.0])
SLIDE_Y = np.array([1.05, 0.62, 0.52, 0.02, -0.08, -0.68, -1.1])


def setup(cube):
    at = Place(cube)
    eyes = [np.linalg.norm(cube.xyz / 1.3 - np.array(c) * 0.9, axis=1).astype(np.float32) for c in ((-1, 1, 1), (1, 1, 1))]
    return {"hero": Hero("voice", 280, 1300), "score": Score(), "at": at,
            "p": (cube.xyz / 1.3).astype(np.float32), "eyes": eyes,
            "window": ((at.z > 0.88) & ~at.corner).astype(np.float32),
            "lamps": [], "glints": [], "bars": [], "side": 1, "gap": 9.0, "train": 0.0, "roll": 0.0,
            "wake": 0.0, "blink": 0.0, "low": 0.0}


def add(rgb, tone, much):
    """Add a colour where there's any of it. Most of the cube is dark, so this is quick."""
    lit = np.flatnonzero(much > 0.004)
    rgb[lit] += much[lit, None].astype(np.float32) * tone


def lamp(p, x, way, wide):
    """What a lamp passing at x lights: a hard pool, less the sleeper's shadow. Then the shadow's rim."""
    pool = np.clip((wide - np.abs(p[:, 0] + 0.30 * p[:, 2] * way + 0.18 * p[:, 1] - x)) * 9, 0, 1)
    a, b, c = 1.5 * x - p[:, 0], 0.9 - p[:, 1], 2.6 - p[:, 2]  # from here to the lamp
    d, e, g = HEAD[0] - p[:, 0], HEAD[1] - p[:, 1], HEAD[2] - p[:, 2]  # and to the head
    along = np.clip((a * d + b * e + c * g) / (a * a + b * b + c * c), 0, 1)
    d, e, g = d - a * along, e - b * along, g - c * along
    miss = np.sqrt(d * d + e * e + g * g)  # how far the light passes from the head
    return pool * np.clip((miss - 0.62) * 14, 0, 1), np.clip(1 - np.abs(miss - 0.66) * 14, 0, 1)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g, p = st["hero"], st["at"], st["p"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["lamps"], st["glints"], st["bars"] = [], [], []
        st["wake"] = 0.0
    alive = min(1.0, 3 * f.energy)
    storm = s.storm
    calm = 1 - storm
    st["low"] += (ear.rumble - st["low"]) * (1 - np.exp(-dt / 0.08))
    st["gap"] += beats
    st["blink"] *= np.exp(-beats / 0.5)
    phrase = f.track.phrase if f.track else None
    ending = bool(phrase and str(phrase.kind).lower().startswith("outro")) and s.since > 40
    ending = ending or s.drops >= 2 and s.calm > 72
    st["wake"] += (float(ending) - st["wake"]) * (1 - np.exp(-beats / (9 if ending else 1.5)))
    asleep = 1 - st["wake"]
    act = s.scene % 4 if s.drops < 2 else (3, 2, 0, 1)[s.scene % 4]
    raging = storm > 0.55

    # --- night: the window, barely there -----------------------------------------------------
    if calm > 0.02:
        add(rgb, c["glass"], st["window"] * 0.20 * calm * alive * asleep)

    # --- street lamps, one at a time. Slow when it's quiet, two beats across when it isn't -----
    passing = not raging or act == 1
    pace = 0.42 if raging else 0.17 + 0.16 * s.drive  # sweeps a beat
    if passing and asleep > 0.6 and alive > 0.1:
        due = 2.0 if raging else 4.0
        if st["gap"] > due and (h.note or ear.beat and st["gap"] > due + (0 if raging else 1)):
            st["gap"] = 0.0
            st["side"] = -st["side"] if raging else 1  # a train only goes one way, a tunnel echoes
            st["lamps"] = st["lamps"][-1:] + [[0.0, st["side"]]]
    for one in st["lamps"]:
        one[0] += beats * pace
        x = (-1.75 + 3.5 * one[0]) * one[1]
        pool, rim = lamp(p, x, one[1], 0.46 if raging else 0.38)
        near = np.sin(np.pi * np.clip(one[0], 0, 1)) ** 0.5
        power = near * alive * asleep * (0.85 if raging else 0.62)
        add(rgb, c["sodium"], pool * power)
        add(rgb, c["skin"], rim * power * 0.55 * (p[:, 2] < 0.7))
    st["lamps"] = [one for one in st["lamps"] if one[0] < 1]

    # --- the tunnel ----------------------------------------------------------------------------
    if s.drop:
        st["bars"], st["lamps"] = [[-0.45, 0, 0.9], [-0.15, 0, 1.0], [0.18, 0, 1.0]], []
    if raging and act != 1 and ear.beat and not s.drop:
        side = 1 if ear.beats % 2 else -1
        if act != 2 or side == 1:  # the other wall belongs to the train
            st["bars"] = st["bars"][-4:] + [[0.0, side, 0.9]]
    st["roll"] = (st["roll"] + beats * 0.045) % 1.0 if act == 3 else 0.0
    if st["bars"]:
        a = 2 * np.pi * st["roll"]
        x = p[:, 0] * np.cos(a) + p[:, 1] * np.sin(a)
        y = p[:, 1] * np.cos(a) - p[:, 0] * np.sin(a)
        for bar in st["bars"]:
            bar[0] += beats * (0.62 if bar[1] else 0.9)
            front = -1.55 + 3.9 * bar[0]
            behind = front - (p[:, 2] + 0.55 * (1 - y))  # raked: the top gets here first
            wide = 0.52 + 0.40 * st["low"]
            on = np.clip(behind * 12, 0, 1) * np.clip((wide - behind) * 12, 0, 1)
            tail = np.clip(behind * 12, 0, 1) * np.clip(1 - behind / 1.9, 0, 1) * 0.50
            if bar[1]:
                wall = (x * bar[1] > 0.12) * (y > -0.75)
                on, tail = on * wall, tail * wall
            tone = c["sodium"] if bar[1] else c["skin"]
            add(rgb, tone, on * bar[2] * max(storm, 0.4))
            add(rgb, c["ember"], tail * bar[2] * storm)
        st["bars"] = [bar for bar in st["bars"] if bar[0] < 1.35]
    if storm > 0.3:  # the tail lights of whatever is ahead
        on = (np.abs(np.abs(p[:, 0]) - 0.62) < 0.15) * (p[:, 1] < -0.85) * (p[:, 2] < -0.85)
        add(rgb, c["tail"], on * storm * (0.55 + 0.45 * ear.thump))
    # A train the other way: a row of cold windows down one side
    st["train"] += beats * 0.55
    if raging and act == 2:
        panes = (p[:, 2] * 0.9 + st["train"]) % 1.0 < 0.56
        rows = (p[:, 0] < -0.85) * ((np.abs(p[:, 1] - 0.95) < 0.2) | (np.abs(p[:, 1]) < 0.22))
        add(rgb, c["cold"], panes * rows * storm * 0.62)

    rgb *= s.light * (1 - 0.35 * h.shine)

    # --- the voice: light slipping down a face -----------------------------------------------------
    if h.note and asleep > 0.5:
        last = st["glints"][-1][1] if st["glints"] else 0
        st["glints"] = st["glints"][-3:] + [[0.0, (last + 1) % 2]]
    front = p[:, 2] > 0.80
    for one in st["glints"]:
        one[0] += beats / (2.2 if raging else 3.2)
        y = np.interp(one[0], SLIDE_T, SLIDE_Y)
        size = 0.13 + 0.10 * h.level
        spot = np.clip((size - np.abs(p[:, 1] - y)) * 16, 0, 1)
        trail = np.clip((p[:, 1] - y) * 16, 0, 1) * np.clip(1 - (p[:, 1] - y) / 0.6, 0, 1) ** 2 * 0.35
        post = front * (p[:, 0] * (1 if one[1] else -1) > 0.80)
        fade = np.clip((1.02 - one[0]) * 6, 0, 1) * alive * s.hero_light
        add(rgb, c["skin"], spot * post * fade * 1.15)
        add(rgb, c["sodium"], trail * post * fade)
    st["glints"] = [one for one in st["glints"] if one[0] < 1.02]

    # --- awake -----------------------------------------------------------------------------------
    if st["wake"] > 0.02:
        if h.note and st["blink"] < 0.05:
            st["blink"] = 1.0
        lid = 0.62 * st["wake"] * (1 - 0.75 * st["blink"])
        lids = np.clip((lid - np.abs(p[:, 1] - 0.9)) * 12, 0, 1)
        for r in st["eyes"]:
            white = np.clip((0.62 - r) * 12, 0, 1) * lids
            iris = np.clip((0.27 - r) * 14, 0, 1)
            glow = st["wake"] * max(alive, 0.35)
            add(rgb, c["cold"], white * (1 - iris) * glow * 0.8)
            add(rgb, c["iris"], white * iris * glow)
