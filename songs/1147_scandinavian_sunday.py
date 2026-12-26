"""A window's worth of sun in a flat of quiet grey rooms, one after another in a line.

The sun comes in low from the side, so every tall window throws leaning panes of pale light, with the
glazing bars cut out of them, over the skirting, along the floor and up the posts. In the quiet parts there
is one window, two panes, creeping slowly across the front with dust hanging in them. The lead makes the
dust glint, higher up for higher notes. A white door stands ajar on one front post and breathes with the music.

The drop opens that door, then the next, and the next: rooms light up one a beat from the middle outwards until
the whole flat stands open. Then the sun steps through them: each kick it's in another room, and on the snare
the rooms' shadows fill with cool reflected blue, the exact gaps the sun leaves. The bass warms the floor.
Each eight bars it's a different hour, with the sun lower, higher, or coming from the other side.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Scandinavian Sunday", "artist": "Madmen & Poets", "bpm": 174.0, "seconds": 397}
SWATCHES = {"dove": "#8d949c", "butter": "#ffc95c", "linen": "#fff0d0", "sky": "#4c8ff0", "blush": "#f59a7c"}
KNOBS = {"sun": Knob(1.0, 0.3, 1.3), "dust": Knob(1.0, 0.0, 2.0)}
PADS = {"open": Pad("fire", "butter"), "cloud": Pad("hold", "sky")}
ROOMS = 5
WIDE = 1.25  # metres from one room to the next
# The sun through the day: how far the light leans with height, and with depth
HOURS = ((0.55, 0.30), (-0.42, 0.30), (0.95, -0.25), (-0.80, -0.20))


def setup(cube):
    xyz = np.asarray(cube.xyz, np.float32)
    rng = cube.rng
    x, y, z = xyz.T
    return {
        "hero": Hero("lead", 300, 1200), "score": Score(), "x": x, "y": y, "z": z,
        "glass": np.abs(np.abs(y) - 0.42) > 0.05,  # two glazing bars across
        "front": 0.55 + 0.45 * (z > 0.9), "floor": np.clip((-0.9 - y) / 0.1, 0, 1) * (z > -0.9),
        "speck": np.flatnonzero(rng.random(cube.n) < 0.10), "phase": rng.random(cube.n).astype(np.float32),
        "creep": 0.0, "open": np.zeros(ROOMS), "warm": np.zeros(ROOMS), "lean": np.array(HOURS[0]),
        "room": 2, "way": 1, "blue": 0.0, "door": 0.2, "glint": 0.0, "at": 0.0, "go": 0.0, "since": 99.0,
    }


def render(f, rgb):
    s, c = f.state, f.colour
    h = s["hero"]
    o = s["score"].follow(f, h)
    ear, x, y, z = o.ear, s["x"], s["y"], s["z"]
    dt, beats = f.dt, f.dt / o.span
    if f.discontinuity:
        s["open"][:] = s["warm"][:] = 0
        s.update(blue=0.0, glint=0.0, go=0.0, since=99.0)
    alive = min(1.0, 3 * f.energy)

    def ease(old, new, up, down=None):  # in beats
        return old + (new - old) * (1 - np.exp(-beats / np.where(np.greater(new, old), up, down or up)))

    s["go"] = float(ease(s["go"], o.drive, 0.4, 2.0))
    go = s["go"]
    playing = go > 0.4
    closing = float(np.clip(o.togo / 8, 0.15, 1))  # the doors draw in before a drop

    # --- the hour ---------------------------------------------------------------
    hour = (o.scene + max(0, o.drops - 1)) % 4 if o.drops else 0
    s["lean"] = ease(s["lean"], np.array(HOURS[hour]), 5.0)
    s["creep"] += beats * (0.010 + 0.012 * go) * (-1 if f.reverse else 1)
    creep = 0.34 * np.sin(s["creep"] * 2.2 - 0.5)

    # --- which rooms are open -----------------------------------------------------
    if o.drop or f.pad["open"].pressed:
        s["since"], s["room"] = 0.0, 2
        s["warm"][:] = 0
        s["open"][:] = 0
    s["since"] = min(99.0, s["since"] + beats)
    far = np.abs(np.arange(ROOMS) - 2)
    if s["since"] < 24:
        want = (s["since"] >= far * 1.0) * 1.0
    elif playing:
        want = np.where(far <= 1 + (o.storm > 0.3), 1.0, 0.0) * closing
    else:
        want = np.where(far == 0, 1.0, 0.0) * (0.5 + 0.5 * closing)
    s["open"] = ease(s["open"], want, 0.25, 1.5)
    if ear.beat and playing:
        # Step on through the flat, and turn round at the end of it
        if not 0 < s["room"] + s["way"] < ROOMS - 1 + (o.storm > 0.3):
            s["way"] = -s["way"]
        s["room"] = int(np.clip(s["room"] + s["way"], 0, ROOMS - 1))
        s["warm"][s["room"]] = 1.0
        if s["since"] < 4:
            s["warm"][far <= int(s["since"] + 0.5)] = 1.0
    s["warm"] *= np.exp(-beats / 0.9)
    if ear.snap and playing:
        s["blue"] = 1.0
    s["blue"] *= np.exp(-beats / 0.4)

    # --- the panes: follow the light back from each point to the window it came through -----
    lean, deep = s["lean"]
    u = (x - creep + lean * y + deep * (z - 1.2)) / WIDE + ROOMS / 2
    room = np.floor(u).astype(int)
    known = (room >= 0) & (room < ROOMS)
    room = np.clip(room, 0, ROOMS - 1)
    a = u - np.floor(u)
    half = 0.27 + 0.06 * go * ear.thump
    pane = (np.abs(a - 0.5) < half) & (np.abs(a - 0.5) > 0.035)
    pane = pane & s["glass"] & known
    each = s["open"] * (0.06 + 0.90 * s["warm"] if playing else 0.5 + 0.2 * h.level) * f.knob["sun"]
    if s["since"] < 12:
        each = each + 0.45 * s["open"] * (1 - s["since"] / 12)
    if not playing:
        each = each * (0.9 + 0.5 * h.level)
    if f.pad["cloud"].held:
        each = each * 0.2
    sun = np.where(pane, each[room], 0) * s["front"] * alive
    tint = np.stack([c[k] for k in ("blush", "butter", "linen", "butter", "blush")])
    rgb += sun[:, None] * tint[room]

    # --- what the sun leaves: grey walls, and blue on the snare ---------------------------
    beside = s["open"] * (np.abs(np.arange(ROOMS) - s["room"]) <= 1)  # the sun's room and its neighbours
    shade = np.where(np.abs(a - 0.5) < half, 0, beside[room]) * known * s["front"]
    rgb += (shade * 0.035 * alive)[:, None] * c["dove"]
    rgb += (shade * s["blue"] * go * 0.7)[:, None] * c["sky"]
    rgb += (s["floor"] * ear.rumble * ear.thump * go * 0.4 * closing)[:, None] * c["blush"]

    # --- the door on the front post: a white edge, and the wedge of light it lets in -------------
    ajar = 1.0 if s["since"] < 24 else 0.16 + 0.22 * h.level + 0.25 * go
    s["door"] = float(ease(s["door"], ajar * (0.4 + 0.6 * closing), 0.6, 2.0))
    side = 1 if hour % 2 == 0 else -1
    hinge_x, hinge_z = x * -side + 1.22, 1.22 - z  # from the hinge: into the front, and back into the room
    angle = s["door"] * 1.45
    off = hinge_x * np.sin(angle) - hinge_z * np.cos(angle)
    leaf = (np.abs(off) < 0.07) & (hinge_x * np.cos(angle) + hinge_z * np.sin(angle) > 0.05) & (np.abs(y) > 0.95)
    jamb = (hinge_x < 0.0) & (hinge_z < 0.16)
    white = np.maximum(leaf * 0.9, jamb * (0.16 + 0.25 * h.level + 0.6 * go * ear.crack)) * alive
    rgb *= (1 - 0.8 * (white > 0))[:, None]
    rgb += white[:, None] * c["linen"]
    rgb *= o.light

    # --- dust, lit where the lead is ------------------------------------------------------------
    if h.note:
        s["glint"], s["at"] = 1.0, 2.3 * float(np.clip(h.pitch, 0, 1)) - 1.15
    s["glint"] *= np.exp(-beats / 1.6)
    k = s["speck"]
    drift = (s["phase"][k] + 0.05 * s["creep"] * 8) % 1.0
    twinkle = np.square(np.sin(np.pi * drift * 3))
    near = np.exp(-np.square((y[k] - s["at"]) / 0.42)) * s["glint"]
    motes = (0.22 * pane[k] * s["open"][room[k]] + near * s["front"][k]) * twinkle * f.knob["dust"] * alive * o.hero_light
    rgb[k] += motes[:, None] * c["linen"]
    band = (np.abs(y - s["at"]) < 0.13) & (z > 0.9) & (np.abs(x) > 0.9)
    rgb += (band * s["glint"] * 0.8 * alive * o.hero_light)[:, None] * c["butter"]
    np.clip(rgb, 0, 1, out=rgb)
