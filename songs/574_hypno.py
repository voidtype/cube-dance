"""A hypnotist's disc. Black and cream spiral arms turn on the front face only and seem to screw inwards for
ever, while one teal dot swings slow as a pendulum along the bottom. Every note of the riff jerks the disc on
a notch and burns one arm white. Before the drop the disc goes out and the dot stops dead in the middle.
Fingers snap, and the spiral runs backwards: it unwinds outwards through the whole depth of the frame like a
corkscrew. Then the eyes open: two discs, front and back, turning against each other, and a disc that swings
round the cube like a revolving door.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Hypno (Extended Mix)", "artist": "Funkin Matt", "bpm": 130, "seconds": 359}
SWATCHES = {"cream": "#ffc56b", "white": "#ffeccb", "teal": "#00cfae", "wax": "#8a4a12"}
TAU = 2 * np.pi


def setup(cube):
    g = Place(cube)
    # The pendulum hangs over the front: along the bottom rail, and a little way up a post at each end
    front = np.flatnonzero((g.z > 0.70) & ((g.up < 0.14) | (np.abs(g.x) > 0.70)) & (g.up < 0.62))
    x, up = g.x[front], g.up[front] * 2
    swing = np.where(np.abs(x) > 0.86, np.sign(x) * (1 + np.maximum(up - 0.14, 0)), x)
    return {"hero": Hero("lead", 300, 1500), "score": Score(), "at": g, "front": front, "swing": swing.astype(np.float32),
            "all": np.arange(cube.n), "face": np.flatnonzero(g.z > 0.70), "back": np.flatnonzero(g.z < -0.70),
            "turn": 0.0, "speed": 0.0, "clock": 0.0, "twist": 0.0, "arm": 0, "burn": [], "still": 0.0, "snap": 9.0, "door": 0.0,
            "tick": 0.0}


def wrap(a):
    return (a + 0.5) % 1.0 - 0.5


def disc(s, f, rgb, idx, arms, width, turn, screw, twist, bright, burn=1.0, yaw=None, tail=0.0):
    """Spiral arms cut by the frame. Hard cream blocks, black between them."""
    g, c = s["at"], f.colour
    x, y, z = g.x[idx], g.y[idx], g.z[idx]
    if yaw is not None:  # a disc standing in the cube, turning about a post through its middle
        a, b = np.cos(yaw), np.sin(yaw)
        x, z = a * x - b * z, b * x + a * z
        keep = np.abs(z) < 0.42
        idx, x, y, z = idx[keep], x[keep], y[keep], z[keep]
    rho = np.maximum(np.abs(x), np.abs(y))
    phase = arms * np.arctan2(y, x) / TAU + screw * rho + twist * z - turn
    near = phase % 1.0
    on = near < width
    rgb[idx] += c["cream"] * (on * bright)[:, None]
    if tail:
        rgb[idx] += c["wax"] * ((near >= width) * (near < width + tail) * bright * 0.6)[:, None]
    which = np.floor(phase) % arms
    for age, arm in s["burn"]:  # the riff: one arm at a time, white hot
        rgb[idx] += c["white"] * (on * (which == arm % arms) * np.exp(-age / 0.45) * burn)[:, None]


def render(f, rgb):
    s, c = f.state, f.colour
    h, g = s["hero"], s["at"]
    sc = s["score"].follow(f, h)
    ear, beats = sc.ear, f.dt / sc.span
    if f.discontinuity:
        s["burn"], s["snap"] = [], 9.0
    alive = min(1.0, 3 * f.energy)
    storm = sc.storm > 0.6 and sc.since < 900
    s["tick"] = 1.0 if ear.beat else s["tick"] * np.exp(-beats / 0.4)
    if sc.drop:
        s["snap"], s["clock"] = 0.0, 0.0
    s["snap"] += beats
    if h.note:
        s["arm"] += 1
        s["burn"] = s["burn"][-2:] + [[0.0, s["arm"]]]
        s["speed"] += 0.35
    s["burn"] = [[a + beats * (0.25 if h.on and i == len(s["burn"]) - 1 else 1), k] for i, (a, k) in enumerate(s["burn"]) if a < 2]
    pull = ear.lift * (sc.drive < 0.5) if not storm else 0.0
    # Inwards until the snap, outwards after it
    steady = -0.30 if storm else 0.125 + 0.30 * pull
    s["speed"] *= np.exp(-beats / 0.5)
    s["turn"] = (s["turn"] + beats * (steady + (-1 if storm else 1) * s["speed"] * 0.5)) % 12
    s["twist"] += ((0.85 if storm else 0.0) - s["twist"]) * (1 - np.exp(-beats / 0.8))
    pump = 0.75 + 0.35 * s["tick"] * sc.drive
    act = (sc.scene + sc.drops - 1) % 4 if storm else -1
    lit = alive * pump
    if not storm:
        acts = min(2, sc.ear.beats // 32) if not sc.drops else 2
        arms = (1, 2, 3)[acts]
        if sc.drive > 0.5:  # black and cream, bold, turning with the kick
            disc(s, f, rgb, s["face"], arms, (0.24, 0.30, 0.38)[acts], s["turn"], 1.3, 0.0, 0.85 * lit)
        else:  # deeper: thinner arms, more of them, drawn in tighter as the build pulls
            disc(s, f, rgb, s["face"], 3, 0.16 + 0.14 * pull, s["turn"], 1.3 + 1.6 * pull, 0.0, (0.55 + 0.4 * pull) * alive, tail=0.12)
    else:
        opened = -1.2 + 1.5 * s["snap"]  # the spiral spreads from the front face back through the frame
        if act == 0:
            idx = s["all"][-g.z < opened] if s["snap"] < 2 else s["all"]
            disc(s, f, rgb, idx, 3, 0.27, s["turn"], 1.3, s["twist"], 1.0 * lit)
        elif act == 1:  # two eyes, turning against each other
            for idx, way in ((s["face"], 1), (s["back"], -1)):
                disc(s, f, rgb, idx, 3 if way > 0 else 2, 0.40, way * s["turn"], 1.3 * way, 0.0, 1.0 * lit)
            rail = s["all"][(np.abs(g.z) < 0.68)]
            spark = np.abs(wrap(np.abs(g.z[rail]) * 0.5 - s["clock"] * 0.5)) < 0.07
            rgb[rail] += c["teal"] * (spark * 0.8 * alive)[:, None]
        elif act == 2:  # the revolving door
            s["door"] = s["clock"] * TAU / 16
            disc(s, f, rgb, s["all"], 4, 0.55, s["turn"], 1.3, 0.0, 1.15 * lit, yaw=s["door"])
        else:  # one fat arm, wound twice round the whole depth
            idx = s["all"][-g.z < opened] if s["snap"] < 2 else s["all"]
            disc(s, f, rgb, idx, 1, 0.24, s["turn"] * 0.7, 0.35, 1.6 * s["twist"], 1.1 * lit)
        if s["snap"] < 1.2:  # the snap: a hard square flies off the front rails to the back
            ring = np.abs(-g.z - opened) < 0.13
            rgb += c["white"] * (ring * 1.2)[:, None]
    rgb *= sc.light

    # --- the dot. Eight beats there and back, slowest at the ends. It stops before the drop
    still = 1.0 if sc.togo < 2.5 else 0.0
    s["still"] += (still - s["still"]) * (1 - np.exp(-beats / 0.25))
    s["clock"] += beats
    wide = 1.62 if storm else 1.25
    place = wide * np.cos(s["clock"] * TAU / 8 + 0.4) * (1 - s["still"])
    idx, d = s["front"], np.abs(s["swing"] - place)
    size = 0.17 + 0.05 * s["tick"] * sc.drive
    dot = d < size
    halo = (d >= size) & (d < size + 0.16)
    rgb[idx] *= np.where(d < size + 0.16, 0.0, 1.0)[:, None]  # it always has black round it
    rgb[idx] += c["teal"] * (dot * 1.3 * max(alive, 0.3))[:, None]
    if sc.drive < 0.5:  # in the quiet it leaves its path behind
        back = np.sign(-np.sin(s["clock"] * TAU / 8 + 0.4))
        trail = (s["swing"] - place) * -back
        rgb[idx] += c["teal"] * (~halo * (trail > size) * np.clip(1 - trail / 0.6, 0, 1) * 0.25 * alive * (1 - s["still"]))[:, None]
