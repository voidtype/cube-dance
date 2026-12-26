"""A frog chorus at a pond. Every corner is a frog, and its throat is a lime balloon that swells out along the three
edges it sits on, with a pale rim where the skin is tightest. The bass is the croak. One frog starts, then three
answer each other, then eight try to outshout each other. Each croak sends a ring across the water, which is the
bottom square. The drop is one gigantic bullfrog: a single green globe in the middle of the cube that inflates until
it presses on the middle of every edge at once. After that two bullfrogs duel from the left and right faces, a pink
tongue snaps fireflies off the frame on the snares, and the globe learns to leap. The second time it's a poison dart
frog: hot orange with black bands.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, inside

API = 1
SONG = {"title": "Turn Up (The Music) (Original)", "artist": "Camo & Krooked", "bpm": 175, "seconds": 289}
SWATCHES = {"lime": "#7dff00", "moss": "#0b5a00", "rim": "#f0ffb0", "pond": "#007a8c", "tongue": "#ff2f7d",
            "dart": "#ff5a00", "firefly": "#ffd24a"}
KNOBS = {"puff": Knob(1.0, 0.6, 1.3), "tongue": Knob(1.0, 0, 1.5)}
PADS = {"croak": Pad("fire", "lime"), "tongue": Pad("fire", "tongue"), "bullfrog": Pad("hold", "dart")}
AXES = (4, 2, 1)
ORDER = (3, 6, 0, 5, 2, 7, 1, 4)  # who joins the chorus, and in what order


def setup(cube):
    xyz = cube.xyz.astype(np.float32)
    seat = np.asarray(cube.corner_xyz, np.float32)
    return {"hero": Hero("bass", 60, 260), "score": Score(), "at": Place(cube), "xyz": xyz,
            "gap": np.linalg.norm(xyz[:, None] - seat[None], axis=2).astype(np.float32), "seat": seat,
            "floor": xyz[:, 1] < -1.1, "flies": Walkers(cube, 7), "puff": np.zeros(8), "want": np.zeros(8),
            "turn": 0, "rings": [], "licks": [], "globe": 0.0, "clock": 0.0, "duel": 0, "wait": 0.0, "side": np.zeros(2)}


def balloon(rgb, away, size, body, rim, light, bands=False):
    """A tight round skin, seen where the frame cuts it. ``away`` is metres from its middle."""
    if size < 0.05:
        return
    skin = inside(away - size, 0.012)
    edge = skin * (away > size - 0.085)
    fill = skin * (0.34 + 0.66 * np.clip(away / size, 0, 1) ** 3)
    if bands:
        fill = fill * (np.floor(away / 0.055).astype(int) % 3 != 0)
    rgb += body * (fill * light * 0.8)[:, None]
    rgb += rim * (edge * light)[:, None]


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, xyz = s.ear, st["xyz"]
    db = 0.0 if f.freeze else f.dt / s.span
    if f.discontinuity:
        st["rings"], st["licks"] = [], []
    st["clock"] += db
    st["wait"] -= db
    alive = min(1.0, 3 * f.energy)
    giant = f.pad["bullfrog"].held
    playing = s.drops > 0 and s.drive > 0.45 or s.since < 16 or giant
    scene = 0 if giant or s.since < 32 else (0, 1, 2, 3, 4)[int(s.since // 32) % 5]
    if s.drops % 2 == 0 and s.drops and not giant:
        scene = (3, 1, 0, 4, 2)[int(s.since // 32) % 5]
    if not playing:
        scene = -1
    dart = s.drops > 0 and s.drops % 2 == 0 and playing
    body, rim = (c["dart"], c["firefly"]) if dart else (c["lime"], c["rim"])

    # --- who croaks ---------------------------------------------------------------
    crowd = 8 if scene == 2 else 1 if s.opened < 32 or s.drive < 0.4 else 3 if s.opened < 80 and not s.drops else 8
    croak = (h.note or ear.beat and ear.beats % 4 == 0 or f.pad["croak"].pressed) and st["wait"] <= 0
    if croak:
        st["wait"] = 0.45
        st["turn"] += 1
        st["duel"] = 1 - st["duel"]
        if scene in (-1, 2):
            n = st["turn"]
            who = [ORDER[0]] if crowd == 1 else [ORDER[n % 3]] if crowd == 3 else [ORDER[n % 8], ORDER[(n * 3 + 4) % 8]]
            for k in who:
                st["want"][k] = 1.0
                st["rings"] = st["rings"][-4:] + [[0.0, k]]
    st["want"] *= np.exp(-db / 0.9)
    size = np.minimum(1.0, 1.25 * st["want"]) * (0.7 + 0.3 * h.level)
    st["puff"] += (size - st["puff"]) * (1 - np.exp(-f.dt / np.where(size > st["puff"], 0.035, 0.12)))

    # --- the pond: a still line of water, and rings from every croak
    water = c["pond"]
    rgb += water * (st["floor"] * (0.16 + 0.08 * np.sin(5 * xyz[:, 0] + 3 * xyz[:, 2] + st["clock"])) * alive)[:, None]
    for ring in st["rings"]:
        ring[0] += db
        if ring[0] < 5:
            far = st["gap"][:, ring[1]]
            wave = (np.abs(far - 0.75 * ring[0]) < 0.06) | (np.abs(far - 0.75 * ring[0] + 0.24) < 0.035)
            rgb += water * (wave * st["floor"] * alive * 1.3 * (1 - ring[0] / 5))[:, None]

    # --- fireflies, and the tongue that takes them
    st["flies"].move(db * 0.11)
    few = 7 if scene in (-1, 4) else 3
    blink = np.square(np.sin(st["clock"] * 0.4 + np.arange(7) * 2.1))
    dots = st["flies"].light(0.13)[:, :few] @ (0.25 + 0.75 * blink[:few])
    rgb += c["firefly"] * (dots * alive * (0.9 if scene in (-1, 4) else 0.5))[:, None]
    lick = ear.snap and scene in (2, 4) and (not st["licks"] or st["licks"][-1][0] > 0.9)
    if lick or f.pad["tongue"].pressed:
        n = st["turn"] + len(st["licks"])
        a = ORDER[(n * 5 + ear.beats) % 8]
        st["licks"] = st["licks"][-2:] + [[0.0, a, AXES[(n + ear.beats) % 3]]]

    # --- the corner frogs
    if scene in (-1, 2):
        for k in range(8):
            balloon(rgb, st["gap"][:, k], 1.2 * st["puff"][k] * f.knob["puff"], body, rim, alive * (0.65 + 0.45 * h.level))
            if k in ORDER[:crowd]:  # a sitting frog keeps its eyes open
                rgb[f.cube.corner[k]] += c["moss"] * (0.5 * alive)
    if scene == 4:  # only eyes in the dark
        for k in range(8):
            rgb[f.cube.corner[k]] += body * (alive * 0.45 * (np.sin(st["clock"] * 0.7 + 2.4 * k) > -0.75))

    # --- the bullfrogs
    if scene in (0, 3):
        full = np.clip(1.86 * min(1.0, (s.since / 0.5) ** 0.6 if s.since < 0.5 and not giant else 1.0), 0, 2)
        push = -0.06 + 0.13 * h.level + 0.035 * ear.thump
        st["globe"] += (push - st["globe"]) * (1 - np.exp(-f.dt / (0.03 if push > st["globe"] else 0.11)))
        middle = np.zeros(3, np.float32)
        r = full + st["globe"] * f.knob["puff"]
        if scene == 3:  # it leaps: up and over, two beats each way
            way = st["clock"] / 4 * np.pi
            middle[:] = 0.42 * np.sin(way), 0.55 * abs(np.sin(2 * way)) - 0.2, 0.42 * np.cos(way)
            r -= 0.10
        away = np.sqrt(np.square(xyz - middle).sum(axis=1))
        lit = np.clip((r - away) / 0.02, 0, 1)
        # Solid when it first fills up. After that it's a thin skin, and you see through the middle.
        solid = max(np.clip(3 - s.since / 2, 0, 1), 0.10)
        deep = solid + (1 - solid) * np.clip(1.5 - (r - away) / 0.10, 0, 1)
        if dart:
            lit = lit * (np.floor(g.arm * 9).astype(int) % 3 != 0)
        rgb += (body * deep[:, None]) * (lit * alive)[:, None]
        rgb += rim * ((np.abs(r - away - 0.018) < 0.02) * alive * 1.1)[:, None]
        if s.since < 6:  # the shout goes out from the middle of each edge to the corners
            t = s.since
            shout = np.abs((1 - g.arm) - t * 0.42 % 1.0) < 0.05
            rgb += rim * (shout * np.exp(-t / 2.5) * alive)[:, None]
    if scene == 1:
        goal = np.array([1.0 - st["duel"], float(st["duel"])]) * (0.55 + 0.45 * h.level)
        st["side"] += (goal - st["side"]) * (1 - np.exp(-f.dt / 0.05))
        for k, x in enumerate((-1.3, 1.3)):
            away = np.sqrt(np.square(xyz - np.array([x, 0, 0], np.float32)).sum(axis=1))
            balloon(rgb, away, (1.20 + 0.52 * st["side"][k]) * f.knob["puff"], body if k else c["firefly"] * 0.7 + body * 0.3,
                    rim, alive * (0.25 + 0.85 * st["side"][k]), dart)
    rgb *= s.light

    for one in st["licks"]:
        one[0] += db
        out = np.sin(np.pi * np.clip(one[0] / 1.1, 0, 1)) ** 0.7
        if one[0] < 1.1:
            idx, along = f.cube.route(one[1], one[1] ^ one[2])
            on = along < 0.95 * out
            tip = on & (along > 0.95 * out - 0.07)
            rgb[idx] = np.where(on[:, None], c["tongue"] * f.knob["tongue"] * (0.8 + 0.5 * tip)[:, None] * alive * s.hero_light, rgb[idx])
    f.light("croak", c["lime"], 0.2 + 0.8 * h.level)
    f.light("bullfrog", c["dart"], 0.3 + 0.7 * ear.thump)
