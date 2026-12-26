"""The world from a train window, exactly on the beat. Everything heard becomes something outside,
and it all slides past the same way: a tall pale pylon for the kick, a long bridge overhead for the
clap, stubby brick chimneys for the hats. A pylon passes the left post on its kick and the right post on
the next one. The bass heaves the hedges up the posts like hills. Far things go slower than near ones. Only the sun stays
still, in one top corner, and throws its rays down the frame with each note of the shimmering
guitar. Whatever passes in front of the sun shades it.

At the drop a second train comes the other way on the near side. Its long dark carriages black out
the view, and once a beat the gap between two of them sweeps across and shows a blazing gold valley.
Eight bars later it has gone and we're out in the open, among gold fields. Then the line curves, so
the whole country swings round and slides off along the other sides of the cube. In a breakdown
there are only hedges in the dusk, going by slowly, and a low swollen sun.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Chemical Brothers - Come With Us - 04 - Star Guitar", "artist": "", "bpm": 126.99, "seconds": 387}
SWATCHES = {"lilac": "#7a58d8", "pale": "#d6c4ff", "sun": "#fff0cc", "brick": "#d63a18", "gold": "#ffa800"}
KNOBS = {"sun": Knob(1.0, 0.2, 1.5), "speed": Knob(1.0, 0.4, 2.0), "valley": Knob(1.0, 0.2, 1.4)}
PADS = {"train": Pad("hold", "gold"), "pylon": Pad("fire", "pale")}
PYLON, BRIDGE, CHIMNEY = 0, 1, 2
PACE = (2.40, 1.25, 0.70)  # metres a beat: near (post to post), middling, far
GRID = np.linspace(-2.2, 2.2, 441, dtype=np.float32)


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    rng = cube.rng
    hedge = np.repeat(rng.random(48) < 0.42, 8).astype(np.float32)   # blocks of 0.4 m
    field = np.repeat(rng.choice([0.0, 0.35, 1.0], 24), 16).astype(np.float32)  # 0.8 m
    corner = np.array([-1.15, 1.15, 1.15], np.float32)
    off = np.abs(cube.xyz - corner)
    ray = np.sort(off, axis=1)  # on one of the sun's three edges two of these are small
    return {"hero": Hero("lead", 300, 1100), "score": Score(), "x": x, "y": y, "z": z,
            "hedge": hedge, "field": field, "sun_gap": np.sqrt((off**2).sum(1)),
            "ray": np.where(ray[:, 1] < 0.24, ray[:, 2], 9.0), "things": [], "gone": 0.0, "turn": 0.0,
            "train": 0.0, "glint": 0.0, "last": 9.0, "bridge": 9.0, "swell": 0.0, "roof": np.flatnonzero(y > 0.93), "after": np.zeros(cube.n, np.float32),
            "bend": 0, "scene": 0, "heave": 0.0}


def render(f, rgb):
    v, c, k = f.state, f.colour, f.knob
    h = v["hero"]
    s = v["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        v["things"], v["train"], v["scene"] = [], 0.0, s.scene
        v["after"][:] = 0
    y = v["y"]
    awake = min(1.0, 0.25 + 2.5 * f.energy) if f.energy > 0.01 else 0.12
    way = -1 if f.reverse else 1

    # --- the line curves, and all of the country swings round with it
    if s.drop or s.storm > 0.4 and s.scene != v["scene"] and s.scene % 2 == 0:
        v["bend"] += 1
    v["scene"] = s.scene
    aim = (v["bend"] // 2 % 2) * np.pi / 2
    v["turn"] += (aim - v["turn"]) * (1 - np.exp(-beats / 3))
    co, si = np.cos(v["turn"]), np.sin(v["turn"])
    along = co * v["x"] + si * v["z"]
    side = co * v["z"] - si * v["x"]  # above zero is the near side, where the other train runs

    spot = np.clip((along + 2.2) * 100 + 0.5, 0, 440).astype(np.int32)

    train = f.pad["train"].held or s.storm > 0.45 and s.scene % 2 == 0
    v["train"] += (train - v["train"]) * (1 - np.exp(-beats / (0.05 if train else 1.0)))
    storm = float(np.clip((s.storm - 0.6) / 0.3, 0, 1))  # an opening verse is not a valley
    passing = v["train"]
    pace = beats * k["speed"] * way
    v["gone"] += pace * (0.35 if s.calm > 3 else 0.62)

    # --- new things come into view as they're heard
    v["last"] += beats
    things = v["things"]
    busy = s.drive * (1 - storm)  # the beat is on but we're not in the valley yet
    if ear.beat and (s.drive > 0.5 or ear.beats % 2 == 0) or f.pad["pylon"].pressed:
        things.append([PYLON, -1.2 * way])
    v["bridge"] += beats
    if ear.snap and v["bridge"] > 1.6:
        things.append([BRIDGE, -1.4 * way])
        v["bridge"] = 0.0
    if ear.air > 0.55 and v["last"] > 0.9 and not ear.beat:
        things.append([CHIMNEY, -1.35 * way])
        v["last"] = 0.0
    for one in things:
        one[1] += pace * PACE[one[0]]
    v["things"] = things = [one for one in things if abs(one[1]) < 2.1][-22:]

    # --- hedges at dusk, or fields of gold once we're through
    v["heave"] += (max(ear.thump, 0.6 * ear.rumble) - v["heave"]) * (1 - np.exp(-beats / 0.08))
    low = y < np.where(side > 0.9, -0.93 + 0.9 * v["heave"] * busy, -0.93)  # hills only on the near side
    place = ((along - v["gone"]) * 20).astype(int) % 384
    dusk = np.maximum(v["hedge"][place], y > -0.93) * (low & (np.abs(side) > 0.9)) * (0.26 if s.calm > 3 else 0.2 + 0.4 * busy * (0.4 + 0.6 * v["heave"]))
    rgb += c["lilac"] * (dusk * awake * (1 - storm))[:, None]
    if s.calm > 3:  # far hills, a thin line at a different height on each post
        hill = 0.35 * np.sin(1.3 * (along - v["gone"])) + 0.2 * np.sin(2.9 * along - 1.7 * v["gone"]) - 0.25
        rgb += c["pale"] * ((np.abs(y - hill) < 0.05) * 0.5 * awake)[:, None]
        rgb += c["lilac"] * ((y < hill) * (y > hill - 0.45) * 0.20 * awake)[:, None]
    if storm > 0.05 and passing < 0.9:
        land = v["field"][((along - 1.6 * v["gone"]) * 20).astype(int) % 384] * (y < -0.6)
        rgb += c["gold"] * (land * (0.75 + 0.45 * ear.thump) * storm * (1 - passing) * k["valley"])[:, None]

    shade = 1.0
    spots = [np.array([p for kind, p in things if kind == which], np.float32) for which in range(3)]
    if passing < 0.9 or storm < 0.45:
        near, roof, far = side > 0.9, v["roof"], (y < -0.55) & (side > 0.9)
        gap = [np.abs(GRID[:, None] - at).min(1) if len(at) else None for at in spots]
        if len(spots[PYLON]):  # a mast with a crossbar, on our side of the line
            d = gap[PYLON][spot]
            shape = near & (d < np.where(y > 0.93, 0.34, 0.17))
            rgb += c["pale"] * (shape * (0.75 + 0.35 * storm) * awake)[:, None]
        if len(spots[BRIDGE]):
            d = gap[BRIDGE][spot[roof]]
            rgb[roof] += c["lilac"] * ((d < 0.38) * (0.85 + 0.2 * storm) * awake)[:, None]
        if len(spots[CHIMNEY]):
            rgb += c["brick"] * (far & (gap[CHIMNEY][spot] < 0.13))[:, None] * (0.95 * awake)
    for p in spots[PYLON]:
        if abs(p - (-co + si) * 1.15) < 0.25:
            shade = 0.5

    # --- the other train
    if passing > 0.02:
        a = f.audio
        gap = (1.75 - 3.5 * (a.beat % 1.0)) * way  # the other way, once a beat
        behind = (along - gap) * way  # it has just gone by here
        hole = np.abs(along - gap) < 0.42
        v["after"] *= np.exp(-beats / 0.26)
        np.maximum(v["after"], hole, out=v["after"])
        near = side > 0
        rgb *= (1 - passing * np.where(near, 0.98, 0.94))[:, None]
        # A row of lit windows down the near side
        w = (behind / 3.5 * 4) % 1.0
        glass = near & (w > 0.45) & (y > 1.2) & ~hole
        rgb += c["lilac"] * (glass * 0.60 * passing)[:, None]
        view = np.where(near, np.maximum(hole, 0.8 * v["after"] ** 2 * (v["after"] > 0.5)), np.where(v["after"] > 0.42, v["after"], 0))
        rgb += c["gold"] * (view * passing * k["valley"] * (1.1 + 0.25 * ear.thump))[:, None]
        rgb += c["sun"] * (hole * near * 0.25 * passing)[:, None]
    else:
        v["after"][:] = 0
    rgb *= s.light * (1 - 0.35 * h.shine)

    # --- the sun, the one thing that keeps still
    if h.note:
        v["glint"] = 1.0
    v["glint"] *= np.exp(-beats / 0.4)
    v["swell"] += ((s.calm > 3) - v["swell"]) * (1 - np.exp(-beats / 6))
    size = 0.36 + 0.14 * h.level + 0.30 * v["swell"]
    disc = np.clip((size - v["sun_gap"]) / 0.05, 0, 1)
    reach = size + 0.10 + 1.0 * v["glint"] * (0.5 + 0.5 * h.pitch)
    rays = (v["ray"] < reach) * np.clip(1 - v["ray"] / (reach + 0.2), 0, 1)
    power = k["sun"] * awake * s.hero_light * shade
    rgb *= (1 - 0.9 * np.maximum(disc, rays * h.shine))[:, None]
    warm = c["sun"] + (c["gold"] - c["sun"]) * (0.7 * v["swell"])
    rgb += warm * (disc * (0.55 + 0.6 * max(h.level, v["glint"])) * power)[:, None]
    rgb += c["sun"] * (rays * (1 - disc) * (1.2 * v["glint"]) * power)[:, None]
    f.light("train", c["gold"], 0.3 + 0.7 * storm)
