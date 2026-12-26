"""The tank at the bottom of a gold mine, waiting for dark matter.

Black liquid fills the frame, ringed top and bottom with forty round glass eyes, all shut to
copper slits. A violet waterline is the only thing awake. With the beat it slops from post
to post on every kick, claps make a few eyes blink at nothing, and the lead opens the eyes
along the front one at a time. At the drop something goes straight through: one blue-white
spark on a front post, a heartbeat's wait, then every eye flares open in rings that spread
from that point, and the track it left hangs slantwise across the dark. In the full parts a
new one comes through every other bar from somewhere else. After the second breakdown they
come in pairs, the tank is filled nearly to the brim, and the eyes have turned to gold.
"""
import numpy as np

from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Dark Matter", "artist": "Allende pres. Magnetic Flux", "bpm": 125, "seconds": 507}
SWATCHES = {"water": "#5a14ff", "foam": "#9a4cff", "copper": "#d0561c", "gold": "#ffb020", "spark": "#a8dcff", "track": "#1a6cff"}

# Where they come in, all on the front, and which way each track leans
HITS = ((1.15, -0.45, 1), (-1.15, 0.35, -1), (0.35, 1.15, 1), (-1.15, -0.6, 1), (1.15, 0.5, -1), (-0.4, -1.1, -1))


def setup(cube):
    xyz = np.array(cube.xyz, np.float32)
    eyes = [c * (1.15 / 1.3) for c in cube.corner_xyz]
    for y in (-1.15, 1.15):
        for along in (-0.70, -0.235, 0.235, 0.70):
            for side in (1.15, -1.15):
                eyes += [np.array([along, y, side]), np.array([side, y, along])]
    eyes = np.array(eyes, np.float32)
    # Each light belongs to at most one eye. ``off`` is how far from the middle of it.
    off = np.abs(xyz[:, None] - eyes[None])
    off[:, 8:][off[:, 8:].max(axis=2) > 0.36] = 9
    far = off.max(axis=2)
    owner = far.argmin(axis=1)
    gap = far.min(axis=1)
    rail = np.flatnonzero((owner >= 8) & (gap < 1))
    run_x = np.abs(xyz[rail, 0] - eyes[owner[rail], 0])
    run_z = np.abs(xyz[rail, 2] - eyes[owner[rail], 2])
    gap[rail] = np.where(np.abs(eyes[owner[rail], 2]) > 1, run_x, run_z)
    gap = np.where(owner < 8, gap * 0.55, gap)  # the corner eyes are the biggest
    mine = np.flatnonzero(gap < 0.24)
    front = np.flatnonzero((eyes[:, 2] > 1) & (eyes[:, 1] > 1))
    x, y, z = xyz.T
    return {"lead": Hero("lead", 290, 1300), "score": Score(), "xyz": xyz, "x": x, "y": np.array(cube.xyz01[:, 1], np.float32),
            "layer": (np.array(cube.xyz01[:, 1]) * 4.5 + 0.55 * x + 0.35 * z).astype(np.float32),
            "eyes": eyes, "mine": mine, "owner": owner[mine], "gap": gap[mine].astype(np.float32),
            "row": front[np.argsort(eyes[front, 0])], "watch": np.flatnonzero(eyes[:, 2] > 1),
            "lit": np.where(z > 0.9, 1.0, 0.65).astype(np.float32),
            "open": np.zeros(len(eyes)), "hot": np.zeros(len(eyes)), "events": [], "due": [], "level": 0.3, "tilt": 0.0, "lean": 1,
            "slop": 0.0, "pos": 0.0, "last": 0, "count": 0, "rise": 0.0, "idle": 0.0, "bright": 0.0}


def render(f, rgb):
    st, c, dt, xyz = f.state, f.colour, f.dt, f.state["xyz"]
    lead = st["lead"]
    s = st["score"].follow(f, lead)
    ear, beats, drive = s.ear, dt / s.span, s.drive
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["events"], st["due"], st["pos"], st["last"] = [], [], 0.0, 0
    late = s.drops >= 2
    hold = float(np.clip((8 - s.togo) / 7, 0, 1))
    full = drive > 0.55 and s.drops > 0 and hold < 0.05

    st["pos"] += beats
    if s.drop:
        st["pos"], st["last"] = 0.0, 0
        st["events"], st["due"] = [], [0.0]
        st["open"][:] = 0
    elif ear.beat:
        st["pos"] += 0.6 * (round(st["pos"]) - st["pos"])
        n = int(round(st["pos"]))
        if n != st["last"]:
            st["last"] = n
            if full and n >= 8 and n % 8 == 0:
                st["due"] = [0.0] + ([2.0] if late else [])
            if full and n % 32 == 28:
                st["due"] = st["due"] + [0.0, 1.0]

    # --- the water -----------------------------------------------------------------
    if ear.beat and drive > 0.5:
        st["lean"], st["slop"] = -st["lean"], 1.0
    st["slop"] *= np.exp(-beats / 0.7)
    breath = 0.5 - 0.5 * np.cos(2 * np.pi * st["pos"] / 16)
    level = 0.18 + 0.30 * breath if drive < 0.5 else 0.74 if late and full else 0.52 if full else 0.42
    level = level * (1 - hold) + 0.13 * hold
    st["level"] += (level - st["level"]) * (1 - np.exp(-beats / 1.2))
    want = st["lean"] * (0.17 + 0.10 * ear.rumble) if drive > 0.5 else 0.03 * np.sin(2 * np.pi * st["pos"] / 8)
    st["tilt"] += (want * (1 - hold) - st["tilt"]) * (1 - np.exp(-beats / 0.22))
    st["rise"] += beats * (0.10 + 0.35 * drive)
    y = st["y"]
    depth = st["level"] + st["tilt"] * st["x"] - y
    band = ((st["layer"] - st["rise"]) % 1.0 < 0.34 + 0.06 * full) & (depth > 0.05)
    line = np.abs(depth) < 0.030 + 0.022 * st["slop"] * drive
    show = st["lit"] * alive
    rgb += c["water"] * (band * show * (0.17 + (0.25 + 0.30 * full) * st["slop"] * drive + 0.12 * ear.rumble))[:, None]
    rgb += (c["water"] * 0.5 + c["foam"] * (0.45 + 0.55 * st["slop"] * drive)) * (line * show)[:, None]

    # --- something goes through ------------------------------------------------------
    if st["due"]:
        st["due"] = [d - beats for d in st["due"]]
        for d in [d for d in st["due"] if d <= 0]:
            st["due"].remove(d)
            hx, hy, way = HITS[st["count"] % len(HITS)]
            st["count"] += 1
            at = np.array([hx, hy, 1.15], np.float32)
            # The track is a thin sheet through the point, seen where it cuts the frame
            face = np.array([0.62 * way, 0.74, 0.26], np.float32)
            sheet = np.flatnonzero(np.abs((xyz - at) @ face) < 0.21)
            near = np.sqrt(np.square(xyz - at).sum(axis=1))
            st["events"] = st["events"][-2:] + [{"t": 0.0, "near": near, "sheet": sheet,
                                                 "eyes": np.sqrt(np.square(st["eyes"] - at).sum(axis=1))}]
    hot = st["open"] * 0
    for e in st["events"]:
        before, e["t"] = e["t"], e["t"] + beats
        t = e["t"] - 1.0  # a heartbeat's wait
        if t < 0.25:
            glow = 1.0 if t < 0 else 1 - t / 0.25
            rgb += c["spark"] * (np.clip((0.42 - e["near"]) / 0.03, 0, 1) * glow * 1.3)[:, None]
        if t >= 0:
            reach = t * 2.4
            lit = (e["eyes"] < reach) & (e["eyes"] >= (before - 1.0) * 2.4 if before > 1.0 else e["eyes"] < reach)
            st["open"][lit], hot[lit] = 1.6, 1.0
            if reach < 4.2:
                ring = np.clip(1.5 - np.abs(e["near"] - reach) / 0.10, 0, 1)
                rgb += c["spark"] * (ring * 0.95)[:, None]
            rgb[e["sheet"]] += (c["track"] * 1.0 + c["spark"] * (0.25 + 0.6 * np.exp(-t))) * (np.clip(1.25 - t / 5.0, 0, 1) * st["lit"][e["sheet"]])[:, None]
    st["events"] = [e for e in st["events"] if e["t"] < 7.5]
    st["hot"] = np.maximum(st["hot"] * np.exp(-beats / 1.8), hot)

    # --- the eyes ----------------------------------------------------------------------
    rng, watch = f.cube.rng, st["watch"]
    if ear.snap and drive > 0.5 and hold < 0.5:  # false alarms, mostly at the front
        st["open"][watch[rng.integers(0, len(watch), 3)]] = 0.95
        st["open"][rng.integers(0, len(st["open"]), 3)] = 0.95
    st["idle"] += beats
    if drive <= 0.5 and st["idle"] > 3.0 and hold < 0.3:
        st["idle"] = 0.0
        st["open"][watch[rng.integers(len(watch))]] = 1.5
    st["open"] *= np.exp(-beats / (1.7 if full else 1.0))
    st["open"][st["open"] < 0.12] = 0
    wide = np.clip(st["open"], 0, 1)[st["owner"]]
    gap, mine = st["gap"], st["mine"]
    lids = 0.022 + 0.19 * wide
    pupil = (gap > 0.045 * wide) | (gap > 9)
    glass = (gap < lids) & pupil
    warm = st["hot"][st["owner"]][:, None]
    iris = c["gold"] if late else c["copper"]
    tone = iris * (0.30 + 0.75 * wide[:, None]) * (1 - 0.75 * warm) + c["spark"] * (1.05 * warm)
    on = np.flatnonzero(glass)
    rgb[mine[on]] = rgb[mine[on]] * 0.1 + tone[on] * (st["lit"][mine[on]] * max(alive, 0.25) * (1 - 0.6 * hold))[:, None]
    # A dark rim round every open eye, so it reads as round
    rim = mine[(wide > 0.3) & (gap >= lids) & (gap < lids + 0.05)]
    rgb[rim] *= 0.1
    rgb *= s.light

    # --- the lead looks along the front row ----------------------------------------------
    if lead.shine > 0.05:
        k = st["row"][int(np.clip(lead.pitch, 0, 0.999) * len(st["row"]))]
        look = (st["owner"] == k) & (gap < 0.03 + 0.2 * lead.shine) & (gap > 0.045)
        rgb[mine[look]] = np.maximum(rgb[mine[look]], (c["foam"] * 0.7 + c["spark"] * 0.4) * lead.shine * alive * s.hero_light)
