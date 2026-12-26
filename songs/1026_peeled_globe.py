"""A small sea-green globe sits on the front of the frame and rolls slowly from corner to corner, its
meridians turning. As the singer goes on it is peeled like an orange: long tapering strips of rind reach out
from it both ways round the front, and before the drop the map lies nearly flat across everything.

The drop rolls the map back up with us on the inside: from the middle of the front outwards the world
closes round the cube behind an orange seam. Dark sea, green land with hard coasts, meridians sweeping by.
The kick shoves the globe round, the bass lowers the sea so the land swells, and the snare sends a line
of latitude over it. Each syllable lights a city on the front. Every eight bars the world finds another axis:
spinning east, tumbling over the pole, two halves turning against each other, then only bare rind and lines.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "My World Ft Giovanca", "artist": "Noisia", "bpm": 172, "seconds": 293}
SWATCHES = {"sea": "#0a3f9a", "land": "#06c46a", "coast": "#7dffc0", "rind": "#ff7410", "city": "#fff6d8"}


def setup(cube):
    at, rng = Place(cube), cube.rng
    xyz = np.asarray(cube.xyz, np.float32)
    # A made-up world: smooth heights that wrap east to west, every height equally common
    noise = np.fft.rfft2(rng.standard_normal((128, 256)))
    fy, fx = np.fft.fftfreq(128)[:, None] * 128, np.fft.rfftfreq(256)[None] * 256
    high = np.fft.irfft2(noise * np.exp(-np.square(fx / 5.0) - np.square(fy / 4.0)))
    high = (np.argsort(np.argsort(high.ravel())) / high.size).reshape(128, 256).astype(np.float32)
    depth = np.clip((at.z + 1) / 2, 0, 1)
    face = np.flatnonzero(at.z > 0.85)
    return {
        "hero": Hero("voice", 280, 1200), "score": Score(), "at": at, "xyz": xyz,
        "way": xyz / np.linalg.norm(xyz, axis=1, keepdims=True), "high": high,
        "front": (0.08 + 0.92 * depth**1.7).astype(np.float32), "face": face, "town": np.flatnonzero(at.z > 0.2), "pick": np.flatnonzero(at.z > -0.75),
        "ring": (np.arctan2(at.y, at.x) / TAU % 1.0).astype(np.float32),
        "wide": (np.abs(np.arctan2(at.x, at.z)) / np.pi).astype(np.float32),
        "spin": 0.0, "tilt": 0.4, "shove": 0.0, "place": 0.125, "goal": 0.125, "reach": 0.2, "world": 0.0,
        "bands": [], "cities": [], "own": 0.0,
    }


def _turn(yaw, pitch):
    a, b, p, q = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    return (np.array([[1, 0, 0], [0, p, -q], [0, q, p]]) @ np.array([[a, 0, b], [0, 1, 0], [-b, 0, a]])).astype(np.float32)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, front = st["hero"], st["front"]
    s = st["score"].follow(f, h)
    ear, beats, drive = s.ear, dt / s.span, s.drive
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["bands"].clear()
        st["cities"].clear()
        st["reach"], st["world"] = 0.2, 0.0

    def ease(name, to, up, down=None):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up)))

    if s.drop:
        st["world"], st["reach"] = 1.0, 0.05
    ease("world", float(np.clip(drive * 1.6 - 0.4, 0, 1)) if s.drops or s.opened > 64 else 0.0, 1.0, 3.0)
    world, scene = st["world"], s.scene % 4
    second = s.drops >= 2

    # --- how the world turns ------------------------------------------------------------------
    if ear.kick and drive > 0.4:
        st["shove"] = 1.0
    st["shove"] *= np.exp(-beats / 0.3)
    go = beats * (0.035 + 0.05 * drive + 0.26 * st["shove"] * drive) * TAU / 2
    if scene == 1:
        st["tilt"] += go
    else:
        st["spin"] = (st["spin"] + go * (-1 if second else 1)) % TAU
        home = 0.4 if scene != 3 else 1.1
        st["tilt"] += ((home - st["tilt"] + np.pi) % TAU - np.pi) * (1 - np.exp(-beats / 3))

    if world > 0.01:
        pick, near_ = st["pick"], front[st["pick"]]     # everything but the far side
        inner = rgb[pick]
        # --- inside the globe -----------------------------------------------------------------
        w = st["way"][pick] @ _turn(st["spin"], st["tilt"]).T
        lat = np.arcsin(np.clip(w[:, 1], -1, 1)) / np.pi + 0.5
        lon = np.arctan2(w[:, 0], w[:, 2]) / TAU
        if scene == 2:   # the two halves turn against each other
            lon = np.where(st["at"].y[pick] > 0, lon, -lon + 0.31)
        lon = lon % 1.0
        high = st["high"][np.clip(lat * 127, 0, 127).astype(int), (lon * 256).astype(int) % 256]
        shore = 0.76 - 0.20 * ear.rumble - 0.04 * s.storm
        land = np.clip((high - shore) / 0.012, 0, 1)
        coast = land * np.clip(1 - (high - shore) / 0.055, 0, 1)
        level = (0.30 + 0.25 * s.storm + 0.35 * ear.thump + 0.15 * ear.rumble) * world * alive
        bare = scene == 3
        green, line = (c["rind"], c["land"]) if bare else (c["land"], c["coast"])
        inner += green * (land * level * (0.9 if bare else 0.8) * near_)[:, None]
        inner += c["coast"] * (coast * level * 0.7 * near_)[:, None]
        # meridians, drawn on the sea only. Their width is even in metres, so they pinch out at the poles.
        k = lon * 12
        off = np.abs(k - np.floor(k + 0.5)) / 12 * TAU * np.cos((lat - 0.5) * np.pi)
        grid = np.clip((0.050 + 0.02 * bare - off) / 0.015, 0, 1) * (1 - land)
        inner += line * (grid * (0.35 + 0.35 * ear.air + 0.2 * bare) * world * alive * near_)[:, None]
        inner += c["sea"] * ((1 - land) * (1 - grid) * 0.10 * world * alive * near_)[:, None]
        # the snare: a line of latitude goes from pole to pole
        if ear.snap and drive > 0.4:
            st["bands"] = st["bands"][-2:] + [0.0]
        for i, gone in enumerate(st["bands"]):
            st["bands"][i] = gone = gone + beats * 0.75
            band = np.clip((0.055 - np.abs(lat - gone)) / 0.012, 0, 1)
            inner += c["rind"] * (band * np.clip(1.4 - gone, 0, 1) * 0.85 * world * near_)[:, None]
        st["bands"] = [b for b in st["bands"] if b < 1.05]
        # the drop: the map closes round us from the middle of the front, seam first
        if s.since < 2.5:
            seam = 0.10 + s.since * 0.5
            inner *= np.clip((seam - st["wide"][pick]) / 0.02, 0, 1)[:, None]
            inner += c["rind"] * (np.clip((0.07 - np.abs(st["wide"][pick] - seam)) / 0.02, 0, 1) * 0.95)[:, None]
            inner *= 1 + 0.6 * np.exp(-s.since)
        rgb[pick] = inner

    if world < 0.99:
        # --- the little globe and its rind --------------------------------------------------------
        calm = (1 - world) * alive
        if h.note:
            st["goal"] += 0.018
        st["goal"] += beats * 0.006
        st["place"] += (st["goal"] - st["place"]) * (1 - np.exp(-beats / 0.8))
        ang = st["place"] * TAU
        out = np.array([np.cos(ang), np.sin(ang)])
        out = out / np.abs(out).max() * 1.25
        gap = st["xyz"] - np.array([out[0], out[1], 1.25], np.float32)
        far = np.linalg.norm(gap, axis=1)
        size = 0.62 + 0.10 * h.level
        ball = np.clip((size - far) / 0.02, 0, 1)
        lon = np.arctan2(gap[:, 0], gap[:, 2]) / TAU - st["place"] * 4
        slice_ = np.abs(lon * 10 % 1.0 - 0.5) * 2
        rgb += c["land"] * (ball * (0.18 + 0.6 * (slice_ > 0.55)) * calm)[:, None]
        rgb += c["coast"] * (np.clip((0.06 - np.abs(far - size)) / 0.02, 0, 1) * 0.6 * calm)[:, None]
        # the longer the song waits, the further it is peeled
        near = float(np.clip(1 - s.togo / 32, 0, 1))
        ease("reach", 0.52 if near > 0 else min(0.46, 0.32 + 0.05 * (s.ear.beats % 128) / 16), 10.0, 6.0)
        apart = np.abs((st["ring"] - st["place"] + 0.5) % 1.0 - 0.5)
        gore = np.abs((apart * 22 - 0.5 * near) % 1.0 - 0.5) * 2
        taper = np.clip(1 - apart / max(st["reach"], 0.02), 0, 1) ** 0.6
        rind = np.clip((0.85 * taper - gore) / 0.12, 0, 1) * (1 - ball)
        pith = np.clip((0.35 * taper - gore) / 0.10, 0, 1)
        shine = (0.40 + 0.35 * ear.voice + 0.2 * ear.thump) * calm
        rgb += c["rind"] * (rind * shine * front)[:, None]
        rgb += c["city"] * (rind * pith * shine * 0.45 * front)[:, None]
    rgb *= s.light

    # --- the singer: a city lights up on the front for every syllable -----------------------------
    if h.note:
        spot = st["xyz"][st["face"][int(f.cube.rng.integers(len(st["face"])))]]
        st["cities"] = st["cities"][-4:] + [[0.0, np.linalg.norm(st["xyz"][st["town"]] - spot, axis=1)]]
    towns = rgb[st["town"]]
    for i, one in enumerate(st["cities"]):
        one[0] += 0.0 if h.on and i == len(st["cities"]) - 1 and one[0] > 0.2 else beats
        dot = np.clip((0.17 + 0.05 * h.level - one[1]) / 0.03, 0, 1) * np.exp(-one[0] / 0.9)
        halo = np.clip((0.045 - np.abs(one[1] - 0.17 - 0.35 * one[0])) / 0.02, 0, 1) * np.exp(-one[0] / 0.6)
        on = np.clip(dot + 0.6 * halo, 0, 1) * s.hero_light * alive
        towns *= (1 - on)[:, None]
        towns += c["city"] * on[:, None]
    rgb[st["town"]] = towns
    st["cities"] = [q for q in st["cities"] if q[0] < 4]
