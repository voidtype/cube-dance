"""A globe made of far too few pixels. Chunky lime land and teal sea turn round the frame in stiff steps, one a beat,
and every phrase the tiles halve in size, from eight blocks to thousands. The drop crashes it back to eight huge
blocks that spin the other way, the top ones against the bottom ones, and then it starts dividing again. The kick
swells every tile, the snare swaps land and sea on one half, and the lead is a white cursor that steps round the front."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Digital World", "artist": "Dimension", "bpm": 174.0, "seconds": 287}
SWATCHES = {"lime": "#9dff10", "teal": "#00b8b0", "abyss": "#0048a0", "cursor": "#ffffff"}
KNOBS = {"tiles": Knob(1.0, 0.6, 1.2), "sea": Knob(1.0, 0.0, 1.6)}
PADS = {"crash": Pad("fire", "cursor"), "coarse": Pad("hold", "lime")}
WIDE, HIGH = 64, 16


def setup(cube):
    at = Place(cube)
    rng = cube.rng
    p = np.clip((np.array(cube.xyz, np.float32) + 1.36) / 2.72, 0, 0.9999)
    axis = np.abs(cube.xyz).argmin(axis=1)
    rows = np.arange(cube.n)
    grids = []
    for n in (2, 4, 8, 16):
        cell = np.floor(p * n).astype(int)
        mid = (cell + 0.5) / n - 0.5
        lon = np.arctan2(mid[:, 0], mid[:, 2]) / (2 * np.pi) % 1.0  # 0 faces the crowd
        q = p[rows, axis] * n
        off = np.abs(q - np.floor(q) - 0.5).astype(np.float32)
        lat = np.floor((mid[:, 1] + 0.5) * HIGH).astype(int)
        code = cell[:, 0] * 289 + cell[:, 1] * 17 + cell[:, 2]
        grids.append({"n": n, "lon": lon, "lat": lat, "off": off, "code": code % 4096, "row": cell[:, 1]})
    # The continents: smooth noise, wrapped round, cut at a level
    spec = np.fft.rfft2(rng.standard_normal((HIGH, WIDE)))
    fy, fx = np.fft.fftfreq(HIGH)[:, None] * HIGH, np.fft.rfftfreq(WIDE)[None] * WIDE
    hills = np.fft.irfft2(spec * np.exp(-np.square(fx / 5) - np.square(fy / 3)), s=(HIGH, WIDE))
    # Cells round the front face, clockwise from the top left, for the cursor
    c8 = np.floor(p * 8).astype(int)
    c8 = np.where(p > 0.82, 7, np.where(p < 0.18, 0, np.clip(c8, 1, 6)))  # inner strips belong to the ring too
    a, b = c8[:, 0], 7 - c8[:, 1]
    lap = np.full(cube.n, -99)
    lap = np.where(b == 0, a, np.where(a == 7, 7 + b, np.where(b == 7, 21 - a, np.where(a == 0, 28 - b, lap))))
    front = at.z > 0.72
    # The four columns seen from above, going round
    col = np.where(at.z > 0, np.where(at.x > 0, 0, 3), np.where(at.x > 0, 1, 2))
    return {"hero": Hero("lead", 300, 950), "score": Score(), "at": at, "grids": grids, "land": hills > np.quantile(hills, 0.60),
            "dice": rng.random(4096).astype(np.float32), "lap": np.where(front, lap % 28, -99), "front": front, "col": col,
            "high": at.y > 0, "near": np.where(front, 1.0, np.where(at.z > -0.72, 0.42, 0.22)).astype(np.float32),
            "turn": 0.0, "step": 0, "half": False, "swap": 0.0, "where": 0, "cursor": 3, "trail": np.zeros(28, np.float32), "crash": 9.0}


def render(f, rgb):
    st, k, c = f.state, f.knob, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    if f.discontinuity:
        st["trail"][:] = 0
        st["crash"] = 9.0
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    drive = s.drive
    busy = float(np.clip((drive - 0.3) / 0.35, 0, 1))
    if s.drop or f.pad["crash"].pressed:
        st["crash"] = 0.0
    st["crash"] += beats

    # --- how few pixels: they halve every phrase, and a drop starts that again ------------
    if s.drops:
        level = 3 if busy < 0.25 and s.since > 20 else s.scene % 4
        back = -1  # and the world goes the other way
    else:
        level, back = min(3, s.opened // 32), 1
    if f.pad["coarse"].held or st["crash"] < 8:
        level = 0
    g = st["grids"][level]
    n = g["n"]

    # --- stiff steps -----------------------------------------------------------------------
    middle = f.audio.beat >= 0.5
    tick = ear.beat or (busy > 0.5 and n >= 4 and middle and not st["half"])
    st["half"] = middle
    if tick and (busy > 0.1 or ear.beats % 2 == 0):
        st["step"] += way * back
        st["turn"] += way * back / max(4, 2 * n)
    if ear.snap:
        st["swap"], st["where"] = 1.0, st["where"] + 1
    st["swap"] = st["swap"] - beats / 0.75 if st["swap"] > 0 else 0.0

    # --- the globe ---------------------------------------------------------------------------
    size = (0.28 + 0.05 * busy + 0.13 * ear.thump * busy) * k["tiles"]
    if st["crash"] < 2:
        size = max(size, 0.47 - 0.05 * st["crash"])
    tile = np.clip((size - g["off"]) * n * 1.0 / 0.10 + 0.5, 0, 1) if n > 2 else (g["off"] < size)
    if level == 0:
        # Eight blocks. Land on one corner of each layer, sea across from it, and the layers go opposite ways
        turn = np.where(st["high"], st["col"] - st["step"], st["col"] + st["step"] + 1) % 4
        land, sea = turn == 0, turn == 2
        if st["crash"] < 2:  # all eight land at once, then half of them go out
            land, sea = turn % 2 == 0, turn % 2 == 1
    else:
        lon = ((g["lon"] - st["turn"]) * WIDE).astype(int) % WIDE
        land = st["land"][g["lat"], lon]
        sea = ~land & (st["dice"][(g["code"] * 7 + st["step"] // 4 * 131) % 4096] < 0.30)
    if st["swap"] > 0 and busy > 0.3:  # the snare: one half of the world is read the wrong way round
        half = (st["high"], st["at"].x > 0, ~st["high"], st["at"].x < 0)[st["where"] % 4]
        land, sea = np.where(half, sea, land), np.where(half, land, sea)
    punch = 0.55 + 0.45 * ear.thump
    dim = 1 - 0.30 * h.shine
    loud = (0.24 + 0.46 * busy + 0.25 * s.storm) * punch * dim
    wet = (0.16 + 0.24 * busy + 0.45 * ear.rumble * busy) * dim * k["sea"]
    shade = tile * st["near"] * alive
    if st["crash"] < 32:  # the eight blocks are the brightest the world gets
        loud, wet = loud * 1.4, wet * 1.4 + 0.15
    rgb += c["lime"] * (land * shade * loud)[:, None]
    rgb += c["teal"] * (sea * shade * wet * 1.2)[:, None]
    if n > 2:  # the night side is a very faint blue, so the turning shows
        rgb += c["abyss"] * (~land * ~sea * shade * 0.09)[:, None]
    # The bass drags one row of the front out of line, a little lower each beat
    if busy > 0.3:
        rows = max(n, 4)
        row = np.floor(st["at"].up * rows * 0.9999).astype(int) == rows - 1 - st["step"] % rows
        rgb += c["teal"] * (row * st["front"] * (g["off"] < 0.44) * ear.rumble * busy * 0.55 * alive)[:, None]
    rgb *= s.light

    # --- the cursor: one white block that steps round the front for every note -------------------
    if h.note:
        st["trail"][st["cursor"] % 28] = 0.8
        st["cursor"] += (way * back or 1) * (1 + int(2.99 * np.clip(h.pitch, 0, 0.99)))
    st["trail"] *= np.float32(np.exp(-beats / 0.9))
    place = st["lap"]
    seen = place >= 0
    now = (place - st["cursor"]) % 28
    wide = 2 if busy > 0.3 else 1
    blink = 0.30 + 0.70 * h.shine if h.shine > 0.1 else 0.45 * (f.audio.beat < 0.5) + 0.15
    on = seen & ((now < wide) | ((now >= 14) & (now < 14 + wide) & (s.storm > 0.5)))  # two of them in the chorus
    echo = np.where(seen, st["trail"][place % 28], 0) * ~on
    show = alive * s.hero_light
    rgb *= (1 - on * min(1.0, 2 * show))[:, None]
    rgb += c["cursor"] * (on * blink * show)[:, None]
    rgb += c["lime"] * (echo * (st["grids"][2]["off"] < 0.36) * show)[:, None]
    f.light("crash", c["lime"], 0.3 + 0.7 * ear.thump)
