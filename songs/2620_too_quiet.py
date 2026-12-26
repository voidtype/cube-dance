"""The river goes too quiet. You stand below the falls: flat glassy teal water lies along the top of the
cube, sliding towards you in long smooth lines, with a small scarlet canoe on the front edge that each sung
line paddles a little further. A warm lamp on the bank flickers with the voice, down in the corner, never nearer.
The chorus is the lip: the water bends over and pours down the posts in heavy white ropes, a surge on every
kick and spray off the rocks on every snare. The canoe goes with it, and only the lamp is left, still swinging.
Later choruses twist the ropes, and then hang a pale bow in the spray."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Waterfalls - Single Edit", "artist": "TLC", "bpm": 171.76, "seconds": 258}
SWATCHES = {"deep": "#00606e", "glass": "#19c9bd", "rope": "#d9f6ff", "canoe": "#ff1420", "lamp": "#ffb02e"}
BOW = np.array([[1.0, .25, .2], [1.0, .75, .2], [.3, .95, .45], [.25, .5, 1.0], [.6, .3, 1.0]], np.float32)


def grain(rng, rows, cols, down, along):
    """Smooth streaks that wrap both ways, every level equally common, 0 to 1."""
    n = np.fft.rfft2(rng.standard_normal((rows, cols)))
    a, b = np.fft.fftfreq(rows)[:, None] * rows, np.fft.rfftfreq(cols)[None] * cols
    t = np.fft.irfft2(n * np.exp(-np.square(a / down) - np.square(b / along)), s=(rows, cols))
    return (np.argsort(np.argsort(t.ravel())).reshape(t.shape) / t.size).astype(np.float32)


def setup(cube):
    g = Place(cube)
    front = np.clip((g.z + 1) / 2, 0, 1)
    side = np.where(np.abs(g.x) > np.abs(g.z), g.z * np.sign(g.x), -g.x * np.sign(g.z))
    return {"hero": Hero("voice"), "score": Score(), "at": g,
            "flat": grain(cube.rng, 64, 256, 9, 7), "fall": grain(cube.rng, 64, 256, 13, 9),
            "depth": (1 - g.y) / 2, "near": (0.40 + 0.60 * front**2).astype(np.float32), "side": side,
            "face": g.z > 0.7, "strand": g.lane * 9 + 16 * side + 23 * g.quarter,
            "slide": 0.0, "drop": 0.0, "pour": 0.0, "x": -0.5, "push": 0.0, "way": 1.0, "call": 0.0, "swing": 0.0,
            "surges": [], "spray": 0.0, "over": [], "bars": 0.0, "pace": 0.0, "beats": 0}


def render(f, rgb):
    q, c = f.state, f.colour
    h, g = q["hero"], q["at"]
    s = q["score"].follow(f, h)
    ear, b = s.ear, f.dt / s.span
    if f.discontinuity:
        q["surges"].clear(), q["over"].clear()
        q.update(pour=0.0, pace=0.0)
    alive = min(1.0, 3 * f.energy)
    want = float(np.clip((s.storm - 0.60) / 0.22, 0, 1))
    q["pour"] += (want - q["pour"]) * (1 - np.exp(-f.dt / (0.06 if want > q["pour"] else 1.0)))
    pour = q["pour"] if s.since > 0.6 else max(q["pour"], min(1.0, s.since * 3))
    scene = s.scene % 3 if s.drops < 2 else (s.scene + 1) % 3
    ys, face = g.y, q["face"]

    # --- the river overhead: long lines sliding to the front edge, faster all through the verse
    q["pace"] = min(1.0, q["pace"] + b / 128) if pour < 0.3 else 0.0
    q["slide"] += b * (2.0 + 7.0 * q["pace"] + 5.0 * pour)
    level = 0.27 + 0.03 * np.sin(1.6 * g.x + 0.05 * q["slide"]) + 0.03 * ear.rumble * s.drive
    wet = np.clip((level - q["depth"]) * 30, 0, 1)
    rows = (g.x * 20 + 32 + 60 * q["depth"]).astype(int) % 64
    lines = q["flat"][rows, (g.z * 26 - q["slide"] + 512).astype(int) % 256]
    still = 0.10 + 0.55 * np.clip((lines - 0.56) * 6, 0, 1) * (0.55 + 0.45 * ear.voice)
    river = wet * still * q["near"] * alive * (1 - 0.35 * pour)
    rgb += (c["deep"] + (c["glass"] - c["deep"]) * lines[:, None]) * river[:, None]
    # The surface itself is one hard bright line on the posts. Each kick presses it down and lets it go
    skin = np.clip(1 - np.abs(level + 0.035 * ear.thump - q["depth"]) / 0.022, 0, 1)
    rgb += c["glass"] * (skin * q["near"] * alive * (0.5 + 0.5 * ear.thump) * (1 - pour))[:, None]
    # A wet glint runs down the front posts already: more of it the nearer the lip is
    q["drop"] += b * (7 + 11 * pour + 3 * ear.rumble)
    twist = 14 * q["depth"] * (1 if s.drops % 2 else -1) if pour > 0.02 and scene == 1 else 0.0
    ropes = q["fall"][((q["strand"] + twist) * 2).astype(int) % 64,
                      (q["depth"] * 74 - q["drop"] + 4096).astype(int) % 256]
    if pour < 0.98:
        seep = np.clip((ropes - 0.80) * 8, 0, 1) * (face & (q["depth"] > level)) * (q["depth"] < 0.35 + 0.6 * q["pace"])
        rgb += c["glass"] * (seep * 0.45 * alive * (0.3 + 0.7 * s.drive) * (1 - pour))[:, None]
        # and the snare rings the rocks below, one dull band along the front
        rock = face & (ys < -0.78)
        rgb += c["deep"] * (rock * ear.crack * s.drive * alive * 0.9 * (1 - pour))[:, None]

    # --- the falls
    q["surges"] = [a + b * 1.15 for a in q["surges"] if a < 1.5]
    if ear.kick:
        q["surges"] = q["surges"][-4:] + [0.0]
    q["spray"] *= np.exp(-b / 0.7)
    if ear.snap:
        q["spray"] = 1.0
    if pour > 0.01:
        below = np.clip((s.since * 1.3 - q["depth"]) * 14, 0, 1) if s.since < 2 else 1.0   # it arrives from the top
        heavy = 0.50 - 0.14 * ear.rumble
        thick = np.clip((ropes - heavy) * 5, 0, 1)
        lump = np.zeros(len(ys), np.float32)
        for a in q["surges"]:
            lump = np.maximum(lump, np.clip(1 - np.abs(q["depth"] - a) / 0.13, 0, 1))
        sheet = g.post | (g.corner & (np.abs(g.x) > 0.7))
        gush = sheet * (thick * (0.50 + 0.18 * ear.rumble) + 0.55 * lump) * below * q["near"]
        cold = np.clip(thick * 0.6 + lump * 0.6 + 0.3 * (1 - q["depth"]), 0, 1)[:, None]
        rgb += (c["glass"] * (1 - cold) + c["rope"] * cold) * (gush * pour * alive)[:, None]
        # Over the lip: the whole front rail turns white where the water bends
        lip = face & (ys > 0.72)
        bend = q["fall"][(g.x * 24 + 32).astype(int) % 64, int(q["drop"] * 0.6) % 256]
        rgb += c["rope"] * (lip * (0.18 + 0.5 * (bend > 0.5)) * (0.7 + 0.5 * ear.thump) * pour * alive)[:, None]
        # Spray off the rocks, thrown higher by the snare
        high = 0.10 + 0.24 * q["spray"]
        up = 1 - q["depth"]
        dance = np.square(np.sin(6.283 * (g.grain + 0.13 * q["drop"] * (0.5 + g.grain))))
        mist = np.clip((high - up) * 9, 0, 1) * (0.12 + 0.55 * dance * (0.35 + q["spray"]))
        rgb += c["rope"] * (mist * q["near"] * below * pour * alive * 0.8)[:, None]
        if scene == 2:      # a bow hung in the spray, standing on the front rail
            far = np.hypot(g.x, ys + 1.0)
            band = (far - 1.22) / 0.62 * 5
            on = face & (band >= 0) & (band < 5) & (ys < 0.6)
            idx = np.flatnonzero(on)
            rgb[idx] *= 0.25
            rgb[idx] += BOW[4 - band[idx].astype(int)] * (pour * alive * (0.55 + 0.35 * ear.voice))

    # --- the lamp on the bank: the voice is in it
    q["call"] += (h.level * max(h.shine, 0.4 * h.on) - q["call"]) * (1 - np.exp(-f.dt / 0.06))
    q["swing"] += b / 8
    sway = np.sin(2 * np.pi * q["swing"])
    lx = -0.86 + pour * (0.86 + 0.80 * sway)
    ly = -0.90 + pour * 0.10 * sway**2
    away = np.hypot(np.hypot(g.x - lx, ys - ly), np.minimum(0, g.z - 0.75) * 1.5)
    size = 0.30 + 0.20 * q["call"] + 0.05 * pour
    glow = np.clip((size - away) * 9, 0, 1) * (0.45 + 0.75 * q["call"])
    halo = np.clip(1 - away / 1.15, 0, 1)**2 * 0.35 * (0.3 + 0.7 * q["call"]) * (1 - 0.6 * pour)
    rgb *= (1 - 0.8 * np.minimum(1, glow))[:, None]
    rgb *= s.light
    rgb += c["lamp"] * ((glow + halo) * alive * max(s.hero_light, 0.25))[:, None]

    # --- the canoe: a paddle stroke for every sung note, on the edge the whole time
    q["push"] *= np.exp(-b / 0.8)
    if h.note:
        q["push"] = 1.0
    q["x"] += q["way"] * b * (0.02 + 0.13 * q["push"])
    if abs(q["x"]) > 0.62:
        q["way"] = -np.sign(q["x"])
    if s.drop:
        q["over"] = [[0.0, 1.0 if q["x"] > 0 else -1.0]]
    if ear.beat:
        q["beats"] += 1
        if pour > 0.7 and s.since > 12 and q["beats"] % 16 == 0:
            q["over"] = [[0.0, -q["over"][-1][1] if q["over"] else 1.0]]
            q["over"][0][1] = 1.0 if q["beats"] % 32 else -1.0
    bob = 0.03 * np.sin(2.1 * q["swing"] * 6.28)
    hull = face & (ys > 0.72) & (np.abs(g.x - q["x"]) < 0.21 + 0.04 * q["push"])
    boat = hull * (1 - pour) * (0.85 + 0.35 * q["push"] + bob)
    wake = face & (ys > 0.72) & ((q["x"] - g.x) * q["way"] > 0.2) & ((q["x"] - g.x) * q["way"] < 0.2 + 0.45 * q["push"])
    rgb *= (1 - 0.95 * np.minimum(1, boat))[:, None]
    rgb += c["rope"] * (wake * q["push"] * 0.5 * (1 - pour) * alive * s.light)[:, None]
    for one in q["over"]:
        one[0] += b
        t = one[0]
        # Along the rail to the post, a breath, then down with everything else
        if t < 1:
            red = face & (ys > 0.72) & (np.abs(g.x - one[1] * (0.2 + 0.7 * t)) < 0.24)
        else:
            y0 = 0.95 - 0.42 * (t - 1)**1.7
            red = face & (g.x * one[1] > 0.7) & (np.abs(ys - y0) < 0.20 + 0.05 * (t - 1))
        boat = np.maximum(boat, red * 1.1)
        rgb *= (1 - 0.95 * red)[:, None]
    q["over"] = [o for o in q["over"] if o[0] < 4.2]
    rgb += c["canoe"] * (boat * alive * max(s.hero_light, 0.2))[:, None]
