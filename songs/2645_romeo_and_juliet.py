"""A steel guitar playing under a window.

A silver body leans in the lower half of the frame, with a round lid full of little holes in the
middle of the floor rail. Six strings run up the posts, four of them at the front, and each picked
note sends one pale bead up a string to a dark square at the top. Mostly nobody comes: now and then a
light crosses behind the glass and goes away again. When the band comes in the square turns warm rose,
opening from the middle, and the metal catches it down its curves. In the big choruses all six
strings stand lit from floor to roof with beads pouring up them. The last verse has one string and no
window.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Romeo And Juliet", "artist": "Dire Straits", "bpm": 175.98, "seconds": 362}
SWATCHES = {"silver": "#a9bfdc", "steel": "#27406e", "pale": "#fff3dc", "rose": "#ff2e58",
            "lamp": "#ff9a5c", "glass": "#1c1a5e"}
KNOBS = {"window": Knob(1.0, 0.2, 1.4), "strings": Knob(1.0, 0.3, 1.4)}
# Where the six strings stand: across, and front or back. Low notes on the left.
STRINGS = ((-0.97, 1), (-0.74, 1), (-0.74, -1), (0.74, -1), (0.74, 1), (0.97, 1))
RISE = 3.0  # beats for a bead to reach the window


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    front = z > 0.6
    # Across whichever face a light is on, so the body wraps round the cube
    side = np.where(np.abs(z) >= np.abs(x), x, z)
    strings = []
    for sx, sz in STRINGS:
        strings.append(np.flatnonzero((np.abs(x - sx) < 0.075) & (z * sz > (0.84 if sz > 0 else 0.6))))
    floor = (y < -0.68) & (np.abs(side) < 0.69)
    lid = np.sqrt(np.square(side / 0.56) + np.square((y + 0.86) / 0.34))
    holes = np.sin(side * 34) * np.sin(y * 24 + 1.0) > -0.25
    return {
        "hero": Hero("lead", 300, 950), "score": Score(fade=False), "at": at,
        "front": front, "side": side, "strings": strings, "floor": floor,
        "lid": lid.astype(np.float32), "on_lid": floor & (lid < 1.0), "holes": holes,
        "rim": floor & (np.abs(np.abs(side) - 0.56) < 0.045),
        "window": (y > 0.68), "pane": np.abs(side) > 0.05,
        "face": np.where(front, 1.0, 0.40).astype(np.float32),
        "beads": [], "ring": np.zeros(6), "last": -1, "waves": [], "lean": 1.0,
        "loud": 0.0, "most": 1e-3, "warm": 0.0, "alone": 0.0, "shine": 0.0, "passer": 9.0, "act": 0,
        "clock": 0.0, "shut": 0.0, "bloom": 0.0,
    }


def render(f, rgb):
    v, c = f.state, f.colour
    h, g = v["hero"], v["at"]
    s = v["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        v["beads"].clear(), v["waves"].clear()
        v.update(warm=0.0, alone=0.0, passer=9.0, shut=0.0)
        v["ring"][:] = 0
    way = -1 if f.reverse else 1

    def ease(name, to, up, down=None):
        v[name] += (to - v[name]) * (1 - np.exp(-beats / (up if to > v[name] else down or up)))

    wave = f.audio.wave
    now = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) else f.energy * 0.2
    v["loud"] += (now - v["loud"]) * (1 - np.exp(-dt / 0.8))
    v["most"] = max(v["loud"], v["most"] * np.exp(-dt / 240), 0.135)
    alive = min(1.0, 4 * f.energy)
    full = float(np.clip((v["loud"] / v["most"] - 0.48) / 0.40, 0, 1)) * max(s.drive, 0.6)
    full = max(full, 0.55 * s.storm if s.since < 24 else 0.0) * alive
    ease("warm", full, 2.0, 6.0)
    if s.drop:
        v["warm"], v["bloom"] = max(v["warm"], 0.6), 1.0
    v["bloom"] *= np.exp(-beats / 6)
    ease("shut", float(s.togo < 6), 1.0, 0.15)  # it all holds its breath before a chorus
    # Near the end, with the band gone, there is one string left
    t = f.track
    share = (getattr(t, "elapsed", None) or 0) / (getattr(t, "duration", None) or 1e9) if t else 0.0
    last = s.calm > 24 and (share > 0.72 or not t and s.drops >= 4)
    ease("alone", float(last), 10.0, 3.0)
    warm, alone, open_ = v["warm"], v["alone"], 1 - 0.75 * v["shut"]
    v["clock"] += way * beats * (0.018 + 0.05 * warm)

    act = ear.beats // 32
    if act != v["act"]:
        v["act"] = act
        v["passer"] = 0.0  # somebody walks past upstairs
    ease("lean", 1.0 if act % 2 == 0 else -1.0, 5.0)

    # --- picked notes -----------------------------------------------------------------
    picks = []
    if h.note:
        i = int(np.clip(h.pitch * 6, 0, 5))
        picks.append((i + 1) % 6 if i == v["last"] else i)
    if warm > 0.45 and ear.beat:  # the band strums: two more strings on every beat
        picks += [ear.beats % 6, (ear.beats + 3) % 6]
    for i in picks:
        if alone > 0.5:
            i = 1
        v["last"] = i
        v["ring"][i] = 1.0
        if len(v["beads"]) < 22:
            v["beads"].append([i, 0.0])
        if not v["waves"] or v["waves"][-1] > 0.25:
            v["waves"] = v["waves"][-3:] + [0.0]
    v["ring"] *= np.exp(-beats / 2.2)
    v["shine"] = max(v["shine"] * np.exp(-beats / 1.2), 1.0 if h.note else 0.0)

    # --- the body: chrome, leaning, wrapped round the lower half ----------------------------
    side, y = v["side"], g.y
    paint = []  # (colour, how much of it on every light)
    top = -0.44 + 0.20 * v["lean"] * g.x - 0.10 * np.square(side) + 0.16 * warm + 0.05 * ear.rumble
    body = np.clip((top - y) * 14, 0, 1) * v["face"]
    bend = 2.6 * y + 1.5 * np.square(side - 0.25 * v["lean"]) - 0.5 * v["lean"] * side + v["clock"] * 6
    band = np.square(np.sin(bend * 2.2))
    bright = np.clip((band - 0.72) * 7, 0, 1)
    gleam = 0.26 + 0.24 * v["shine"] + 0.35 * ear.thump * warm
    # Beside the lid the metal is one long curve. The lid is drawn on its own.
    plain = ~v["on_lid"]
    paint.append((c["steel"], body * plain * (0.30 + 0.15 * ear.rumble) * alive * open_))
    paint.append((c["silver"], body * plain * bright * gleam * (1 - 0.45 * warm) * alive * open_))
    # What the metal catches from upstairs
    catch = np.clip((np.sin(bend * 2.2 + 1.3) - 0.45) * 5, 0, 1)
    paint.append((c["rose"], body * plain * catch * warm * (0.55 + 0.35 * ear.thump) * open_))

    # --- the lid with its holes ------------------------------------------------------------
    glow = np.full(g.n, 0.20, np.float32)
    for k in range(len(v["waves"])):
        v["waves"][k] += beats
        r = v["waves"][k] * 0.8
        glow += np.clip(1.5 - np.abs(v["lid"] - r) / 0.10, 0, 1) * np.exp(-v["waves"][k] / 1.6)
    v["waves"] = [w for w in v["waves"] if w < 4]
    lid = v["on_lid"] * np.where(v["holes"], glow, 0.05) * v["face"]
    paint.append((c["silver"] + (c["lamp"] - c["silver"]) * 0.7 * warm, lid * (1 + 0.5 * ear.thump * warm) * alive * open_))
    paint.append((c["pale"], v["rim"] * v["face"] * (0.35 + 0.6 * v["shine"]) * alive * open_))

    # --- the window -----------------------------------------------------------------------
    square = v["window"] * v["face"] * (1 - alone)
    frame = square * (np.abs(y - 0.74) < 0.05)
    paint.append((c["glass"], square * 0.30 * alive * open_))
    paint.append((c["steel"], frame * 0.4 * alive * open_))
    v["passer"] += beats / 12
    if v["passer"] < 1 and warm < 0.5:
        where = (-1.2 + 2.4 * v["passer"]) * v["lean"]
        lamp = np.clip(1.6 - np.abs(g.x - where) / 0.20, 0, 1) * square * v["front"]
        paint.append((c["rose"], lamp * 0.6 * alive))
    if warm > 0.01:
        spread = np.clip((1.25 * warm * open_ * np.where(v["front"], 1, 0.4) - np.abs(side)) * 9, 0, 1)  # the curtains part
        light = square * v["pane"] * spread * f.knob["window"]
        heat = (0.38 + 0.30 * ear.crack + 0.45 * v["bloom"]) * min(1.0, 0.4 + warm)
        mix = np.clip(0.8 - np.abs(side) * 1.6, 0, 1)  # lamplight in the middle, rose curtains
        paint.append((c["rose"], light * heat * (1 - mix)))
        paint.append((c["lamp"], light * heat * mix))

    rgb += np.stack([w for _, w in paint], 1).astype(np.float32) @ np.array([k for k, _ in paint], np.float32)

    # --- strings and beads, on top ----------------------------------------------------------
    k = f.knob["strings"]
    up = [np.zeros(len(i), np.float32) for i in v["strings"]]
    for bead in v["beads"]:
        bead[1] += beats / RISE * (1 + 0.6 * warm)
        i, gone = bead
        head = -1.0 + 2.0 * gone
        behind = (head - y[v["strings"][i]]) * way
        up[i] = np.maximum(up[i], np.clip(1.6 - np.abs(behind) / 0.09, 0, 1))
        up[i] = np.maximum(up[i], 0.45 * np.exp(-np.maximum(behind, 0) / 0.30) * (behind > 0))
    v["beads"] = [b for b in v["beads"] if b[1] < 1.25]
    for i, idx in enumerate(v["strings"]):
        here = 1.0 if i == 1 else 1 - alone
        hum = 0.75 + 0.25 * np.sin(np.pi * 5 * y[idx] + 9 * f.t)
        line = (0.05 + 0.40 * v["ring"][i] * hum + (0.10 + 0.45 * warm) * warm * (0.6 + 0.4 * ear.thump)) * open_
        tone = c["silver"] + (c["pale"] - c["silver"]) * min(1.0, warm + v["ring"][i])
        rgb[idx] *= (1 - 0.6 * np.minimum(1.0, line * 1.5) * here)[:, None]
        rgb[idx] += tone * (line * here * alive * k)[:, None]
        rgb[idx] += c["pale"] * (up[i] * 1.25 * here * alive * k)[:, None]
