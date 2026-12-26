"""The hidden word in a cheque, which only shows when somebody copies it. The frame is covered in fine, even
ticks of dull lilac, and a white copying bar crosses it on every bell, leaving blocks and slants of fatter ticks
you can nearly read. The drop is the copy coming out: the ticks burn away and V, O, I, D slam on to the front
in stark white, a letter to a beat, with the negative in violet ink behind them. Later they go round all four faces,
come out as swelling halftone, and are torn up by the copying bar.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "VOIDED", "artist": "Cirez D", "bpm": 125.98, "seconds": 463}
SWATCHES = {"lilac": "#a58be0", "paper": "#ffffff", "ink": "#4a12c8", "burn": "#ff4a1c"}


def letters(u, v):
    """V, O, I and D on the frame of a square, u and v from -1 to 1. A hard mask for each."""
    post, rail = np.abs(u) > 0.72, np.abs(v) > 0.72
    low, high = v < -0.72, v > 0.72
    V = post & (v > -0.35) | low & (np.abs(u) < 0.42)
    O = post & (np.abs(v) < 0.62) | rail & (np.abs(u) < 0.62)
    I = (u > 0.72) | rail & (u > 0.25)
    D = (u < -0.72) | rail & (u < 0.45) | (u > 0.72) & (np.abs(v) < 0.55)
    return np.stack((V, O, I, D)).astype(np.float32)


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    flat = np.stack((x, y, z), 1)
    along = np.take_along_axis(flat, np.abs(flat).argmin(axis=1)[:, None], 1)[:, 0]
    # Each light belongs to the faces it's on. Front, right, back, left, each read from outside.
    on = np.stack((z > 0.72, x > 0.72, z < -0.72, x < -0.72))
    face = np.stack([letters(u, y) for u in (x, -z, -x, z)]) * on[:, None]
    ticks = (along + 1) * 13
    blocks = np.sin(9.0 * x + 5.0 * y + 2.0 * z) + np.sin(7.0 * y - 6.0 * x) > 0.35      # what the copier shows
    return {"hero": Hero("lead", 300, 1300), "score": Score(), "at": at, "face": face.astype(np.float32),
            "on": on, "tick": np.abs(ticks % 1.0 - 0.5).astype(np.float32) * 2, "blocks": blocks,
            "wide": np.abs((along + 1) * 5 % 1.0 - 0.5).astype(np.float32) * 2,
            "depth": np.where(z > 0.72, 1.0, np.where(z < -0.72, 0.15, 0.35)).astype(np.float32),
            "fat": np.zeros(cube.n, np.float32), "bars": [], "n": 0, "age": 9.0, "way": 1, "neg": 0.0, "burn": 0.0,
            "bell": 0.0, "wait": 9.0}


def render(f, rgb):
    st, c = f.state, f.colour
    at, h = st["at"], st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = float(min(1.0, 3 * f.energy))
    busy = float(np.clip(s.drive * 1.2, 0, 1))
    if f.discontinuity:
        st["bars"].clear()
        st["fat"][:] = 0
        st["n"], st["age"], st["neg"], st["burn"] = 0, 9.0, 0.0, 0.0
    word = float(np.clip(s.storm * 2.2 - 0.9, 0, 1))      # 0 the cheque, 1 the copy
    if s.drop:
        word, st["n"], st["age"], st["burn"] = 1.0, -1, 0.0, 1.0
    st["age"] += beats
    st["burn"] *= np.exp(-beats / 1.5)
    st["wait"] += beats
    scene = s.scene % 4 if s.drops < 2 else (s.scene + 2) % 4
    depth, tick = st["depth"], st["tick"]

    # --- the cheque: fine ticks, fatter where the copier has been ---
    fat = st["fat"]
    fat *= np.exp(-beats / 8)
    page = (1 - word) * alive
    if page > 0.01:
        press = ear.thump * busy
        size = 0.24 + 0.40 * fat + 0.10 * press
        line = np.clip((size - tick) * 6, 0, 1) * depth
        # Each kick runs down the page like a stamp
        rgb += (line * (0.20 + 0.24 * fat + 0.18 * press) * page)[:, None] * c["lilac"]
        if busy > 0.2:
            # and presses one block of the word, near enough to read
            shape = st["face"][:, (ear.beats // 4) % 4].max(axis=0)
            rgb += (shape * (st["wide"] < 0.62) * depth * ear.thump * 0.60 * busy * page)[:, None] * c["ink"] * 1.3
            if ear.crack > 0.05:
                rgb += ((np.abs(at.y) > 0.72) * (tick < 0.6) * depth * ear.crack * 0.55 * busy * page)[:, None] * c["lilac"]

    # --- the copy: a letter to a beat ---
    if word > 0.01:
        if ear.beat or s.drop:
            hold = 2 if scene == 1 else 1
            if s.drop or ear.beats % hold == 0:
                st["n"] += 1
                st["age"] = 0.0
                st["way"] = -st["way"]
        n, age = max(0, st["n"]), st["age"]
        if scene == 2:      # one letter on every face, and the word goes round
            shape = np.max([st["face"][k, (n - k) % 4] for k in range(4)], axis=0)
        else:
            shape = np.maximum(st["face"][0, n % 4], np.maximum(st["face"][1, n % 4], st["face"][3, n % 4]))
        # It slams in from one side
        across = at.x * st["way"]
        come = np.clip((age * 9 - 1.1 - across) * 6, 0, 1)
        ink = shape * come
        punch = np.exp(-age / 0.55)
        if scene == 3:      # halftone: the dots swell with the bass
            ink = ink * np.clip((0.45 + 0.55 * ear.rumble + 0.3 * punch - st["wide"]) * 8, 0, 1)
        rgb += (ink * np.where(at.z < -0.72, 0.12, np.maximum(depth, 0.55)) * (0.72 + 0.43 * punch) * word * alive)[:, None] * c["paper"]
        # the negative, in violet, comes up on the off-beat
        st["neg"] += ((1.0 if ear.rumble > 0.45 else 0.65) * np.clip(age * 2.5 - 0.5, 0, 1) - st["neg"]) * (1 - np.exp(-beats / 0.12))
        back = (1 - shape) * (tick < 0.52) * np.where(at.z > 0.72, 1.0, 0.10)
        rgb += (back * st["neg"] * 1.1 * word * alive)[:, None] * c["ink"]
        # the clap prints a hard orange scratch from corner to corner
        if ear.crack > 0.05:
            cut = (np.abs(at.x * 0.7 + at.y * 0.7 * st["way"]) < 0.16) & (at.z > 0.5)
            rgb += (cut * ear.crack * word * alive * 0.9)[:, None] * c["burn"]
    if st["burn"] > 0.02:   # the ticks burn away from the middle of each edge
        edge = np.abs(at.arm - st["burn"])
        rgb += (np.clip(1 - edge * 7, 0, 1) * depth * st["burn"] * alive)[:, None] * c["burn"]
    rgb *= s.light

    # --- the bell: a white copying bar crosses the page ---
    if h.note and (st["wait"] > (1.9 if word < 0.5 else 3.9)):
        st["wait"] = 0.0
        st["bars"] = st["bars"][-1:] + [[-1.25, st["way"] if word > 0.5 else 1, h.pitch]]
    st["bell"] += (h.level - st["bell"]) * (1 - np.exp(-beats / 0.2))
    for bar in st["bars"]:
        bar[0] += beats * (0.32 + 0.4 * busy + 0.9 * word)
        place = at.x if bar[1] > 0 else -at.x
        d = place - bar[0]
        beam = np.clip((0.085 + 0.05 * st["bell"] - np.abs(d)) * 25, 0, 1) * depth
        wake = np.clip(1 + d / 0.5, 0, 1) * (d < 0) * (tick < 0.6) * depth
        glow = alive * s.hero_light
        if word > 0.5:      # through a letter it cuts a black slot with a white edge
            rgb *= (1 - 0.9 * np.clip(wake * 1.5, 0, 1) * word)[:, None]
        else:
            np.maximum(fat, ((d < 0) & (d > -0.3) & st["blocks"]) * 1.0, out=fat)
        rgb += (wake * 0.35 * glow * (1 - word))[:, None] * c["lilac"]
        rgb += (beam * glow * (0.55 + 0.45 * st["bell"] + 0.3 * word))[:, None] * c["paper"]
    st["bars"] = [b for b in st["bars"] if b[0] < 1.7]
