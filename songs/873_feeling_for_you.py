"""A blindfolded seeker. Two pale fingertips pat along the frame in the dark, hopping on the beat. The
room holds a hidden thing (a ball, a crate, a ring, a bell), and where a finger lands, the bit of it under
the finger shows for a moment, plum on one hand and copper on the other. At the drop they find a face:
eyes, brow, cheeks, jaw and mouth light one after another, the same on every side of the cube. Then
it looks about, blinks and sings along. The second drop finds two faces, taking turns to sing."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, box, cone, donut, turned

API = 1
SONG = {"title": "Feeling For You", "artist": "Cassius", "bpm": 133.02, "seconds": 277}
SWATCHES = {"plum": "#8a0a78", "copper": "#ff5a1c", "skin": "#ffe3cc", "rose": "#ff2f5e"}
KNOBS = {"touch": Knob(1.0, 0.5, 1.6)}
PADS = {"grab": Pad("fire", "copper"), "wink": Pad("hold", "skin")}
THINGS = 5


def hidden(xyz, k, turn):
    """Metres from every light to the skin of the thing in the room."""
    if k == 0:
        return ball(xyz, 1.62)
    if k == 1:
        return box(turned(xyz, yaw=0.6 + turn), 1.12, 0.8, 1.12)
    if k == 2:
        return donut(turned(xyz, pitch=0.7, yaw=turn), 1.5, 0.34)
    if k == 3:
        return cone(turned(xyz, roll=np.pi, at=(0, 2.1, 0)), 0.52)
    return np.abs(donut(turned(xyz, roll=0.6, yaw=turn), 1.75, 0.55)) - 0.03


def setup(cube):
    g, p = Place(cube), cube.xyz
    # Each light belongs to the side it faces, measured from the middle of that side
    side = np.where(np.abs(p[:, 0]) >= np.abs(p[:, 2]), np.where(p[:, 0] > 0, 0, 2), np.where(p[:, 2] > 0, 1, 3))
    wide = np.where(side % 2 == 0, p[:, 2], p[:, 0])
    y = p[:, 1]
    eye = np.linalg.norm(p - np.stack(
        (np.sign(p[:, 0]) * 1.17, np.full(cube.n, 1.17), np.sign(p[:, 2]) * 1.17), 1), axis=1)
    top, low = y > 0.9, y < -0.9
    corner = (np.abs(p[:, 0]) > 0.93) & (np.abs(p[:, 2]) > 0.93)
    skins = np.stack([hidden(p, k, t) for k in range(THINGS) for t in (0.0, 0.8)])
    return {"hero": Hero("voice", 260, 1500), "score": Score(), "at": g, "xyz": p.astype(np.float32), "side": side,
            "wide": wide, "eye": eye.astype(np.float32), "top": top, "low": low, "corner": corner,
            "skins": np.clip(1.5 - 1.5 * np.abs(skins) / 0.11, 0, 1).astype(np.float32),
            "from": np.array([0, 7]), "to": np.array([1, 3]), "along": np.array([0.0, 0.5]), "goal": np.array([0.0, 0.5]),
            "seen": np.zeros((2, cube.n), np.float32), "press": np.zeros(2), "beat": 0, "thing": 0,
            "cheek": ~top * ~low * (np.maximum(np.abs(p[:, 0]), np.abs(p[:, 2])) > 1.3), "jaw": corner * low * (g.grain > 0.35),
            "brow": (y > 1.24) * (np.abs(wide) < 0.86) * top, "lip": low * ~corner, "wide1": np.abs(wide).astype(np.float32),
            "blink": 0.0, "look": 0.0, "gaze": 0.0, "nod": 0.0, "pull": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g, p = st["hero"], st["at"], st["xyz"]
    s = st["score"].follow(f, h)
    ear, beats, drive = s.ear, f.dt / s.span, s.drive
    corners = np.asarray(f.cube.corner_xyz)
    if f.discontinuity:
        st["seen"][:] = 0
    alive = min(1.0, 3 * f.energy)
    face = float(np.clip(s.storm * 1.6 - 0.5, 0, 1)) if s.drops else 0.0

    # --- the two hands: on every beat one of them pats a little further on -------------------
    pat = np.zeros(2, bool)
    if ear.beat and alive > 0.1:
        n = st["beat"] = st["beat"] + 1
        pat[n % 2] = True
        if n % 32 == 0:
            st["thing"] = (st["thing"] + 1) % (THINGS * 2)
    if h.note and drive < 0.5:  # with no beat to pat to, they feel for the voice
        st["beat"] += 1
        pat[st["beat"] % 2] = True
    if f.pad["grab"].pressed:
        pat[:] = True
    if s.drop:  # both hands land flat on it
        pat[:] = True
    for i in np.flatnonzero(pat):
        st["goal"][i] += 0.34
        st["press"][i] = 1.0
    st["along"] += (st["goal"] - st["along"]) * (1 - np.exp(-beats / 0.10))
    for i in range(2):
        if st["along"][i] >= 1:  # round a corner, never straight back
            came = st["from"][i] ^ st["to"][i]
            ways = [d for d in (1, 2, 4) if d != came and st["to"][i] ^ d != st["to"][1 - i]] or [came]
            st["from"][i] = st["to"][i]
            st["to"][i] ^= ways[int(f.cube.rng.integers(len(ways)))]
            st["along"][i] -= 1
            st["goal"][i] = max(0.0, st["goal"][i] - 1)
    a, b = corners[st["from"]], corners[st["to"]]
    tips = a + (b - a) * np.clip(st["along"], 0, 1)[:, None]
    st["press"] *= np.exp(-beats / 0.45)
    st["seen"] *= np.exp(-beats / (1.2 if face > 0.5 else 4.0 if drive > 0.5 else 6.0))
    thing = st["skins"][st["thing"]]
    gaps = [np.sqrt(np.square(p - t.astype(np.float32)).sum(axis=1)) for t in tips]
    found_it = s.since < 1.5
    reach = (3.4 if found_it else f.knob["touch"]) * f.size
    for i in range(2):
        if st["press"][i] > 0.35:
            open_ = reach * (1.35 - st["press"][i])  # it shows outward from under the finger
            np.maximum(st["seen"][i], np.clip((open_ - gaps[i]) * 12, 0, 1), out=st["seen"][i])

    hands = (c["plum"] * np.float32(1.5), c["copper"])
    room = 1.0 if found_it else 1 - 0.80 * face
    for i in range(2):
        rgb += hands[i] * (st["seen"][i] * (1.25 * thing + 0.04) * room * alive)[:, None]

    # In a breakdown the whole thing is there, barely, rising and falling with the voice
    ghost = (1 - drive) * (1 - face) * alive
    if ghost > 0.02:
        sweep = np.exp(-np.square((g.y - np.sin(f.t * 0.45 / s.span * 0.4)) / 0.30))
        rgb += c["plum"] * (st["skins"][(st["thing"] + 2) % (THINGS * 2)] * sweep * ghost * (0.9 + 0.9 * h.level))[:, None]

    # --- the face ------------------------------------------------------------------------------
    if face > 0.01:
        if s.drop:
            st["gaze"], st["look"], st["blink"] = 0.0, 0.0, 0.0
        two = s.drops >= 2 or s.scene % 2 == 1
        k = ear.beats - s._began
        if ear.beat:
            st["nod"] = 1.0
            if k % 4 == 0 and k:
                st["look"] = float(f.cube.rng.choice([-1, 1])) if k % 8 else 0.0
            if k % 8 == 7:
                st["blink"] = 1.0
        st["nod"] *= np.exp(-beats / 0.35)
        st["blink"] = max(0.0, st["blink"] - beats / 0.6)
        st["gaze"] += (st["look"] - st["gaze"]) * (1 - np.exp(-beats / 0.12))
        found = lambda at: float(np.clip((s.since - at) * 8, 0, 1)) if s.since < 40 else 1.0
        fresh = lambda at: float(np.exp(-max(0.0, s.since - at) / 0.8)) if at <= s.since < 40 else 0.0
        side, y, wide = st["side"], p[:, 1], st["wide"]
        turn = (k // 4) % 2  # whose line it is
        mine = np.where(side % 2 == turn, 1.0, 0.18) if two else 1.0
        tone = np.where((side % 2 == 0)[:, None], c["copper"], c["plum"] * 1.55) if two else c["copper"]
        # Eyes: a hoop at each top corner, with a dark ring and a pupil that looks about
        shut = np.clip(st["blink"] * 2, 0, 1) if not f.pad["wink"].held else 1.0
        lid = np.abs(y - 1.17) < 0.30 * (1 - shut) + 0.03
        hoop = np.clip(1.6 - np.abs(st["eye"] - 0.36) / 0.055, 0, 1) * lid
        rgb += c["skin"] * (hoop * found(0) * face * 0.75 * mine)[:, None]
        way = np.sign(wide) * st["gaze"]
        pupil = np.clip((0.215 - st["eye"] - 0.10 * way) * 14, 0, 1) * lid * st["corner"] * st["top"]
        rgb += c["rose"] * (pupil * found(0.25) * face * (0.55 + 0.45 * st["nod"]))[:, None]
        # Brows: the outer top edge, in two strokes that lift with the snare
        brow = st["brow"] * (st["wide1"] > 0.18 + 0.10 * ear.crack)
        rgb += tone * (brow * found(0.5) * face * (0.45 + 0.4 * ear.crack + fresh(0.5)) * mine)[:, None]
        # Cheeks: the outer line of each post, nodding on the beat
        cheek = st["cheek"]
        low = -0.75 + 0.35 * st["nod"]
        rgb += tone * (cheek * (y > low) * (y < low + 1.15) * found(1) * face * (0.34 + 0.9 * fresh(1)) * mine)[:, None]
        # The jaw: the bottom corners
        jaw = st["jaw"]
        rgb += tone * (jaw * found(1.5) * face * (0.16 + 0.35 * st["nod"] + fresh(1.5)) * mine)[:, None]
    # --- the voice -------------------------------------------------------------------------------
    sing = h.level * alive
    rgb *= (1 - 0.35 * h.shine) * s.light
    show = s.hero_light
    if face > 0.01:
        # The mouth: lips along the bottom edge that open as wide as the voice is loud
        half = 0.22 + 0.62 * sing
        lips = st["lip"] * np.clip((half - st["wide1"]) * 14, 0, 1)
        gape = np.abs(y + 1.125) > 0.10 * sing  # the inner strips part
        rgb += c["rose"] * (lips * gape * found(2) * face * show * (0.45 + 0.75 * h.shine) * mine)[:, None]
        rim = st["lip"] * np.clip(1.5 - np.abs(st["wide1"] - half) / 0.05, 0, 1)
        rgb += c["skin"] * (rim * found(2) * face * show * mine)[:, None]
    # The fingertips stay on top of everything, and flare as they touch and as the voice sings
    for i in range(2):
        size = 0.11 + 0.09 * st["press"][i] + 0.07 * sing
        dot = np.clip(1.6 - gaps[i] / size, 0, 1)
        rgb += c["skin"] * (dot * show * alive * (0.55 + 0.6 * st["press"][i] + 0.3 * sing))[:, None]
        if st["press"][i] > 0.05:  # a ring of touch runs out along the frame
            ripple = np.clip(1.4 - np.abs(gaps[i] - 1.1 * (1 - st["press"][i])) / 0.05, 0, 1)
            rgb += hands[i] * (ripple * st["press"][i] * show * 0.9 * (1 - 0.6 * face))[:, None]
    f.light("grab", c["copper"], 0.2 + 0.8 * st["press"].max())
