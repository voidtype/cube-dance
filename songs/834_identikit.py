"""An identikit picture of somebody half remembered. The cube is three strips of paper, brow, eyes
and jaw, that slide round it separately in hatched pencil grey and never agree. Each sung note
shoves one strip along and swaps its drawing. Before the drop they very nearly make a face, with one
strip a side out. Then all three lock: one side of the cube is a face in warm skin, dark brows, white
eyes that blink on the snare, a red mouth that opens with the voice, and black everywhere else. It
turns to look round, is mislaid again strip by strip, and when it comes back there are two of it.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "02 - Remember Me", "artist": "", "bpm": 173, "seconds": 235}
SWATCHES = {"pencil": "#8f97a3", "paper": "#f3f1ea", "skin": "#ff8a4a", "blush": "#ff3b30", "lips": "#e0102c",
            "iris": "#1b7fa8", "umber": "#7a2408"}


def setup(cube):
    at = Place(cube)
    x, z = at.x, at.z
    front = np.abs(z) >= np.abs(x)
    # once round the four sides, 0 to 4, with the middle of a side at each whole number
    round_ = np.where(front, np.where(z > 0, x / 2, 2 - x / 2), np.where(x > 0, 1 - z / 2, 3 + z / 2)) % 4.0
    y = at.up
    band = np.where(y > 0.80, 0, np.where(y > 0.27, 1, 2))
    outer = np.abs(cube.xyz[:, 1]) > np.abs(cube.xyz[:, 1]).max() - 0.06
    return {"hero": Hero("voice", 280, 1000), "score": Score(), "w": round_.astype(np.float32), "y": y.astype(np.float32),
            "band": band, "outer": outer, "post": at.post | (at.corner & (y > 0.08) & (y < 0.92)),
            "cut": (np.abs(y - 0.80) < 0.008) | (np.abs(y - 0.27) < 0.008),
            "off": np.array([0.3, 1.7, 3.1]), "to": np.array([0.3, 1.7, 3.1]), "kind": np.array([1, 2, 1]),
            "ink": np.zeros(3), "turn": 0, "skin": 0.0, "face": 0.0, "face_to": 0.0, "locked": False,
            "locks": 0, "count": 0.0, "lid": 0.0, "two": 0.0}


def strokes(d, y, kind, gape):
    """The drawing on the three strips, as (lights on, 0-1) for brow, eyes and jaw. Kind 0 is the true one."""
    a = np.abs(d)
    brow = ((a > 0.10) & (a < 0.40), (a > 0.04) & (a < 0.50), a < 0.34, (a > 0.27) & (a < 0.62))[kind[0]]
    high = ((0.055, 0.60), (0.022, 0.62), (0.095, 0.56), (0.035, 0.50))[kind[1]]
    eyes = (a > 0.27) & (a < 0.73) & (np.abs(y - high[1]) < high[0])
    if kind[1] == 3:  # bags under them
        eyes |= (a > 0.27) & (a < 0.73) & (np.abs(y - 0.39) < 0.018)
    mouth = a < (0.15 + 0.13 * gape, 0.30, 0.09, 0.21)[kind[2]]
    chin = (a > (0.40, 0.55, 0.36, 0.46)[kind[2]]) & (a < (0.60, 0.80, 0.52, 0.70)[kind[2]]) & (y > 0.03)
    return brow, eyes, mouth, chin


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, w, y, band = st["hero"], st["w"], st["y"], st["band"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st.update(skin=0.0, locked=False, locks=0, count=0.0, two=0.0)
    awake = 0.3 + 0.7 * min(1.0, 3 * f.energy)

    # --- does it all fit? Only while the song is at full weight
    full = s.storm > (0.35 if st["locked"] else 0.55) and s.drops > 0
    lost = full and s.scene % 4 == 2  # mislaid again for eight bars
    lock = full and not lost
    if s.drop or lock and not st["locked"]:
        st["locks"] += 1
        st["count"] = 0.0
        st["off"][:] = st["to"][:] = st["face_to"] = st["face"] = np.round(st["face_to"])
        st["skin"] = 1.0
    elif not lock and st["locked"]:
        st["to"] = st["off"] + np.array([0.75, -0.5, 1.25])
        st["kind"] = np.array([2, 1, 3])
    st["locked"] = lock
    st["skin"] += (lock - st["skin"]) * (1 - np.exp(-beats / (0.2 if lock else 1.5)))
    nearly = not full and s.togo < 26

    # --- the strips. A sung note shoves one along and swaps the drawing on it
    way = -1 if f.reverse else 1
    st["ink"] *= np.exp(-beats / 0.9)
    if lock:
        was = int(st["count"] // 16)
        st["count"] += beats
        if int(st["count"] // 16) != was:
            st["face_to"] += way
        st["face"] += (st["face_to"] - st["face"]) * (1 - np.exp(-beats / 0.45))
        st["off"][:] = st["to"][:] = st["face"]
        st["kind"][:] = 0
    else:
        if h.note:
            i = st["turn"] % 3
            st["turn"] += 1
            st["ink"][i] = 1.0
            if not nearly:
                st["to"][i] += way * (0.5, -0.75, 0.5)[i]
                st["kind"][i] = (st["kind"][i] % 3) + 1  # never the true one
        if nearly:  # almost: two strips are right, the eyes are a side out
            home = np.round(st["face_to"])
            st["to"] = home + 4 * np.round((st["off"] - home) / 4) + np.array([0.0, 0.5, 0.0])
            st["kind"] = np.array([0, 1, 0])
        elif ear.snap and s.drive > 0.5:
            st["to"][1] += 0.25 * way
        drift = np.array([0.035, -0.05, 0.025]) * (0.4 if s.drive < 0.4 else 1.0) * (not nearly)
        st["to"] += way * beats * drift
        st["off"] += (st["to"] - st["off"]) * (1 - np.exp(-beats / (3.0 if nearly else 0.22)))
    st["ink"][st["turn"] % 3 - 1] = max(st["ink"][st["turn"] % 3 - 1], 0.8 * h.level * h.on)

    d = (w - st["off"][band] + 2.0) % 4.0 - 2.0
    twin = lock and st["locks"] > 1
    st["two"] += (twin - st["two"]) * (1 - np.exp(-beats / 1.0))
    far = d
    if st["two"] > 0.05:  # the same face on the other side as well
        far = (d + 1.0) % 2.0 - 1.0
        weight = np.where(np.abs(d) < 1.0, 1.0, st["two"])
    else:
        weight = 1.0
    gape = h.level * h.on
    brow, eyes, mouth, chin = strokes(far, y, st["kind"], gape)
    brow, mouth, jaw = brow & (band == 0) & ~st["post"], mouth & (band == 2) & ~st["post"], chin & (band == 2) & st["post"]
    eyes = eyes & (band == 1)

    # --- pencil: hatched, grey, whiter where the voice presses
    skin = st["skin"]
    if skin < 0.98:
        hatch = np.where(((w * 2.6 + y * 2.6) * 9.0) % 1.0 < 0.68, 1.0, 0.18)
        press = 0.42 + 0.28 * s.drive + 0.12 * ear.thump * s.drive
        for i, on in enumerate((brow, eyes, mouth | jaw)):
            ink = st["ink"][i]
            tone = c["pencil"] * press * (1 - 0.35 * h.shine) + c["paper"] * (1.1 * ink * s.hero_light)
            rgb[on] = (hatch[on] * awake * (1 - skin))[:, None] * tone
        rgb[st["cut"] & st["post"]] = c["pencil"] * (0.35 * (1 - skin) * awake)  # where the paper is cut
        if nearly:  # it begins to come back, just the warmth of it
            hint = np.clip(1 - s.togo / 26, 0, 1) * 0.30
            cheek = (np.abs(far) < 0.53) & (np.abs(y - 0.40) < 0.10) & (band == 1)
            rgb[cheek & ~eyes] += c["blush"] * hint
    # --- the face
    if skin > 0.02:
        lid = st["lid"] = max(st["lid"] * np.exp(-beats / 0.35), 1.0 if ear.snap and int(st["count"]) % 8 > 5 else 0.0)
        head = np.abs(far) < 0.535
        warm = np.exp(-np.square((y - 0.38) / 0.13)) * (0.55 + 0.45 * ear.thump)
        shade = 0.72 + 0.22 * ear.thump - 0.15 * h.shine
        face = c["skin"] * shade + (c["blush"] * 1.15 - c["skin"] * shade) * warm[:, None] * 0.85
        face = np.where((st["outer"] & (band == 0))[:, None], c["umber"], face)  # hair
        face[brow] = 0.0
        face[mouth] = c["lips"] * (1.0 + 0.5 * gape)
        look = 0.60 + 0.012 * np.sin(0.8 * st["count"])
        open_ = np.abs(y - 0.60) < 0.075 * (1 - lid) + 0.006
        ball = head & (band == 1) & (np.abs(y - 0.60) < 0.085)
        face[ball] = 0.0
        face[ball & open_] = c["paper"] * 1.15
        face[ball & open_ & (np.abs(y - look) < 0.024)] = c["iris"]
        rgb += face * (head * weight * skin * awake)[:, None].astype(np.float32)
    rgb *= max(s.light, 0.75 * s.hero_light * h.shine)
