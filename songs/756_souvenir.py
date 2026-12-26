"""Holiday snaps from a coat pocket. Notes flick up square prints in the front corners of the cube: a white border round
sea teal posts and sunburn pink beams. Each comes up out of white like an instant photo, and every print left in the
pile is more faded than the one that landed on it. Sprocket holes tick along the front on the beat.
When the bass lands, the last print grows out of its corner until its border is the cube itself, and the picture starts
to move: teal swell heaving with the kick, a hard pink sun going over the front. Then four prints at once, slapped down
on the beat, then the two strokes come loose and wheel, then it runs as a strip of film. The second drop starts on the
film. Whenever the bass drops out, the picture shrinks back to a snapshot, and springs open again when it returns.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, ball, slab, turned

API = 1
SONG = {"title": "Souvenir", "artist": "Brookes Brothers", "bpm": 165, "seconds": 304}
SWATCHES = {"sea": "#00c4b0", "sunburn": "#ff2f66", "border": "#fff3e2", "faded": "#c98f5e", "deep": "#004a70"}
KNOBS = {"fade": Knob(1.0, 0.0, 2.0), "border": Knob(1.0, 0.3, 1.4)}
PADS = {"snap": Pad("fire", "border"), "film": Pad("hold", "sea")}
POCKET = (3, 5, 7, 1)  # the front corners, in the order prints turn up
FRESH = dict(low=0.0, hole=0.0, usual=0.0, top=0.0, body=0.0, full=0.0, heavy=0.0, heard=0.0,
             big=False, bigs=0, beats=0.0, whole=False, size=0.9, wake=0.0)


def setup(cube):
    p = np.asarray(cube.xyz, np.float32)
    stroke = np.zeros(cube.n, np.int8)  # 1 and 2 are the two crossed lines on each face of a corner piece
    thin = np.zeros(cube.n, bool)       # one strip out along each edge: the border of the big print
    seen, lines = set(), 0
    for part in cube.runs:
        if cube.diagonals[part.start]:
            stroke[part] = 1 + lines % 2
            lines += 1
        elif not cube.corners[part.start]:
            mid = p[part].mean(axis=0)
            key = tuple(np.where(np.abs(mid) < 0.5, 0, np.sign(mid)).astype(int))
            if np.sort(np.abs(mid))[1:].sum() > 2.55 and key not in seen:
                seen.add(key)
                thin[part] = True
    away = [np.abs(p - np.sign(c) * 1.35).max(axis=1) for c in np.asarray(cube.corner_xyz)]
    along = np.where(cube.posts, p[:, 1], np.where(np.abs(p[:, 0]) < np.abs(p[:, 2]), p[:, 0], p[:, 2])).astype(np.float32)
    corners = np.asarray(cube.corners)
    front = p[:, 2] > 1.0
    return {"tune": Hero("voice", 280, 1300), "score": Score(fade=False), "p": p, "stroke": stroke,
            "rim": thin | corners & (stroke == 0), "away": away, "post": np.asarray(cube.posts), "along": along,
            "holes": np.flatnonzero(front & ~corners & ~np.asarray(cube.posts)),
            "quarter": ((p[:, 0] > 0) * 1 + (p[:, 1] > 0) * 2 + (p[:, 2] < 0) * 1) % 4,
            "prints": [[3, 0.0, 1.2]], "next": 1, "rest": 0.0, "from": 3, "roll": 0.0, "sun": 0.2, "hop": 0.0,
            "shift": 0.0, "wheel": 0.0, "click": 0, "slap": 9.0, "ears": dict(FRESH)}


def bass(f, m, span):
    """True as the bass slams in after a hole, which is where this song's drops are."""
    wave, dt = f.audio.wave, f.dt
    if f.discontinuity:
        m.update(FRESH)
    if dt <= 0 or wave is None or len(wave) < 64:
        return False
    mono = np.asarray(wave).mean(axis=1)
    spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 1024)) / len(mono)
    now, loud = float(np.sqrt(np.square(spec[6:29]).sum())), float(np.sqrt(np.square(mono).mean()))
    m["heard"] += dt
    m["low"] += (now - m["low"]) * (1 - np.exp(-dt / 0.03))
    low = m["low"]
    hit = m["heard"] > 4 and m["hole"] < 0.3 * low and low > 0.6 * m["top"] and low > 1.5 * m["usual"] and loud > 1.3 * m["usual"]
    m["hole"] += (low - m["hole"]) * (1 - np.exp(-dt / 0.45))
    m["usual"] += (loud - m["usual"]) * (1 - np.exp(-dt / 4))
    m["top"] = max(m["top"] * np.exp(-dt / 200), low)
    m["full"] = max(m["full"] * np.exp(-dt / 200), m["usual"])
    m["body"] += (low - m["body"]) * (1 - np.exp(-dt / 0.6))
    weight = m["body"] / max(m["usual"], 1e-3)
    m["heavy"] = m["heavy"] + dt / span if weight > 0.55 else 0.0
    m["beats"] += dt / span
    hit = hit or m["heard"] < 20 and m["heavy"] > 8  # mixed in halfway: the bass has been here all along
    start = bool(hit and not m["big"])
    if start:
        m.update(big=True, whole=True, beats=0.0, bigs=m["bigs"] + 1)
    elif m["big"] and m["beats"] > 14 and m["usual"] < 0.6 * m["full"]:
        m["big"] = False
    if m["beats"] > 4:
        m["whole"] = weight > (0.24 if m["whole"] else 0.40)
    return start


def render(f, rgb):
    st, c = f.state, f.colour
    h, m = st["tune"], st["ears"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    p = st["p"]
    landed = bass(f, m, s.span)
    if f.discontinuity:
        st.update(prints=[[3, 0.0, 1.2]], hop=0.0, slap=9.0)
    alive = min(1.0, 4 * f.energy)
    way = 0 if f.freeze else -1 if f.reverse else 1
    m["wake"] += (m["big"] - m["wake"]) * (1 - np.exp(-beats / (0.05 if m["big"] else 3.0)))
    moving = m["wake"] if m["wake"] > 0.02 else 0.0

    st["rest"] += beats
    st["slap"] += beats
    snap = h.note and st["rest"] > (0.9 if s.drive > 0.5 else 1.8) or st["rest"] > 4 and f.energy > 0.03 or f.pad["snap"].pressed
    if snap and moving < 0.5:
        size = (1.20, 0.75, 1.20, 0.95, 0.60)[st["next"] % 5]  # a pile of all sizes
        st["prints"] = st["prints"][-2:] + [[POCKET[st["next"] % 4], 0.0, size]]
        st["next"] += 1
        st["rest"] = 0.0
    if landed:
        if st["prints"]:
            st["from"] = st["prints"][-1][0]
        st["prints"].clear()
        m["size"] = 0.5
        st["sun"] = 0.3  # the sun is already up in this one
    if ear.beat:
        st["click"] += way
        st["slap"] = 0.0
    st["shift"] += (st["click"] - st["shift"]) * (1 - np.exp(-beats / 0.06))

    # --- the pile ------------------------------------------------------------------
    show = alive * (1 - moving)
    if show > 0.01:
        pile = len(st["prints"])
        for j, one in enumerate(st["prints"]):
            one[1] += beats
            corner, age, size = one
            old = pile - 1 - j  # prints that have landed on top of it
            up = (1 - np.exp(-age / 0.10)) * (1 + 0.10 * ear.thump * s.drive)  # flicked up from its corner
            develop = np.clip(age / 1.6, 0, 1)
            worn = np.clip((0.24 * old + 0.02 * age) * f.knob["fade"], 0, 0.85)
            dim = show * (1.0, 0.55, 0.28)[min(old, 2)] * np.exp(-max(0.0, age - 6) / 10)
            if old == 0:
                dim *= 0.75 + 0.45 * h.level
            away = st["away"][corner]
            idx = np.flatnonzero(away < size * up)
            stroke = st["stroke"][idx]
            edge = st["rim"][idx] | (away[idx] > size * up - 0.10)
            tones = [(1 - worn) * c[name] + worn * 0.55 * c["faded"] for name in ("sea", "sunburn")]
            look = np.stack([c["border"] * f.knob["border"]] + [develop * t + (1 - develop) * c["border"] for t in tones])
            first = (stroke == 1) | (st["post"][idx] & (stroke == 0))
            rgb[idx] = look[np.where(edge, 0, np.where(first, 1, 2))] * dim
        # sprocket holes, one notch a beat
        if s.drive > 0.3:
            idx = st["holes"]
            hole = (st["along"][idx] / 0.36 + 0.5 * st["shift"]) % 1.0 < 0.25
            rgb[idx] += c["border"] * (hole * (0.12 + 0.6 * ear.thump) * s.drive * show)[:, None]

    if not moving:
        f.light("snap", c["border"], 0.3 + 0.7 * ear.crack)
        return

    # --- the big print, and the picture inside it ---------------------------------------
    light = alive * moving
    order = (0, 3, 1, 2) if m["bigs"] % 2 else (2, 0, 3, 1)
    kind = 2 if f.pad["film"].held else order[int(m["beats"] // 32) % 4]
    if h.note:
        st["hop"] = 1.0
    st["hop"] *= np.exp(-beats / 0.6)
    st["roll"] += beats * way * (0.20 + 0.15 * ear.rumble)
    st["sun"] += beats * way / 12
    st["wheel"] += beats * way * (0.45 + 0.5 * st["hop"])
    movie = np.zeros_like(rgb)
    bright = 0.70 + 0.30 * h.level + 0.25 * ear.thump
    if kind == 0:
        x, y, z = p.T
        swell = -0.60 + 0.30 * np.sin(1.5 * x + 0.9 * z - 2 * np.pi * st["roll"] / 2) + 0.34 * ear.thump
        movie[y < swell] = c["deep"] * (0.6 + 0.4 * ear.thump)
        for k in range(3):  # three crests, one behind the other
            movie[np.abs(y - swell + 0.38 * k) < 0.14 - 0.015 * k] = c["sea"] * (1.0 - 0.2 * k)
        turn = np.pi * (st["sun"] % 1.0)  # left to right over the front
        at = np.array((-1.4 * np.cos(turn), 0.1 + 1.2 * np.sin(turn) + 0.2 * st["hop"], 1.2), np.float32)
        gap = ball(p - at, 0.90 + 0.25 * st["hop"])
        movie[(gap < 0) & (y > swell + 0.1)] = c["sunburn"] * bright
        movie[(np.abs(gap - 0.30) < 0.05 + 0.05 * ear.crack) & (y > swell + 0.1)] = c["sunburn"] * 0.5
    elif kind == 1:
        for tone, lean, sign in (("sea", 0.8, 1), ("sunburn", -0.8, -1)):
            q = turned(p, yaw=0.35 * sign, pitch=0.25 * np.sin(0.3 * st["wheel"]), roll=lean + sign * st["wheel"] * 0.6)
            movie[slab(q, 0.24 + 0.16 * (ear.thump if sign > 0 else ear.crack) + 0.06 * st["hop"]) < 0] = c[tone] * bright
    elif kind == 2:
        cell = st["along"] / 0.9 + 0.5 * st["shift"]
        number = np.floor(cell).astype(int)
        part = cell % 1.0
        mix = (number * 5 + st["post"] * 2 + (p[:, 1] > 0)) % 4  # sea, dark, sunburn, night
        picture = (part > 0.12) & (part < 0.88)
        movie[picture & (mix == 0)] = c["sea"] * bright
        movie[picture & (mix == 2)] = c["sunburn"] * bright
        movie[picture & (mix == 3)] = c["deep"] * (0.4 + 0.6 * ear.thump)
        movie[(part < 0.05) | (part > 0.95)] = c["border"] * 0.8
    else:  # four prints at once, one slapped down on each beat and the last three wearing away under it
        turn = (st["click"] * 3 + np.array((0, 2, 1, 3))[st["quarter"]]) % 4
        fresh = np.exp(-st["slap"] / 0.22)
        worn = c["faded"] * 0.5
        base = np.where((st["post"] | (st["stroke"] == 1))[:, None], c["sea"], c["sunburn"])
        movie[:] = base * np.array((1.0, 0.45, 0.0, 0.0), np.float32)[turn][:, None] * bright
        movie += (turn == 0)[:, None] * c["border"] * (0.55 * fresh)
        cut = (np.minimum(np.abs(p[:, 0]), np.abs(p[:, 1])) < 0.06) & (turn < 2)
        movie[cut] = c["border"] * 0.8
        movie[turn == 1] = 0.6 * movie[turn == 1] + 0.2 * worn
    # the border: thin, white, and it flashes with the snare as a camera would
    rim = st["rim"]
    movie[rim] = np.maximum(movie[rim], c["border"] * ((0.30 + 0.6 * ear.crack) * f.knob["border"]))
    # it opens out of its corner, and shrinks back to a snapshot while the bass is away
    want = 3.0 if m["whole"] else 0.95
    m["size"] += (want - m["size"]) * (1 - np.exp(-beats / (0.45 if m["whole"] else 1.0)))
    if m["size"] < 2.8:
        away, size = st["away"][st["from"]], m["size"]
        movie *= (away < size)[:, None]
        movie += c["border"] * np.clip(1.5 - np.abs(away - size) / 0.10, 0, 1)[:, None]
    rgb += movie * light
    f.light("snap", c["border"], 0.3 + 0.7 * ear.crack)
