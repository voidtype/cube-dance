"""Half drawn, half real. The front of the cube is a graphite scribble, redrawn on every beat, and the
back is a solid room in warm skin tones that swells with the kick. In the verses a hand of light, five
fingers and a wrist, goes round the front square and leaves a pencil line behind it, then rubs it out.

On the chorus the scribble throws itself wall to wall. A hard join slams across the cube on the high
notes: flesh on one side of it, pencil on the other, and the wall it hits lights up. In the second chorus
the join is thrown up and down as well. In the last one it breaks through: the front stays real, and the
pencil is left as cracks running over it.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Take on Me", "artist": "a-ha", "bpm": 169.56, "seconds": 224}
SWATCHES = {"lead": "#8fa0c4", "paper": "#f2f4ff", "flesh": "#ff9650", "blood": "#ff5a1e"}


def setup(cube):
    at, rng = Place(cube), cube.rng
    x, y, z = at.x, at.y, at.z
    # Round the front square, clockwise from its top left corner, 0 to 1
    flat = np.abs(y) >= np.abs(x)
    u = np.where(flat, np.where(y > 0, (x + 1) / 8, 0.5 + (1 - x) / 8),
                 np.where(x > 0, 0.25 + (1 - y) / 8, 0.75 + (y + 1) / 8)) % 1.0
    wobble = rng.random((8, len(cube.runs)))[:, at.run]
    pages = []
    for k in range(8):  # the same drawing, never drawn the same way twice
        way = 0.9 * (-1) ** k + rng.uniform(-0.25, 0.25)
        line = 15 * (x + way * y + 0.7 * z) + 2.6 * wobble[k] + 6 * rng.random()
        pages.append(((np.sin(line) > 0.45) * (0.55 + 0.45 * wobble[(k + 3) % 8])).astype(np.float32))
    return {"hero": Hero("lead", 480, 1500), "score": Score(), "at": at, "u": u.astype(np.float32),
            "pages": pages, "page": 0, "front": np.clip((z + 0.15) * 12, 0, 1), "back": (z < -0.72).astype(np.float32), "outer": (z > 0.93), "hand": 0.0, "goal": 0.0,
            "side": 1, "join": 1.3, "axis": 0, "wait": 0.0, "hit": 0.0, "hits": 0, "thump": 0.0, "real": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st.update(hit=0.0, wait=0.0, real=0.0, thump=0.0)
    alive, drive = min(1.0, 3 * f.energy), s.drive
    storm = float(np.clip((s.storm - 0.6) / 0.3, 0, 1))  # a loud verse is still a verse
    hush = float(np.clip(s.togo / 8, 0.25, 1))  # the drawing thins out before a chorus
    st["wait"] += beats
    if ear.beat or h.note and st["wait"] > 0.45:
        st["page"] = (st["page"] + 1) % 8
    st["thump"] = 1.0 if ear.beat else st["thump"] * np.exp(-beats / 0.45)
    thump, front = st["thump"], st["front"]
    last = s.drops >= 3 and storm > 0.4
    st["real"] += (last - st["real"]) * (1 - np.exp(-beats / 1.5))
    page = st["pages"][st["page"]]

    # --- verses: pencil in front, a real room behind ---
    calm = 1 - storm
    if calm > 0.01:
        full = 0.3 + 0.7 * drive
        rgb += c["lead"] * (page * front * (0.20 + 0.34 * drive + 0.16 * ear.crack * drive) * calm * hush)[:, None]
        room = st["back"] * (0.05 + 0.62 * max(0.0, thump - 0.12) * drive + 0.10 * (1 - drive)) * calm * hush
        rgb += (c["blood"] * 0.6 + c["flesh"] * 0.4) * room[:, None]
        # The hand goes a step on every beat. It draws one lap and rubs out the next.
        if ear.beat:
            st["goal"] += 1 / 16
        st["goal"] += beats * 0.02 * (drive < 0.3)
        st["hand"] += (st["goal"] - st["hand"]) * (1 - np.exp(-beats / 0.22))
        lap, spot = int(st["hand"]) % 2, st["hand"] % 1.0
        near = g.z > 0.72
        drawn = (st["u"] < spot) if lap == 0 else (st["u"] >= spot)
        rgb += c["paper"] * (st["outer"] * drawn * (0.26 + 0.25 * thump * drive) * full * calm * hush)[:, None]

    # --- choruses: the join is thrown from wall to wall ---
    if s.drop:
        st["wait"], st["side"], st["hit"] = 0.0, -st["side"], 1.0
    elif storm > 0.3 and st["wait"] > 0.95 and (h.note or ear.beat and st["wait"] > 1.9):
        st["wait"], st["side"], st["hit"] = 0.0, -st["side"], 1.0
        st["hits"] += 1
        st["axis"] = int(s.drops >= 2 and st["hits"] // 4 % 2)  # from the second chorus, floor to ceiling too
    st["hit"] *= np.exp(-beats / 0.7)
    st["join"] += (0.45 * st["side"] - st["join"]) * (1 - np.exp(-beats / 0.28))
    if storm > 0.01:
        along = g.y if st["axis"] else g.x
        wide = 0.25 * np.sin(5 * g.z + 4 * (g.x if st["axis"] else g.y) + 2.4 * st["page"])  # a torn edge
        flesh = np.clip((st["join"] - along + wide * 0.5) * 9, 0, 1)
        real = np.maximum(flesh, st["real"] * front)
        glow = np.where(front > 0.5, 0.62 + 0.22 * thump, 0.55 * max(0.0, thump - 0.15))
        rgb += (c["blood"] * 0.45 + c["flesh"] * 0.55) * (real * glow * storm * hush)[:, None]
        rgb += c["lead"] * (page * (1 - real) * (0.5 + 0.3 * ear.crack) * storm * hush)[:, None]
        if st["real"] > 0.01:  # what's left of the pencil: dark cracks over the real thing
            rgb *= (1 - 0.8 * st["real"] * front * (page > 0.85))[:, None]
        tear = np.clip(1.5 - np.abs(st["join"] - along + wide * 0.5) * 6, 0, 1)
        rgb += c["paper"] * (tear * 0.8 * storm)[:, None]
    rgb *= alive * s.light * (1 - 0.25 * h.shine * calm)

    # --- the hero, last ---
    show = alive * s.hero_light
    if calm > 0.01:
        gap = (spot - st["u"] + 0.5) % 1.0 - 0.5  # behind the fingertips is positive
        fingers = (gap > -0.055) & (gap < 0.03) & ((gap + 0.055) % 0.0215 < 0.0135)
        palm = (gap >= 0.03) & (gap < 0.085)
        arm = palm & (g.z > -0.5)
        rgb += c["flesh"] * (near * (fingers * 1.1 + palm * 0.8) * (0.65 + 0.5 * h.level) * calm * show)[:, None]
        rgb += c["blood"] * (arm * ~near * 0.6 * calm * show)[:, None]
    if storm > 0.01:
        wall = np.clip((along * st["side"] - 0.70) * 12, 0, 1)
        rgb += c["paper"] * (wall * st["hit"] * (0.35 + 0.65 * front) * 0.9 * storm * show)[:, None]
