"""The cube that can't decide which way it faces. Before the drop it's only a draughtsman's box in dashed pale blue,
with one clay edge drawn in, then two, now on the near side and now on the far one. The drop fills in the whole
front, solid clay, and then the front goes black and it's the back that's solid, and nothing has moved: that's asked
on nearly every beat, later of top and bottom, of left and right, and of an impossible box whose halves disagree.
Each bass note breaks the solid lines open somewhere else on every edge. In the next drop the outline is gone: two
smaller boxes, one clay and one blue, stand turned inside each other and trade colours with each question."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Ask Yourself Feat Klax (Original Mix)", "artist": "Foreign Concept", "bpm": 170.0, "seconds": 350}
SWATCHES = {"clay": "#ff5a24", "umber": "#c23a10", "line": "#7cc4ff", "ink": "#1c4fd0", "chalk": "#fff1de"}
ASK = (0, 1, 0, 1, 0, 0, 1, 0)          # which side is the near one, beat by beat: the front gets the last word
PHASE = np.array([0.0, 1.9, 3.7, 5.2, 0.9], np.float32)  # top, right, bottom, left, and the lines between the faces


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    size = np.abs(p)
    along = size.argmin(axis=1)
    u = p[np.arange(cube.n), along]
    face = size[:, 2] > 0.6
    joins = along == 2
    flat = along == 0
    pos = np.where(joins, 4, np.where(flat, np.where(p[:, 1] > 0, 0, 2), np.where(p[:, 0] > 0, 1, 3)))
    pen = (np.arctan2(p[:, 1], p[:, 0]) / (2 * np.pi) + 0.375) % 1.0  # how far the pen has gone round each square
    return {"hero": Hero("bass", 45, 260), "score": Score(), "p": p, "u": u, "pos": pos, "phase": PHASE[pos],
            "front": face & (p[:, 2] > 0), "back": face & (p[:, 2] < 0), "outer": np.sort(size, axis=1)[:, 1] > 0.86,
            "pen": pen.astype(np.float32), "corner": np.asarray(cube.corners).astype(np.float32), "joins": joins,
            "slant": (p[:, 0] - p[:, 1] + 0.6 * p[:, 2]).astype(np.float32),
            "goal": 0, "count": 0, "step": 0, "slide": 0.0, "drawn": 0.0, "turn": 0.0, "turn_to": 0.0, "open": 0.0,
            "tick": 0.0, "flip": 9.0, "big": False, "thin": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, p, u, beats = s.ear, st["p"], st["u"], f.dt / s.span
    if f.discontinuity:
        st.update(goal=0, count=0, step=0, open=0.0, flip=9.0, big=False, thin=0.0)
    alive = min(1.0, 4 * f.energy)
    drive = max(s.drive, 0.95 * ear.drive)  # a bar that stumbles is still a bar
    front, back, pos, outer = st["front"], st["back"], st["pos"], st["outer"]

    # In a drop from the moment it lands until the chorus is over
    song = f.track if f.track is not None and f.track.phrase else None
    st["thin"] = st["thin"] + beats if drive < 0.3 else 0.0
    if s.drop:
        st.update(big=True, count=-1, goal=1, flip=0.0)
    elif s.since > 4 and (song is not None and song.phrase.kind != "chorus" or st["thin"] > 12):
        st["big"] = False
    big, scene = st["big"], s.scene % 4
    twin = big and s.drops % 2 == 0 and scene != 2

    # The question: every 8 beats, then 4, then 2. In a drop it's nearly every beat.
    asked = s.drop
    if ear.beat or s.drop:
        st["count"] += 1
        if big:
            goal = ASK[st["count"] % 8] if not twin else st["count"] % 2
            asked = asked or goal != st["goal"]
            st["goal"] = goal
        elif st["count"] % (2 if s.drops and drive > 0.5 else 4 if s.opened > 32 else 8) == 0:
            st["goal"] ^= 1
            asked = True
    if asked:
        st["step"] += 1
        st["flip"] = 0.0
    st["flip"] += beats
    goal, step, flash = st["goal"], st["step"], float(np.exp(-st["flip"] / 0.5))

    # Each bass note moves the breaks on
    if h.note:
        st["turn_to"] += np.pi / 3
        st["open"] = 1.0
    st["open"] += (0.45 * h.on - st["open"]) * (1 - np.exp(-beats / 0.45))
    st["turn"] += (st["turn_to"] - st["turn"]) * (1 - np.exp(-beats / 0.14))
    wide = st["open"]
    lean = np.sin(PHASE + st["turn"])[pos].astype(np.float32)
    st["tick"] = 1.0 if ear.snap else st["tick"] * np.exp(-beats / 0.35)
    st["slide"] += beats * (0.10 + 0.5 * drive * ear.rumble)
    st["drawn"] = min(1.0, st["drawn"] + beats / 16)
    rub = float(np.clip(s.togo / 8, 0.12, 1))  # a build rubs each line out from its middle
    early = float(np.clip(1.5 - s.since / 16, 0, 1))

    ink = {name: np.zeros(len(rgb), np.float32) for name in SWATCHES}
    if big and not twin:
        # --- one side solid, the other black
        swap = s.drops % 2 == 0
        axis = 1 if swap else (2, 1, 2, 0)[scene]
        d = p[:, axis] if swap or scene != 2 else np.where(p[:, 0] < 0, -p[:, 2], p[:, 2])  # the impossible box
        d = -d if goal else d
        on = d > 0.6
        hatch = (st["slant"] * 1.7 - st["slide"]) % 1.0
        shade = hatch < 0.34 + 0.16 * ear.rumble + 0.25 * early
        warm, cold, dark = ("line", "clay", "umber") if swap else ("clay", "line", "ink")
        ink[warm] += on * np.where(np.abs(d) > 0.86, 0.80, 0.62 * shade) * (0.80 + 0.45 * flash + 0.15 * ear.thump)
        # the lines that join the two sides start from the solid one and give out
        ink[cold] += (~on & (d > 0.6 - (0.25 + 0.75 * flash))) * 0.55
        # the box folded inside breaks each solid line open, on every edge somewhere else
        gap = np.abs(u - 0.58 * lean) - (0.12 + 0.20 * wide)
        inner = on & (gap < 0) & (st["corner"] < 0.5)
        for name in ink:
            ink[name][inner] = 0.0
        ink[dark] += inner * (0.35 + 0.5 * wide)
        ink["chalk"] += (on & (np.abs(gap) < 0.05) & (st["corner"] < 0.5)) * (0.5 + 0.5 * wide)
        ink["chalk"] += st["corner"] * on * st["tick"] * 0.6
    elif twin:
        # --- the outline is gone. Two boxes, turned inside each other, trade colours
        half = 0.19 + 0.05 * ear.thump + 0.05 * early + 0.03 * wide
        where = (front | back) if scene != 3 else np.ones(len(u), bool)
        for i, side in enumerate((1.0, -1.0)):
            gap = np.abs(u - side * (0.47 + 0.18 * side * lean)) - half
            body, rim = where & (gap < 0), where & (np.abs(gap) < 0.045)
            first = front == bool(i ^ goal)  # the back always gives the other answer
            glow = 0.70 + 0.45 * flash + 0.2 * wide
            ink["clay"] += (body & first) * glow
            ink["line"] += (body & ~first) * (glow * 0.8)
            ink["chalk"] += rim * (0.45 + 0.45 * wide)
        ink["ink"] += st["corner"] * front * (0.55 if scene == 1 else 0.0)
        ink["chalk"] += st["corner"] * (front if goal else back) * st["tick"] * 0.8
    else:
        # --- only a drawing: the hidden lines of a box, dashed, and an edge or two inked in
        dash = (u * 4.5 + 0.25 + 0.5 * st["slide"]) % 1.0 < 0.36 * (0.5 + 0.5 * rub)
        ink["line"] += dash * outer * (0.40 + 0.25 * ear.air)
        here, there = (back, front) if goal else (front, back)
        k = step % 4
        if s.drops and drive > 0.5:  # after a drop it's two corners of a frame, one near and one far, trading places
            clay = front & ((pos == k) | (pos == (k + 1) % 4)) | back & ((pos == (k + 2) % 4) | (pos == (k + 3) % 4))
        else:
            clay = here & (pos == k)
            if s.opened > 32:
                clay = clay | there & (pos == (k + 2) % 4)
        clay = clay & (np.abs(u) > 1 - rub)
        ink["line"][clay] = 0.0
        ink["clay"] += clay * (0.55 + 0.25 * flash + 0.15 * ear.thump * drive)
        gap = np.abs(u - 0.5 * lean) - 0.24 * wide * rub
        inner = clay & (gap < 0) & (st["corner"] < 0.5)
        ink["clay"][inner] = 0.0
        ink["umber"] += inner * 0.25
        ink["chalk"] += (clay & (np.abs(gap) < 0.05) & (st["corner"] < 0.5)) * (0.7 * wide)
        ink["chalk"] += st["corner"] * clay * st["tick"] * 0.45
        if st["drawn"] < 1:
            undrawn = st["pen"] > st["drawn"] + 0.02
            for name in ink:
                ink[name][undrawn] = 0.0
    for name, amount in ink.items():
        rgb += amount[:, None] * c[name]
    rgb *= alive * (1.0 if big and s.since < 8 else s.light)
