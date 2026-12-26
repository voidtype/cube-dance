"""A wall safe behind a portrait whose eyes move. Two pale ovals sit on the top front rail and their dark
pupils follow a lone mint dot wherever it steps; when it stops to look round they snap to dead ahead and
act innocent. Each note of the melody is a step of the dot. In the breakdown they get heavy lids and one
eye opens at a time. At the drop the dot stands still and the eyes can't help it: they slide right off the
frame and run round the cube, hunting for it, while the empty picture frame is left behind. Later there
are eyes down every post, and the wall safe turns its dial.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Move For Me (Extended Mix)", "artist": "Deadmau5, Kaskade", "bpm": 128.0, "seconds": 388}
SWATCHES = {"mint": "#20ff9a", "pale": "#ffe6c4", "gilt": "#c06a10", "wine": "#7a0838", "iris": "#6a4cff"}
KNOBS = {"eyes": Knob(1.0, 0.6, 1.5), "gilt": Knob(0.7, 0, 1.2)}
PADS = {"blink": Pad("fire", "pale")}

# Where the dot may stand: the floor square and the two back posts, in one closed walk
WALK = np.array([[-1, -1, 1], [0, -1, 1], [1, -1, 1], [1, -1, 0], [1, -1, -1], [1, 0, -1], [1, 1, -1],
                 [0, 1, -1], [-1, 1, -1], [-1, 0, -1], [-1, -1, -1], [-1, -1, 0]], np.float32) * 1.3


def setup(cube):
    xyz = np.asarray(cube.xyz, np.float32)
    x, y, z = xyz.T
    ax, az = np.abs(x), np.abs(z)
    # The top square and the bottom one, unrolled: 0 to 4 going round, 0.5 is the middle of the front
    round_ = np.where((z >= ax), (x + 1.3) / 2.6, np.where(x >= az, 1 + (1.3 - z) / 2.6,
                      np.where(-z >= ax, 2 + (1.3 - x) / 2.6, 3 + (z + 1.3) / 2.6))).astype(np.float32)
    top, low = np.flatnonzero(y > 0.93), np.flatnonzero(y < -0.93)
    posts = [np.flatnonzero((np.abs(x - a) < 0.38) & (np.abs(z - b) < 0.38)) for a, b in
             ((-1.3, 1.3), (1.3, 1.3), (1.3, -1.3), (-1.3, -1.3))]
    return {"hero": Hero("lead", 380, 1300), "score": Score(), "xyz": xyz, "at": Place(cube),
            "round": round_, "top": top, "low": low, "posts": posts,
            "front": np.flatnonzero(z > 1.0), "clock": 0.0, "late": False,
            "dot": WALK[0].copy(), "place": 0, "was": 0, "hop": 1.0, "steps": 0, "look": 0.0, "look2": 0.0, "lid": 1.0, "blink": 0.0,
            "run": 0.0, "idle": 0.0, "flare": 0.0, "dial": 0.0}


def eye(rgb, where, s, high, wide, tall, look, lid, white, iris):
    """One oval drawn on the lights ``where``: ``s`` along it, ``high`` across, both in metres."""
    oval = np.square(s / wide) + np.square(high / tall) < 1
    oval &= np.abs(high) < tall * max(lid, 0.12)
    gap = np.abs(s - look * wide * 0.55) / wide
    pupil, ring = gap < 0.24, (gap >= 0.24) & (gap < 0.42)
    rgb[where] += (oval & ~pupil & ~ring)[:, None] * white + (oval & ring)[:, None] * iris


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, dt, span, xyz = s.ear, f.dt, s.span, st["xyz"]
    if f.discontinuity:
        st.update(run=0.0, look=0.0, lid=1.0, idle=0.0, hop=1.0)
    if s.drop:     # the last act has its own drop, also when the song is mixed in halfway
        st["late"] = s.drops > 1 or bool(f.track and f.track.duration and (f.track.elapsed or 0) > 0.5 * f.track.duration)
    alive = min(1.0, 3 * f.energy)
    beats = 0.0 if f.freeze else dt / span
    st["clock"] += beats + ((f.audio.beat - st["clock"] + 0.5) % 1.0 - 0.5) * min(1.0, 5 * dt)
    clock = st["clock"]
    storm, calm = s.storm > 0.55, s.calm > 6
    mint, pale, gilt, wine, iris = (c[k] for k in ("mint", "pale", "gilt", "wine", "iris"))

    # --- the dot: a step for each note, and it stops to look round when they stop
    st["idle"] += beats
    step = h.note and st["hop"] > 0.7 and not (storm and s.since < 32)
    if step or (st["idle"] > 6 and ear.beat and not storm):
        n = -1 if f.reverse else 1
        st["was"], st["place"] = st["place"], (st["place"] + n) % 12
        st["hop"], st["steps"], st["idle"] = 0.0, st["steps"] + 1, 0.0
    if s.drop:             # caught in the open: it stands dead still on the near corner
        st["was"] = st["place"] = 2
        st["hop"] = 1.0
    if h.note:
        st["flare"] = 1.0
    st["flare"] *= np.exp(-dt / ((0.9 if h.on else 0.4) * span))
    st["hop"] = min(1.0, st["hop"] + beats * 2.5)
    ease = 1 - (1 - st["hop"]) ** 3
    st["dot"] = WALK[st["was"]] * (1 - ease) + WALK[st["place"]] * ease
    dot = st["dot"]

    # --- what the eyes do about it
    honest = st["idle"] > 1.75 and not storm          # it has stopped, so look ahead
    want = 0.0 if honest else float(np.clip(dot[0] / 1.3, -1, 1))
    if honest and st["idle"] > 3.5:                  # and then a sly glance
        want = 0.45 * np.sign(dot[0]) if int(st["idle"] * 2) % 4 == 0 else 0.0
    st["look"] += (want - st["look"]) * (1 - np.exp(-dt / (0.05 if honest else 0.16)))
    want = 0.0 if honest else float(np.clip(-dot[2] / 1.3, -1, 1))
    st["look2"] += (want - st["look2"]) * (1 - np.exp(-dt / (0.05 if honest else 0.16)))
    if f.pad["blink"].pressed or (ear.beat and ear.beats % 16 == 13):
        st["blink"] = 1.0
    st["blink"] = max(0.0, st["blink"] - beats * 2.5)
    lid = 1.0 - np.sin(np.pi * st["blink"])
    if calm:
        lid = min(lid, 0.45 + 0.35 * np.clip(ear.voice * 1.4, 0, 1))
    st["lid"] += (lid - st["lid"]) * min(1.0, 30 * dt)
    size = f.knob["eyes"]
    white, colour = pale * alive, iris * (0.8 * alive)
    top, low = st["top"], st["low"]
    y = xyz[:, 1]

    # --- the picture frame: gilt corners, and a side of it on each kick
    front = st["front"]
    act = min(3, s.opened // 32)
    fx, fy = xyz[front, 0], y[front]
    bracket = (np.abs(fx) > 0.98) & (np.abs(fy) > 0.98) & (fy < 0.98)
    glow = f.knob["gilt"] * alive * (0.45 if not storm else 0.55)
    rgb[front] += (bracket * glow * (0.6 + 0.4 * ear.thump))[:, None] * gilt
    if not calm and not storm and act >= 1:
        side = ear.beats % 2
        dash = (np.abs(fx - (1.3 if side else -1.3)) < 0.38) & (np.abs(fy) < 0.9) & ((fy * 2.7) % 1 < 0.5)
        rgb[front] += (dash * ear.thump * 0.7 * alive)[:, None] * gilt
        if act >= 2:            # the red wall behind it breathes with the bass
            back = (xyz[:, 2] < -1.0) & (np.abs(y) < 0.9) & ((y * 2.3 + 0.25 * clock) % 1 < 0.35)
            rgb += (back * ear.rumble * 0.75 * alive)[:, None] * wine

    if not storm:
        # One portrait at first, then the one on the next wall is watching as well
        for wall, look in ((0, st["look"]), (1, st["look2"]))[:1 if act < 1 and not calm else 2]:
            for j, mid in enumerate((0.26, 0.74)):
                open_ = st["lid"]
                if calm:
                    open_ *= 1.0 if (int(clock // 8) + j + 2 * wall) % 3 else 0.3
                gap = (st["round"][top] - wall - mid) * 2.6
                eye(rgb, top, gap, y[top] - 1.28, 0.52 * size, 0.46, look, open_, white, colour)
        if calm:                # moonlight through a window crosses the back wall
            bar = np.abs((xyz[:, 0] + 0.6 * y - 1.3 * np.sin(clock * np.pi / 16)))
            rgb += ((bar < 0.26) & (xyz[:, 2] < -0.9))[:, None] * iris * (0.4 * alive)
    else:
        kind = (s.scene + 3 * st["late"] + max(0, s.drops - 2)) % 4
        # They leave the wall to the right, faster and faster, with a skid at each corner
        rush = np.clip(s.since / 4, 0, 1)
        st["run"] = 0.0 if s.drop else st["run"] + beats * (0.12 + 0.38 * rush) * (1 + 0.5 * np.cos(2 * np.pi * clock))
        run = st["run"] * (-1 if s.drops % 2 == 0 else 1)
        way = 0.9 * np.sign(run or 1) * np.sign(np.sin(clock * np.pi / 4) + 0.65)
        rings = ((top, 1.28, 0.0),) if kind in (0, 2) else ((top, 1.28, 0.0), (low, -1.28, 2.0))
        if kind < 3:
            for n, (where, level, shift) in enumerate(rings):
                r, across = st["round"][where], y[where] - level
                go = -run if n else run
                for mid in (0.26, 0.74, 2.26, 2.74):
                    gap = ((r - mid - go - shift + 2) % 4 - 2) * 2.6
                    eye(rgb, where, gap, across, 0.54 * size, 0.46, way if not n else -way, st["lid"], white, colour)
                    trail = (gap * np.sign(go or 1) < -0.62) & (gap * np.sign(go or 1) > -0.86)
                    rgb[where] += (trail * 0.8 * rush)[:, None] * iris
        if kind == 2:           # the safe: a ring of ticks on the floor, turning a notch a beat
            st["dial"] += ((np.floor(clock) - st["dial"] + 8) % 16 - 8) * min(1.0, 18 * dt)
            r = st["round"][low]
            tick = (r * 4 + 0.25 * st["dial"]) % 1.0 < 0.28
            mark = np.abs((r - 0.5 + 0.125 * st["dial"] + 2) % 4 - 2) < 0.16
            rgb[low] += (tick * 0.6)[:, None] * gilt + (mark * 1.0)[:, None] * wine * 2
        elif kind == 3:         # eyes down every post, two by two, all looking for it
            for j, on in enumerate(st["posts"]):
                open_ = 1.0 if (int(clock // 2) + j) % 4 != 3 else 0.12
                side = xyz[on, 0] * np.sign(xyz[on, 0]) + np.abs(xyz[on, 2]) - 2.6
                for mid in (0.62, -0.62):
                    slide = 0.12 * np.sin(clock * np.pi / 2)
                    eye(rgb, on, y[on] - mid - slide, side, 0.44 * size, 0.62, np.sin(clock * np.pi / 2 + j), open_, white * 0.9, colour)
        if s.since < 32:        # where the picture hung: an empty outline, knocked crooked
            tilt = 0.16 * np.exp(-s.since / 10) * np.cos(np.pi * s.since / 2)
            line = np.abs(np.abs(fy - tilt * fx) - 0.86) < 0.07
            rgb[front] += (line * (0.4 + 0.6 * ear.thump))[:, None] * gilt
        # The kick is the wall being knocked on, between two posts
        knock = st["posts"][(ear.beats * 2) % 4 if kind != 3 else 0]
        if kind != 3:
            rgb[knock] += ((np.abs(y[knock]) < 0.45 * ear.thump) * 0.9)[:, None] * wine * 1.8

    rgb *= s.light * (1 - 0.25 * h.shine)
    # --- the hero: the mint dot. A ring opens from it with each note
    show = alive * s.hero_light
    gap = np.sqrt(np.square(xyz - dot).sum(1))
    flare = st["flare"]
    rgb *= np.clip((gap - 0.48) * 8, 0, 1)[:, None] * 0.999 + 0.001
    rgb += (np.clip((0.30 + 0.14 * flare - gap) * 25, 0, 1) * show)[:, None] * (mint * 0.75 + 0.25 * flare)
    wave = 0.42 + 1.4 * (1 - flare)
    rgb += (np.clip(1 - np.abs(gap - wave) / 0.09, 0, 1) * flare * flare * 0.9 * show)[:, None] * mint
    f.light("blink", pale, 0.3 + 0.7 * st["blink"])
