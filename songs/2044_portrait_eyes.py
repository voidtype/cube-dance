"""A wall safe behind a portrait whose eyes move. Two pale ovals sit on the top front rail and their dark
pupils follow a lone mint dot wherever it steps; when it stops to look round they snap to dead ahead and
act innocent. Each note of the melody is a step of the dot, along the floor and up
the two front posts. In the breakdown they get heavy lids and one
eye opens at a time. At the drop the dot stands still and the eyes can't help it: they slide right off the
frame and run round the cube, hunting for it, while the empty picture frame is left behind. The kick
knocks on the posts. Each chorus catches the dot in another corner and sends the eyes the other way: the wall
safe turns its dial under them, then a second lot runs along the floor, and at last there are eyes down every post.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Move For Me (Extended Mix)", "artist": "Deadmau5, Kaskade", "bpm": 128.0, "seconds": 388}
SWATCHES = {"mint": "#20ff9a", "pale": "#ffe6c4", "gilt": "#c06a10", "wine": "#7a0838", "iris": "#6a4cff"}
KNOBS = {"eyes": Knob(1.0, 0.6, 1.5), "gilt": Knob(0.7, 0, 1.2)}
PADS = {"blink": Pad("fire", "pale")}

# Where the dot may stand: down one front post, along the front floor rail, up the other, and back again
_GO = [[-1, 0.3], [-1, -0.35], [-1, -1], [-0.5, -1], [0, -1], [0.5, -1], [1, -1], [1, -0.35], [1, 0.3]]
WALK = np.array([[a, b, 1] for a, b in _GO + _GO[7:0:-1]], np.float32) * 1.3
WALK = np.concatenate((WALK, np.array([[1.3, 1.3, 1.3]], np.float32)))      # and one place it's only ever caught in
STEPS = 16
CAUGHT = (6, 2, 16, 6)      # where each chorus finds it: near right, near left, up on the frame, near right
# What the eyes do in each chorus, eight bars at a time: 0 run, 1 run on the floor too, 2 the safe, 3 down the posts
ACTS = ((0, 1, 0, 3), (2, 0, 3, 0), (1, 2, 0, 3), (3, 0, 1, 2))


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
            "inner": np.flatnonzero((np.abs(y) < 0.95) & (np.minimum(ax, az) > 1.0) & (np.minimum(ax, az) < 1.1)
                                    & (np.maximum(ax, az) > 1.3)),
            "front": np.flatnonzero(z > 1.0), "clock": 0.0, "hits": 0, "since": 999.0, "away": 0.0, "into": 0.0, "wait": 0.0,
            "dot": WALK[0].copy(), "place": 0, "was": 0, "hop": 1.0, "steps": 0, "look": 0.0, "look2": 0.0, "lid": 1.0, "blink": 0.0,
            "run": 0.0, "idle": 0.0, "flare": 0.0, "dial": 0.0}


def eye(rgb, where, s, high, wide, tall, look, lid, white, iris):
    """One eye drawn on the lights ``where``: ``s`` along it, ``high`` across from its outer lid, both in metres."""
    near = np.flatnonzero((np.abs(s) < wide + 0.1) & (np.abs(high) < tall))
    where, s, high = where[near], s[near], np.abs(high[near])
    u = (s - 0.13 * look) / (wide * np.sqrt(1 - np.square(high / tall)))    # -1 to 1 from one end to the other
    lash = high < 0.15
    gap = np.abs(u - 0.36 * look)
    if lid < 0.25:          # shut: only a thin violet line is left
        rgb[where[~lash & (np.abs(u) < 0.8)]] += iris * 0.45
        return
    oval = (np.abs(u) < 1) & (~lash if lid < 0.62 else True)      # a heavy lid hides the outer line
    rgb[where[oval & (gap >= 0.54)]] += white
    rgb[where[oval & (gap >= 0.34) & (gap < 0.54)]] += iris * 1.5


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, dt, span, xyz = s.ear, f.dt, s.span, st["xyz"]
    if f.discontinuity:
        st.update(run=0.0, look=0.0, lid=1.0, idle=0.0, hop=1.0, hits=0, since=999.0, away=0.0, into=0.0, wait=0.0)
    alive = min(1.0, 3 * f.energy)
    beats = 0.0 if f.freeze else dt / span
    st["clock"] += beats + ((f.audio.beat - st["clock"] + 0.5) % 1.0 - 0.5) * min(1.0, 5 * dt)
    clock = st["clock"]
    # --- the choruses. The score calls most of them. If it misses one (the drums come back after a quiet stretch, or
    # the deck says a chorus began), go dark for a beat and land it on the next
    st["since"] = min(999.0, st["since"] + beats)
    st["into"] = st["into"] + beats if f.track and f.track.phrase and f.track.phrase.kind == "chorus" else 0.0
    st["away"] = max(st["away"], s.calm)
    playing = s.drive > 0.6
    landed = st["wait"] > 0 and st["wait"] - beats <= 0 and playing
    st["wait"] = max(0.0, st["wait"] - beats)
    if playing:
        missed = st["away"] > 10 or 1 < st["into"] < 4
        if missed and st["hits"] and st["since"] > 20 and st["wait"] <= 0 and not landed and ear.beat:
            st["wait"] = 1.0
        st["away"] = 0.0
    hit = s.drop or landed
    if hit:
        st["hits"] += 1
        if f.track and f.track.duration:      # mixed in halfway: join the story where the song is
            part = (f.track.elapsed or 0) / f.track.duration
            st["hits"] = max(st["hits"], 1 + (part > 0.45) + (part > 0.6) + (part > 0.85))
        st["since"], st["wait"], st["away"] = 0.0, 0.0, 0.0
    since, turn = st["since"], max(0, st["hits"] - 1) % 4
    # once they're loose they stay loose for as long as the drums play
    storm, calm = s.storm > 0.55 or (s.drops > 0 and s.drive > 0.6), s.calm > 6
    mint, pale, gilt, wine, iris = (c[k] for k in ("mint", "pale", "gilt", "wine", "iris"))

    # --- the dot: a step for each note, and it stops to look round when they stop
    st["idle"] += beats
    step = h.note and st["hop"] > 0.7 and not (storm and since < 32)
    if step or (st["idle"] > 6 and ear.beat and not storm):
        n = -1 if f.reverse else 1
        st["was"], st["place"] = st["place"], 8 if st["place"] == STEPS else (st["place"] + n) % STEPS
        st["hop"], st["steps"], st["idle"] = 0.0, st["steps"] + 1, 0.0
    if hit:                # caught in the open: it stands dead still in a corner
        st["was"] = st["place"] = CAUGHT[turn]
        st["hop"] = st["flare"] = 1.0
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
        want = 0.95 * np.sign(dot[0]) if int(st["idle"] * 2) % 4 == 0 else 0.0
    st["look"] += (want - st["look"]) * (1 - np.exp(-dt / (0.05 if honest else 0.16)))
    want = 0.0 if honest else float(np.clip(-dot[2] / 1.3, -1, 1))
    st["look2"] += (want - st["look2"]) * (1 - np.exp(-dt / (0.05 if honest else 0.16)))
    if f.pad["blink"].pressed or (ear.beat and ear.beats % 16 == 13):
        st["blink"] = 1.0
    st["blink"] = max(0.0, st["blink"] - beats * 2.5)
    lid = 1.0 - np.sin(np.pi * st["blink"])
    if calm:
        lid = min(lid, 0.40 + 0.5 * np.clip(ear.voice * 1.4, 0, 1))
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
    if not storm:           # the thin inside line of each frame, so the eyes sit in a picture
        rgb[st["inner"]] += gilt * (0.3 * f.knob["gilt"] / 0.7 * alive)
    if not calm and not storm:
        # The kick knocks on one side of the frame and then the other, and further round once it gets going
        side = 1.0 if ear.beats % 2 else -1.0
        deep = xyz[:, 2] > (0.9 if act < 1 else -9.0)
        dash = deep & (xyz[:, 0] * side > 0.93) & (np.abs(y) < 0.9) & ((y * 1.6 + 0.2) % 1 < 0.6)
        rgb += (dash * ear.thump * 0.8 * alive)[:, None] * gilt
        if act >= 1:            # the snare rattles the bottom of the frame
            rgb[low] += (((st["round"][low] * 6 + 0.5 * (ear.beats // 2)) % 1 < 0.5) * ear.crack * 0.8 * alive)[:, None] * iris
        if act >= 2:            # the red wall behind it breathes with the bass
            back = (xyz[:, 2] < -0.9) & (np.abs(y) < 0.9) & ((y * 2.3 + 0.25 * clock) % 1 < 0.5)
            rgb += (back * ear.rumble * 0.8 * alive)[:, None] * wine

    if not storm:
        # One portrait at first, then the one on the next wall is watching as well
        for wall, look in ((0, st["look"]), (1, st["look2"]))[:1 if act < 1 and not calm else 2]:
            for j, mid in enumerate((0.235, 0.765)):
                open_ = st["lid"]
                if calm:
                    open_ *= 1.0 if (int(clock // 8) + j + 2 * wall) % 3 else 0.1
                gap = (st["round"][top] - wall - mid) * 2.6
                eye(rgb, top, gap, y[top] - 1.28, 0.41 * min(size, 1.2), 0.40, look, open_, white, colour)
        if calm:                # moonlight through a window crosses the back wall
            bar = np.abs((xyz[:, 0] + 0.6 * y - 1.3 * np.sin(clock * np.pi / 16)))
            rgb += ((bar < 0.26) & (xyz[:, 2] < -0.9))[:, None] * iris * (0.4 * alive)
    else:
        kind = ACTS[turn][int(since // 32) % 4 if since < 900 else 0]
        # They leave the wall to the right, faster and faster, with a skid at each corner
        rush = np.clip(since / 4, 0, 1)
        st["run"] = 0.0 if hit else st["run"] + beats * (0.12 + 0.38 * rush) * (1 + 0.5 * np.cos(2 * np.pi * clock))
        run = st["run"] * (-1 if turn % 2 else 1)
        way = 0.9 * np.sign(run or 1) * np.sign(np.sin(clock * np.pi / 4) + 0.65)
        rings = ((top, 1.28, 0.0),) if kind in (0, 2) else ((top, 1.28, 0.0), (low, -1.28, 2.0))
        if kind < 3:
            for n, (where, level, shift) in enumerate(rings):
                r, across = st["round"][where], y[where] - level
                go = -run if n else run
                for mid in (0.235, 0.765):   # a pair from every wall, so the front is never empty
                    gap = ((r - mid - go - shift + 0.5) % 1 - 0.5) * 2.6
                    eye(rgb, where, gap, across, 0.41 * min(size, 1.2), 0.40, way if not n else -way, st["lid"], white, colour)
        if kind == 2:           # the safe: a ring of ticks on the floor, turning a notch a beat
            st["dial"] += ((np.floor(clock) - st["dial"] + 8) % 16 - 8) * min(1.0, 18 * dt)
            r = st["round"][low]
            tick = (r * 4 + 0.25 * st["dial"]) % 1.0 < 0.28
            mark = np.abs((r - 0.5 + 0.125 * st["dial"] + 2) % 4 - 2) < 0.16
            rgb[low] += (tick * 0.6)[:, None] * gilt + (mark * 1.0)[:, None] * wine * 2
        elif kind == 3:         # eyes down every post, two by two, all looking for it
            for j, on in enumerate(st["posts"]):
                open_ = 1.0 if (int(clock // 2) + j) % 4 != 3 else 0.1
                side = xyz[on, 0] * np.sign(xyz[on, 0]) + np.abs(xyz[on, 2]) - 2.6
                for mid in (0.62, -0.62):
                    slide = 0.12 * np.sin(clock * np.pi / 2)
                    eye(rgb, on, y[on] - mid - slide, side, 0.44 * size, 0.62, np.sin(clock * np.pi / 2 + j), open_, white * 0.9, colour)
        hung = since % 64
        if hung < 32:           # where the picture hung: an empty outline, knocked crooked
            tilt = 0.16 * np.exp(-hung / 10) * np.cos(np.pi * hung / 2)
            line = np.abs(np.abs(fy - tilt * fx) - 0.86) < 0.07
            rgb[front] += (line * (0.4 + 0.6 * ear.thump))[:, None] * gilt
        # The kick is the wall being knocked on: one front post and the one furthest from it, then the other two
        if kind != 3:
            for j in (0, 2) if ear.beats % 2 == 0 else (1, 3):
                on = st["posts"][j]
                rgb[on] += ((np.abs(y[on]) < 0.75 * ear.thump) * 0.9)[:, None] * wine * 1.8
        if kind in (0, 3):      # the snare rattles the floor rail
            rgb[low] += (((st["round"][low] * 6 + 0.5 * (ear.beats // 2)) % 1 < 0.5) * ear.crack * 0.8)[:, None] * iris

    dark = 0.04 if st["wait"] > 0 else 1.0
    rgb *= s.light * dark * (1 - 0.25 * h.shine)
    # --- the hero: the mint dot. A ring opens from it with each note
    show = alive * s.hero_light * max(dark, 0.3)
    gap = np.sqrt(np.square(xyz - dot).sum(1))
    flare = st["flare"]
    close = np.flatnonzero(gap < 0.62)      # a little darkness round it
    rgb[close] *= np.clip((gap[close] - 0.48) * 8, 0, 1)[:, None]
    rgb[close] += (np.clip((0.30 + 0.14 * flare - gap[close]) * 25, 0, 1) * show)[:, None] * (mint * 0.75 + 0.25 * flare)
    off = np.abs(gap - 0.42 - 1.4 * (1 - flare))
    ring = np.flatnonzero(off < 0.09)
    rgb[ring] += ((1 - off[ring] / 0.09) * flare * flare * 0.9 * show)[:, None] * mint
    f.light("blink", pale, 0.3 + 0.7 * st["blink"])
