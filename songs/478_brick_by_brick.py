"""A bat-and-ball brick game played against the night. Navy bricks are packed along the roof and the upper posts,
a short bat slides along the front floor, and one white ball bounces between them: floor on the kick, wall on the
snare, a brick gone each time. You see the ball as four marks, its height on the posts and its place on the rails.
At the drop it gets in above the wall: three balls rattle about, bricks burst by the handful and peach morning
burns through the holes, until the wall is gone and a new level is laid. The second drop plays it upside down."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "All Night", "artist": "Camo & Krooked", "bpm": 175.0, "seconds": 271}
SWATCHES = {"navy": "#1a2cc8", "peach": "#ff8a4c", "rose": "#ff3f5e", "ball": "#f6fbff", "bat": "#7fd8ff"}


def setup(cube):
    at = Place(cube)
    axes = np.stack((at.x, at.y, at.z), 1)
    axis = np.abs(axes).argmin(axis=1)
    along = axes[np.arange(cube.n), axis]
    count = np.where(axis == 1, 10, 8)
    spot = (along + 1) / 2 * count
    part = np.clip(spot.astype(int), 0, count - 1)
    brick = at.edge * 10 + part
    many = np.maximum(np.bincount(brick, minlength=120), 1)
    mid = np.stack([np.bincount(brick, axes[:, k], 120) / many for k in range(3)], 1)
    real = np.bincount(brick, minlength=120) > 0
    return {"hero": Hero("lead", 330, 1200), "score": Score(), "x": at.x, "y": at.y, "axis": axis, "brick": brick,
            "face": (np.abs(spot - part - 0.5) < 0.36), "mid": mid, "real": real,
            "near": np.where(at.z > 0.72, 1.0, 0.55).astype(np.float32), "front": at.z > 0.72,
            "wall": np.zeros(120, bool), "hit": np.zeros(120), "hole": np.zeros(120), "level": 0, "laid": False, "over": 1,
            "vote": 0.0, "odd": 0, "bat": 0.0, "clock": 0.0, "begun": False, "low": 0.0, "age": 999.0, "dawn": 0.0,
            "kick": 0.0, "rng": cube.rng}


def lay(st, awake):
    """Build the next level's wall."""
    x, y, z = st["mid"].T
    y = y * st["over"]
    kind = st["level"] % 4 if awake else 0
    if kind == 0:
        wall = y > 0.05                                             # roof and upper posts
    elif kind == 1:
        wall = (y > -0.75) & ((st["mid"] * 5 + 5).astype(int).sum(axis=1) % 3 > 0)  # nearly to the floor, with gaps
    elif kind == 2:
        wall = (y > 0.6) | (np.abs(y) < 0.35)                       # two storeys
    else:
        wall = y > -0.9 + 0.9 * np.abs(x - z) / 2                   # steps
    st["wall"][:] = wall & st["real"]
    st["hole"][:] = 0
    st["full"] = max(1, int(st["wall"].sum()))
    st["level"] += 1
    st["laid"] = True


def knock(st, x, y, count):
    """Take out the bricks nearest to where the ball hit, front ones first, and their twins behind."""
    there = np.flatnonzero(st["wall"])
    if not len(there):
        return
    m = st["mid"][there]
    far = np.square(m[:, 0] - x) + np.square(m[:, 1] - y) + 0.12 * (1 - m[:, 2])
    gone = there[np.argsort(far)[:count]]
    st["wall"][gone] = False
    st["hit"][gone] = st["hole"][gone] = 1.0


def tri(v):
    """Back and forth between -1 and 1 in two beats, -1 on the even ones."""
    return 1 - 2 * abs(v % 2 - 1)


def past_first(track):
    """Mixed in after the first chorus: the deck knows it has been."""
    now = getattr(track, "elapsed", None)
    return now is not None and any(p.kind == "chorus" and p.end <= now for p in track.phrases or ())


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(begun=False, low=0.0, laid=False, age=999.0, level=0, over=1, dawn=0.0)
        st["hit"][:] = 0
    alive = min(1.0, 4 * f.energy)
    fall = lambda n: float(np.exp(-beats / n))
    go = s.drop or (ear.drive > 0.7 and st["low"] > 10 and s.togo > 90 and st["begun"])
    st["low"] = st["low"] + beats if ear.drive < 0.4 else 0.0 if ear.drive > 0.7 else st["low"]
    st["age"] += beats
    if go or s.opened > 260 and not st["begun"]:
        st["over"] = -st["over"] if st["begun"] else 1
        st.update(begun=True, low=0.0, age=0.0, level=0)
        lay(st, True)
        knock(st, 0.0, st["over"], 26)
    elif not st["begun"] and s.opened > 4 and past_first(f.track):
        st.update(begun=True, level=0, laid=False)
    awake = st["begun"] and (st["age"] < 16 or ear.drive > 0.5)
    if not st["laid"] or st["wall"].sum() < 0.22 * st["full"]:
        lay(st, awake)
    st["hit"] *= fall(0.4)
    st["hole"] *= fall(24.0 if awake else 3.0)
    st["kick"] = 1.0 if ear.kick else st["kick"] * fall(0.35)
    st["dawn"] += (awake - st["dawn"]) * (1 - fall(0.08 if awake else 2.0))
    over, dawn = st["over"], st["dawn"]
    x, y, axis, near = st["x"], st["y"] * over, st["axis"], st["near"]

    # The clock of the game: the snare is when the ball is at the wall
    phase = float(f.audio.beat) if f.audio.bpm else 0.0
    now = ear.beats + phase
    if ear.snap and phase < 0.3:
        st["vote"] = 0.9 * st["vote"] + (1 if (ear.beats + st["odd"]) % 2 else -1)
        if st["vote"] < -3:
            st["odd"] ^= 1
            st["vote"] = 0.0
    now += st["odd"]
    st["clock"] += beats
    many = 3 if awake else 1
    balls = []
    for j in range(many):
        pace = (0.62, 0.9, 0.47)[j]
        bx = tri(st["clock"] * pace + 0.37 * j)
        by = tri(now) if j < 1 else tri(now * 2 + 0.5 * j) * 0.45 + 0.55  # these are in above the wall
        balls.append((bx, by))
    bx = balls[0][0]
    if ear.snap or (ear.beat and awake) or (ear.beat and int(now) % 2 == 1):
        knock(st, bx, over * (1.0 if ear.beats % 4 < 2 else 0.4), 4 if awake else 1)
    if h.note and h.held > 0.12:  # each clear note takes one of its own
        side = -1 if s.opened % 2 else 1
        knock(st, side, over * (2 * h.pitch - 1), 2 if awake else 1)

    # Night: the wall. Morning: what shows through it.
    brick, face = st["brick"], st["face"]
    wall = st["wall"][brick] * face
    hole = np.where(st["wall"], 0.0, st["hole"])[brick] * face
    rgb += c["navy"] * (wall * near * alive * (0.42 - 0.12 * dawn + 0.12 * ear.rumble))[:, None]
    high = np.clip(0.5 + 0.5 * y, 0, 1)[:, None]
    sky = c["rose"] + (c["peach"] - c["rose"]) * high
    light = np.where(hole > 0.05, 0.25 + 0.75 * hole, 0) * (0.22 + dawn * (0.48 + 0.30 * ear.rumble))
    rgb += sky * (light * near * alive)[:, None]
    rgb += (c["ball"] * (1 - dawn) + c["peach"] * dawn) * (st["hit"][brick] * face * near * alive * (0.45 + 0.15 * dawn))[:, None]

    # The bat, and the floor it stands on when the kick is strong
    st["bat"] += (bx - st["bat"]) * (1 - fall(0.3))
    floor = (y < -0.72) & (axis != 1)
    bat = floor & (axis == 0) & (np.abs(x - st["bat"]) < 0.26 + 0.16 * st["kick"])
    rgb += c["bat"] * (bat * near * alive * (0.55 + 0.45 * st["kick"]))[:, None]
    if awake:
        rgb += c["rose"] * ((floor & ~bat | (y < -1 + 0.75 * st["kick"])) * near * st["kick"] * alive * 0.7)[:, None]
    rgb *= s.light

    # The ball: its height on the posts, its place on the rails, brightest where it's closest
    shine = np.zeros(len(x), np.float32)
    post, rail = axis == 1, axis == 0
    for j, (px, py) in enumerate(balls):
        size = 0.13 if j == 0 else 0.08
        mark = (post & (np.abs(y - py) < size)) * np.clip(1.05 - 0.45 * np.abs(x - px), 0.12, 1)
        mark = mark + (rail & (np.abs(x - px) < size)) * np.clip(1.05 - 0.45 * np.abs(y - py), 0.12, 1)
        shine = np.maximum(shine, mark * (1.0 if j == 0 else 0.7))
    rgb *= (1 - 0.8 * np.minimum(shine, 1))[:, None]
    rgb += c["ball"] * (shine * near * near * alive * s.hero_light)[:, None]
