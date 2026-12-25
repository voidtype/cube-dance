"""A school corridor at four on a Saturday, and the five people kept in it. The voice is one raised arm:
a single gold post that climbs from the floor to a fist, whose four knuckles close one per syllable.
Lockers: four teal doors hinged on the posts, swinging as hard wedges and slamming shut on the snare.
Skylight: a slanted shaft of late sun with a window bar's shadow through it, creeping round the frame.
Where sun and locker cross, the crossing turns pink. Five small dots, one colour each, walk the frame on the
beat, never together. When the song goes quiet the lockers go dark, the five sit in a row on one floor edge
under the skylight, one at a time gets up and walks a lap, and only the fingertips of the arm show.
First drop: every locker flies open at once round the fist, then they slam in facing pairs. After it the arm
goes up on a different post every eight bars. Second drop: four fists go through the roof, a gold ring overhead
that breaks and draws back into the hands, then all four arms pump and the five dance in lines. Eight bars on,
the arms roll round the room and the lockers come back in the five's own colours."""
import numpy as np
from cube_dance.songkit import Hero, Score, Walkers, box, inside, turned

API = 1
SONG = {"title": "Don't You (Forget About Me) - Remastered 2001", "artist": "Simple Minds", "bpm": 111.48, "seconds": 261}
SWATCHES = {"locker": "#007C86", "slam": "#48E8DC", "sun": "#FF9A2E", "fist": "#FFC04A", "hot": "#FF3A12",
            "brain": "#7CD62A", "athlete": "#2050FF", "basket": "#8A28FF", "princess": "#FF3C96", "criminal": "#FF1E14"}
FIVE = ("brain", "athlete", "basket", "princess", "criminal")
POSTS = ((-1, -1), (1, -1), (1, 1), (-1, 1))  # x and z, in order round the floor
ARM = 2                                       # the post the fist climbs


def setup(cube):
    p = cube.xyz.astype(np.float32)
    side = float(np.abs(p).max())
    n = cube.n
    swing, post, knuckle = [], [], []
    for i, (x, z) in enumerate(POSTS):
        ax, az = POSTS[(i + 1) % 4]
        bx, bz = POSTS[(i - 1) % 4]
        dx, dz = p[:, 0] - x * side, p[:, 2] - z * side
        shut = (dx * (ax - x) + dz * (az - z)) / 2
        wide = (dx * (bx - x) + dz * (bz - z)) / 2
        far = np.hypot(dx, dz)
        # A door's angle for every light, 0 shut and 1 wide open. Nothing right at the hinge.
        swing.append(np.where(far > 0.4, np.arctan2(wide, shut) / (np.pi / 2), 9).astype(np.float32))
        post.append(far < 0.24)
        # A fist: a block round the top corner, cut in four fingers by dark gaps
        tall = p[:, 1] - side
        block = (np.maximum(np.abs(dx), np.abs(dz)) < 0.56) & (tall > -0.56)
        along = np.clip((shut - wide + 0.56) / 1.12, 0, 0.999) * 4
        knuckle.append(np.where(block & (np.abs(along % 1 - 0.5) < 0.42), along.astype(int), -1))
    up = np.clip((p[:, 1] / side + 1) / 2, 0, 1)
    vents = np.zeros(n, np.float32)
    for at in (0.62, 0.70, 0.78):
        vents[np.abs(up - at) < 0.022] = 1
    vents[np.abs(up - 0.42) < 0.03] = 1  # the handle
    # The ceiling's edge, measured from the nearest corner: 0 there, 1 half way along
    roof = np.where(p[:, 1] > side - 0.24, 1 - np.minimum(np.abs(p[:, 0]), np.abs(p[:, 2])) / side, 9).astype(np.float32)
    return {"roof": roof, "quick": 0.0, "usual": 0.0, "hush": False, "alone": 0.0, "hero": Hero("voice", 260, 1000), "score": Score(), "p": p, "side": side, "up": up, "swing": swing,
            "post": post, "knuckle": knuckle, "vents": vents, "walk": Walkers(cube, 5), "grip": np.zeros(4),
            "next": 0, "arm": 0.0, "door": np.zeros(4), "bang": np.zeros(4), "turn": 0, "sun": 0.0,
            "sit": 0.0, "line": 0.0, "seat": np.zeros(5), "count": 0, "pump": 0.0, "rest": 9.0, "end": False}


def dots(p, at, size):
    """Brightness for each dot, with a hard side."""
    out = np.zeros((len(p), 5), np.float32)
    for k, a in enumerate(at):
        near = np.flatnonzero(np.abs(p[:, 1] - a[1]) < size)
        gap = np.maximum(np.abs(p[near, 0] - a[0]), np.abs(p[near, 2] - a[2]))
        out[near, k] = np.clip((size - gap) / 0.03, 0, 1)
    return out


def ring(t, side):
    """A point on the floor's edge, t in edges."""
    i = int(t) % 4
    a, b = np.array(POSTS[i]), np.array(POSTS[(i + 1) % 4])
    x, z = (a + (b - a) * (t % 1)) * side
    return np.array([x, -side, z])


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, p, side, up = s.ear, st["p"], st["side"], st["up"]
    beats = f.dt / s.span
    if f.discontinuity:
        for k in ("grip", "door", "bang", "seat"):
            st[k][:] = 0
        st["count"], st["end"], st["hush"], st["usual"] = 0, False, False, 0.0
    # Quiet is quiet for this song: well under how loud it has been, whether or not the drums go on
    st["quick"] += (f.energy - st["quick"]) * (1 - np.exp(-beats / 4))
    st["usual"] += (st["quick"] - st["usual"]) * (1 - np.exp(-beats / (12 if st["quick"] > st["usual"] else 170)))
    st["hush"] = s.opened > 48 and s.since > 32 and st["quick"] < st["usual"] * (0.85 if st["hush"] else 0.75)
    calm = (s.drive < 0.45 or st["hush"]) and s.since > 8
    st["alone"] = st["alone"] + beats if calm else 0.0
    if s.drop:  # a later drop, or the first one heard after jumping in near the end
        st["end"] = s.drops >= 2 or bool(f.track and (f.track.progress or 0) > 0.7)
    late = st["end"] and (s.storm > 0.4 or s.since < 32)   # everyone's arm is up
    burst = s.drops >= 1 and s.since < 32 and not late
    scene = s.scene % 3
    intro = s.drops == 0 and s.opened < 32
    st["sit"] += (calm - st["sit"]) * (1 - np.exp(-beats / 1.5))
    if s.drop:
        st["sit"] = 0.0
    sit = st["sit"]
    if s.drop:
        st["count"] = 0

    # Lockers. A door swings wide by itself, and the snare bangs it shut.
    door, bang = st["door"], st["bang"]
    bang *= np.exp(-beats / 0.45)
    if ear.beat:
        st["count"] += 1
    st["rest"] += beats
    slam = ear.snap and st["rest"] > 1.6  # the backbeat, not every rattle
    if slam or s.drop:
        st["rest"] = 0.0
    pairs = burst and s.since > 15  # two facing lockers at a time, the other two dark
    who = (ARM + s.scene) % 4 if s.drops and not burst and not late else ARM
    if burst:
        if s.drop or slam and s.since > 3:
            st["turn"] = (st["turn"] + 1) % 4
            door[:] = 0
            bang[:] = 1
        door += (1 - door) * (1 - np.exp(-beats / 0.55))
    elif not calm:
        if slam:
            st["turn"] = (st["turn"] + 1) % 4
            door[st["turn"]] = 0
            bang[st["turn"]] = 1
        door += (1 - door) * (1 - np.exp(-beats / 2.0)) * (bang < 0.3)
    turn = st["turn"]
    if pairs or late:
        doors = (turn, (turn + 2) % 4) if pairs or s.scene % 2 else ()
    else:
        doors = range(4) if burst else () if calm or intro else (turn, (turn + 1) % 4) if scene != 1 else (turn,)
    crossing = np.zeros(len(p), np.float32)
    for i in doors:
        gap = np.abs(st["swing"][i] - door[i])
        leaf = np.clip((0.075 - gap) / 0.012, 0, 1)
        glow = (0.45 + 0.55 * bang[i]) * (1 if burst else 0.7)
        crossing = np.maximum(crossing, leaf)
        rgb += (leaf * glow)[:, None] * (c[FIVE[i]] if late else c["slam"] if burst else c["locker"] + (c["slam"] - c["locker"]) * bang[i])
        if i != who and not late:
            rgb += (st["post"][i] * st["vents"] * (0.25 + 0.75 * bang[i]))[:, None] * c["slam"]

    # Skylight: a slanting shaft with a window bar across it, stark enough to have sides
    st["sun"] = (st["sun"] + beats / 64) % 1
    if (scene == 1 or sit > 0.05 or intro) and not burst and not late:
        q = turned(p, yaw=st["sun"] * 2 * np.pi, pitch=0.62)
        shaft = inside(box(q, 0.62, 9, 0.5)) * (np.abs(q[:, 0]) > 0.07) * (np.abs(q[:, 2]) > 0.05)
        rgb += (shaft * (0.85 * max(sit, 0.6 if not intro else 0.4)))[:, None] * c["sun"]
        both = np.flatnonzero(shaft * crossing > 0.5)
        rgb[both] = c["princess"]

    # The five. They walk with a footstep on each beat, sit in a row, and at the end dance in a line.
    step = 1 + 0.9 * np.cos(2 * np.pi * f.audio.beat)
    st["walk"].move(beats * step * np.array([0.16, 0.24, 0.12, 0.2, 0.28]))
    st["line"] = (st["line"] + beats * step * 0.5) % 4
    seat = st["seat"]
    seat *= np.exp(-beats / 1.2)
    if h.note:
        seat[st["next"] % 5] = 1
    if sit > 0.5:
        at, size, bright = [ring(2.14 + 0.18 * k, side) for k in range(5)], 0.15, 0.35 + 0.65 * seat
        up_now = int(st["alone"] / 8) % 5  # whoever is on their feet, once round the room in eight beats
        at[up_now] = ring(2.14 + 0.18 * up_now + st["alone"] % 8 / 2, side)
        bright[up_now] = 1
    elif late:
        at, size, bright = [ring(st["line"] + 0.3 * k, side) for k in range(5)], 0.27, np.ones(5)
    else:
        at, size, bright = st["walk"].at, 0.17, np.full(5, 0.0 if intro and s.opened < 8 else 0.9)
    bright = bright * (abs(2 * sit - 1) if 0.02 < sit < 0.98 else 1)
    lit = dots(p, at, size) * bright
    if late:  # and a second line across the floor from it, and one on the ceiling going the other way
        lit += dots(p, [ring(st["line"] + 2 + 0.3 * k, side) for k in range(5)], size)
        lit += dots(p, [ring(-(st["line"] + 0.3 * k) % 4, side) * (1, -1, 1) for k in range(5)], size)
    some = np.flatnonzero(lit.any(axis=1))
    lit = lit[some]
    rgb[some] = rgb[some] * (1 - lit.max(axis=1))[:, None] + lit @ np.stack([c[k] for k in FIVE])
    rgb *= s.light

    # The arm and the fist: gold, on one post, over a shadow of its own
    grip = st["grip"]
    grip *= np.exp(-beats / 1.6)
    st["pump"] *= np.exp(-beats / 0.5)
    if h.note:
        grip[st["next"] % 4] = 1
        st["next"] += 1
        st["pump"] = 1.0
    if s.drop:
        grip[:] = 1
        st["pump"] = 1.0
    # The arm reaches as high as the voice does, note by note
    goal = 1.0 if burst or late else 0.25 + h.shine * (0.15 + 0.6 * min(1.0, 1.5 * h.pitch))
    if s.togo < 1 and s.since > 19:
        goal = 0.0  # it drops for the last beat, only the fist waits
    st["arm"] += (goal - st["arm"]) * (1 - np.exp(-beats / 0.2))
    punch = late and s.since < 4
    for j in range(4) if late else (0,):
        i = (who + j) % 4
        if late:
            # Facing arms take turns, and eight bars on one arm at a time rolls round the room
            low = (st["count"] + j) % 4 != 0 if s.scene % 2 else (st["count"] + j) % 2
            reach = 1.0 if punch else 1 - 0.42 * low * (1 - np.exp(-4 * f.audio.beat))
            fist = np.maximum(grip, 0.5) * (reach > 0.93)
            power = 1.0 if punch else 0.75 + 0.25 * st["pump"]
        else:
            reach, fist, power = st["arm"], grip, 0.4 + 0.6 * h.level
            if burst:
                fist, power = np.maximum(grip, 0.45), 0.9
        arm = st["post"][i] & (up < reach * 0.8)
        if sit > 0.5 and not late:
            arm &= up > reach * 0.8 - 0.12  # in the quiet only the fingertips show
        cuff = np.clip((up - reach * 0.8 + 0.12) / 0.02, 0, 1)
        k = st["knuckle"][i]
        hand = np.where(k >= 0, fist[k], 0) * (0.8 + 0.2 * st["pump"])
        own = st["post"][i] | (k >= 0)
        rgb[own] *= 0.1
        tone = c["hot"] + (c["fist"] - c["hot"]) * cuff[:, None]
        rgb += (arm * power * s.hero_light)[:, None] * tone
        rgb += (hand * s.hero_light)[:, None] * c["fist"]
    if punch:
        # Through the roof: a whole gold ring, then it breaks in the middles and steps back to the fists
        left = 1.0 if s.since < 1 else 1 - (int((s.since - 1) * 2) + 1) / 7
        ring_on = np.flatnonzero(st["roof"] < left)
        rgb[ring_on] = c["fist"] * s.hero_light
