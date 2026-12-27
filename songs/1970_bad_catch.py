"""Disarray. Three bright balls trade hands across the front arch. The lead throws
a fourth too low and the hands begin missing catches. The drop scatters the lot,
bouncing independently down the sides until the bass gathers them up in pairs.
In the second shower half the throws go right underneath the juggler."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Disarray", "artist": "Bad Computer", "bpm": 128, "seconds": 247}
SWATCHES = {"cyan": "#00deff", "white": "#ebfbff", "violet": "#8c20ff",
            "shadow": "#3212be", "blue": "#0062ff"}
BALL = ("cyan", "white", "violet", "blue", "violet", "cyan", "white")


def track(mask, d):
    indices = np.flatnonzero(mask)
    indices = indices[np.argsort(d[indices])]
    return indices, d[indices]


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32) / 1.3
    front = z > .75
    arch = front & (cube.posts | (y > 0) | cube.corners)
    # Project the arc onto three beams, each two units long. The angular
    # corners of the path round out across the lacing of the physical joints.
    over = np.where((y > .75) & ~cube.corners, x, np.sign(x)*(np.abs(x) + 1 - y))
    under = np.where((y < -.75) & ~cube.corners, x, np.sign(x)*(np.abs(x) + 1 + y))
    low = front & (cube.posts | (y < 0) | cube.corners)
    sides = np.flatnonzero((np.abs(z) <= .75) & cube.rails)
    floor = np.flatnonzero(front & ((y < -.75) | (cube.posts & (y < -.1))))
    rear = np.flatnonzero(cube.posts & (z < 0))
    # Lookup for a throw with constant gravity. The vertical projection
    # changes fastest at the hand. The middle third crosses the top rail.
    t = np.linspace(-1., 1., 513)
    arc = 1.65*t + 1.35*t**3
    return dict(score=Score(), hero=Hero("lead", 350, 910),
                paths=[track(arch, over), track(low, under)], arc=arc,
                sides=sides, depth=.77-z[sides], high=y[sides] > 0, right=x[sides] > 0,
                floor=floor, palm=np.abs(over[floor]-np.sign(x[floor])*2.76),
                centre=np.abs(x[floor]), toes=cube.diagonals[floor],
                rear=rear, ry=y[rear], rx=np.sign(x[rear]), kick=9., clap=9.,
                toss=0., pitch=.5, notes=0, right_hand=True, throw=9., fall=0.)


def ball(rgb, path, where, speed, radius, colour, light):
    """A solid head with a smaller bead left in its wake."""
    indices, d = path
    tail = where - speed * (radius * 1.5 + .19)
    lo, hi = np.searchsorted(d, (min(where, tail) - radius, max(where, tail) + radius))
    if hi <= lo:
        return
    q = d[lo:hi]
    head = np.clip((radius - np.abs(q - where))*20, 0, 1)
    bead = np.clip((radius * .44 - np.abs(q - tail))*25, 0, 1)
    ink = np.maximum(head, bead * .42) * light
    rows = indices[lo:hi]
    for k in range(3):
        rgb[rows, k] += colour[k] * ink


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    e, db = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(kick=9., clap=9., toss=0., pitch=.5, notes=0,
                  right_hand=True, throw=9., fall=0.)
    st["kick"] = 0. if e.kick or s.drop else st["kick"] + db
    st["clap"] = 0. if e.snap else st["clap"] + db
    if e.snap:
        st["right_hand"] = not st["right_hand"]
    st["throw"] += db
    if h.note:
        st["pitch"] = h.pitch
        st["notes"] += 1
        st["throw"] = 0.
    k, snap = st["kick"], st["clap"]
    act, pair, mirror = s.scene % 4, e.beats // 8 % 2, e.beats // 16 % 2
    impact = np.clip((12. - s.since)/4., 0, 1)
    drive = max(impact, s.drive)
    second = s.drops >= 2
    alive = .35 + .65*min(1., f.energy * 4)
    light = s.light * alive * (.23 + .77 * np.clip(s.togo / 9, 0, 1))
    st["toss"] += db * (.73 + .27*drive)
    ready = .36 + .64 * min(1., s.opened/32) if not s.drops else 1.
    if s.drop:
        st["fall"] = 0.
    st["fall"] += db
    # A compact pair of hands. The bass opens the palms and the kick
    # pushes the heels together, then sends a recoil along the bottom sides.
    grip = np.clip((.18 + .46*e.rumble - st["palm"])*11, 0, 1)
    grip *= (.31 + .37*drive + .22*e.rumble) * ready
    heel = np.clip((.4 - np.abs(st["centre"] - .95 + 1.41*k))*8, 0, 1)
    heel *= ready * ((st["palm"] < .42) | (st["centre"] < .76))
    for ch in range(3):
        rgb[st["floor"], ch] += light * (grip * c["shadow"][ch] +
            (.24 + .6*drive) * heel * c["cyan"][ch] + .42 * st["toes"] * e.air * c["white"][ch])
    # Snare ricochets into the distance on the upper rails. The kick
    # answers on the lower rails, the two crossing on the next eight.
    z = st["depth"]
    top = st["high"] ^ bool(pair)
    hit = np.abs(z - (1.54 if mirror else 0) - (-1 if mirror else 1) * snap * 2.22)
    knock = np.abs(z - 1.68*k)
    shove = np.clip((.43 - knock)*8, 0, 1) * ~top
    flick = np.clip((.54 - hit)*7, 0, 1) * top
    flick *= (st["right"] == st["right_hand"]) | (s.storm > .58)
    for ch in range(3):
        rgb[st["sides"], ch] += light * drive * (shove * c["violet"][ch] +
            flick * (.48 + .38*e.air) * c["white"][ch])

    # In order, the three balls land one beat apart. A fourth throw
    # from the wrong hand drags one of them off its perfect parabola.
    paths = st["paths"]
    limp = np.clip((s.opened-16)/32, 0, 1) * (.35 + .65*h.held)
    scatter = max(impact, (1 - np.clip((s.since % 32 - 12)/16, 0, 1))*s.storm) if s.drops else 0.
    turn = -1 if mirror else 1
    for j in range(3):
        phase = st["toss"] + j*2.
        if j == 1:
            phase += limp * .43*np.sin(2.15*phase)
        sign = (1 if phase % 6 < 3 else -1) * turn
        q = st["arc"][int(phase % 3 * 512 / 3)] * sign
        if scatter > .01:
            free = ((st["fall"] * (1.93 + j*.72) + j*4.1) % 12)
            loose = (3 - abs(6 - free)) * turn
            blend = np.clip(3*scatter - j*.6, 0, 1)
            q += (loose - q)*blend
            if blend > .55:
                sign = turn * (1 if free < 6 else -1)
        route = int((second and j == 1) or (act == 2 and pair and j == 2))
        size = .20 + .085 * drive + .045*impact
        ball(rgb, paths[route], q, sign, size, c[BALL[j]], light*(.82 + .29*impact))
    # Escaped balls. First they ricochet down every side. A hand closes
    # on one each time the remaining shower thins out.
    for j in range(4):
        strength = np.clip(scatter*5 - j, 0, 1)
        if strength < .03:
            continue
        if second:
            # Split in pairs across the roof and floor, then lose sync.
            lag = max(0., st["fall"] - 6.) * .27 * (j%2)
            phase = (st["fall"] * (2.68 + .64*(j//2)) + 3*(j//2) + 6*(j%2) + lag) % 12
        else:
            phase = (st["fall"] * (2.32 + .58*j) + 2.54*j + .67) % 12
        at = 3 - abs(6 - phase)
        ball(rgb, paths[(j+second)%2], at, 1 if phase < 6 else -1,
             .19 + .105*strength, c[BALL[j+3]], light * strength)
    if scatter > .05:
        height = 1 - 2*((st["fall"] * .84 + st["rx"] * .23) % 1)**2
        bounce = np.clip((.37 - np.abs(st["ry"] - height))*9, 0, 1)
        rgb[st["rear"]] += (bounce * light * scatter * .62)[:, None] * c["blue"]

    # The lead interrupts the cascade. Pitch sets the starting height and
    # each note launches from the opposite hand, even during the catch.
    age = st["throw"]
    if age < 2.:
        direction = (-1 if st["notes"] % 2 else 1) * turn
        place = direction * (2.7 - 2.14*st["pitch"] - age * (1.21 + .9*drive))
        force = min(1., max(0., 1.4 - age)) * s.hero_light * alive
        ball(rgb, paths[int(bool(pair) and act == 3)], place, -direction,
             .26 + .13*h.level, c["white"], 1.23*force)
