"""A peacock on a sun-baked Rio wall. Each vocal phrase opens a new gold eye inside
a turquoise feather, the bass bows the shafts, and the snare sends a shiver out to
the tips. The tail folds into the throat, turns across the crowd and opens wider on
the chorus. A second tail rises from the other end of the wall on the return."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "[D] Beautiful (feat. Pharrell Williams & Uncle Charlie Wilson)", "artist": "Snoop Dogg", "bpm": 101, "seconds": 298}
SWATCHES = {"jade": "#00e29b", "sea": "#007495", "iris": "#1744e2",
            "gold": "#ffbf17", "sun": "#fff2a2", "stone": "#e53f16"}


def setup(cube):
    # Distance down each branching feather, in lengths of truss. From a front
    # corner there are three primaries and six branches reaching around the frame.
    i = np.flatnonzero(cube.edges)
    p = cube.xyz[i]
    axis = np.abs(p).argmin(1)
    u = p[np.arange(i.size), axis]
    u = .5 + .5 * u / np.abs(u).max()
    fans = []
    for sx, sy in ((-1, -1), (1, 1), (1, -1), (-1, 1)):
        home = np.array([sx, sy, 1])
        far = p * home < 0
        far[np.arange(i.size), axis] = False
        order = far.sum(1)
        fwd = np.where(home[axis] < 0, u, 1 - u)
        route = order + fwd
        branch = np.where(order == 0, axis, np.argmax(far, axis=1))
        front = (p[:, 2] > .97) & (axis != 2)
        lane = np.where(axis == 1, np.abs(p[:, 0]), np.abs(p[:, 1])) > 1.15
        fans.append((route.astype(np.float32), branch, front, lane, np.sin(4 * route + branch * 1.8).astype(np.float32),
                     np.cos(4 * route + branch * 1.8).astype(np.float32)))
    j = np.flatnonzero(cube.corners)
    x, y, z = cube.xyz[j].T
    body = (x > 0).astype(int) * 2 + (y > 0)
    # Identify the blocks of terracotta and the little white feet on the front wall.
    wall = np.flatnonzero(cube.rails & (cube.xyz[:, 1] < 0))
    wx, wy, wz = cube.xyz[wall].T
    along = np.where(np.abs(wx) < 1.01, wx, wz) / 2 + .5
    return dict(score=Score(), song=Hero("voice", 305, 780), i=i, fans=fans,
                face=np.flatnonzero(front), twin=False, last=0,
                body=(j, body, z > 0, cube.diagonals[j], y > 0),
                base=(wall, along, wz > .99, np.abs(wx) > 1.01),
                age=0., kick=9., snap=9., low=0., toe=1, swing=0., angle=0.,
                pose=0, start=0, bloom=0., throat=0., focus=0, pupil=.3, target=.3, tail=0.)


def tint(rgb, where, value, colour):
    j = np.flatnonzero(value > .008)
    if j.size:
        k, v = where[j], value[j].astype(np.float32)
        for channel in range(3):
            rgb[k, channel] += v * colour[channel]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["song"]
    s = st["score"].follow(f, h)
    a, dt = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(twin=False, last=0, age=0., kick=9., snap=9., low=0., toe=1, swing=0., angle=0.,
                  pose=0, start=0, bloom=0., throat=0., focus=0, pupil=.3, target=.3, tail=0.)
    st["age"] += dt
    st["kick"] += dt
    st["snap"] += dt
    if s.drop:
        # A cue in the second verse still earns the double fan.
        past = False
        if f.track and f.track.phrase:
            for part in getattr(f.track, "phrases", ()):
                if part == f.track.phrase:
                    break
                past |= part.kind == "chorus"
        st.update(start=a.beats, pose=st["last"] ^ 1, twin=past or s.drops > 1, bloom=0.)
    n = a.beats - st["start"]
    reply, nod, act = n // 8 % 2, n // 16 % 2, n // 32 % 4
    if (a.kick and st["kick"] > .65) or s.drop:
        st["kick"] = 0.
        st["toe"] *= -1
    if a.snap and st["snap"] > .89:
        st["snap"] = 0.
    k = np.exp(-st["kick"] * 2.9)
    snap = np.exp(-st["snap"] * 2.7)
    full = min(1., max(0., (14 - s.since) / 6))
    go = max(s.drive, full)
    st["bloom"] += dt
    st["angle"] += dt * (.78 + .48 * go)
    st["low"] += (a.rumble - st["low"]) * (1 - np.exp(-dt * 6))
    st["swing"] += (st["toe"] - st["swing"]) * (1 - np.exp(-dt * 5))
    bass = st["low"] * go
    alive = min(1., 3.5 * f.energy)
    fold = min(1., max(0., (s.togo - .35) / 7))
    # The bird bows its head every four bars and changes its footing between phrases.
    pose = st["pose"] ^ (2 if act in (1, 3) else 0)
    if st["twin"] and act == 2:
        pose ^= 1
    st["last"] = pose
    if h.note:
        st["focus"] = (st["focus"] + 1) % 2
        st["target"] = .22 + 1.48 * h.pitch
    st["throat"] = 1. if h.note else st["throat"] * np.exp(-dt * 2.7)
    st["pupil"] += (st["target"] - st["pupil"]) * (1 - np.exp(-dt * 10))
    note = max(st["throat"], h.level)
    # The three primaries unfurl at slightly different rates. The second fan
    # reaches in from the other end, leaving a dark notch where they almost meet.
    i = st["i"]
    d, branch, front, lane, wave, quadrature = st["fans"][pose]
    wing = (branch == reply)
    flutter = wave * float(np.cos(st["angle"])) - quadrature * float(np.sin(st["angle"]))
    quiver = .054 * np.sin(14 * st["snap"] - 5 * d) * float(np.exp(-1.6 * st["snap"])) if st["snap"] < 2.5 else 0.
    bend = .11 * flutter * float(.38 + bass) + quiver
    pitch = .48 if act in (0, 3) else .65
    if st["twin"]:
        other = st["fans"][pose ^ 2][0]
        join = other + float(.5 + .24 * np.sin(st["angle"]))
        d = np.minimum(d, join)
        seam = np.abs(st["fans"][pose][0] - join) < .17
    distance = d + bend + np.float32(.12) * (branch == 2) + np.float32(.06 * st["swing"]) * wing
    grow = min(1., st["bloom"] / (1.15 if s.drops else 8.))
    reach = (.76 + .76 * go + .24 * s.storm + .67 * full + .18 * nod) * (.32 + .68 * grow)
    reach = float(reach * (.3 + .7 * fold)) + np.float32(.18) * wing + .11 * flutter
    far = reach - distance
    veil = np.clip(8 * far, 0., 1.) * (.64 + np.float32(.36) * front)
    if st["twin"]:
        veil[seam] = 0.
    # A quill on one chord, barbs on its neighbours, a gold rim and a dark pupil.
    cycle = distance / pitch + float(.08 * np.sin(st["angle"]))
    spot = np.abs(cycle - np.floor(cycle) - .5)
    outer = .235 + .10 * bass + .018 * full
    ink = (spot < outer - .04) & (spot > .095)
    thread = (lane == bool(nod)) & (spot > outer) & (branch == reply)
    iris = (spot < .061) & (front | (full > .4))
    spread = (.54 + .22 * bass + .2 * full) * veil
    tint(rgb, i, spread * ink * (.85 + .15 * flutter), c["jade"])
    tint(rgb, i, veil * thread * (.52 + .37 * go), c["sea"])
    tint(rgb, i, spread * iris, c["iris"])
    edge = (spot > outer - .067) & (spot < outer)
    tint(rgb, i, edge * veil * (.49 + .27 * snap + .15 * full), c["gold"])
    # A single travelling ruffle runs along every open feather on the backbeat.
    ripple = np.abs(distance - (st["snap"] * 2.42 + .08))
    tint(rgb, i, (ripple < .16) * veil * go * (.59 - .24 * ripple), c["sun"])
    # Shoes knock two hot chips out of a running bond of brickwork on the kick.
    wall, x, near, side = st["base"]
    ball = .5 + .29 * st["swing"]
    hit = np.abs(x - ball)
    if reply:
        hit = np.minimum(hit, np.abs(x + ball - 1))
    bond = (x * 4 + .5 * side + .11 * st["swing"]) % 1
    stone = (bond < .61) * (near | side) * (.28 + .23 * bass) * (1 - .55 * full)
    tint(rgb, wall, stone, c["stone"])
    tint(rgb, wall, (hit < .10 + .28 * k) * go * (near | side) * (.24 + .54 * k), c["gold"])
    # A copper spur hits with the toes. The crown answers on the high hats.
    j, body, near, cross, top = st["body"]
    bird = near & (body == (0, 3, 2, 1)[pose])
    foot = near & ~top & ((body > 1) == (st["toe"] > 0))
    rgb[j[foot & ~bird]] += c["stone"] * (.24 + .8 * k) * go
    rgb[j[bird & ~cross]] += c["sea"] * (.82 + .45 * bass)
    rgb[j[bird & cross]] += c["gold"] * (.48 + .47 * a.air)
    rgb *= alive * s.light * (.47 + .53 * fold) * (.84 + .12 * full) * (1 - .18 * note)

    # The voice dilates one big eye at a time. Mirror the call above the wall at the drop.
    face = st["face"]
    face_leds = i[face]
    hero = (branch[face] == st["focus"]) | (full > .5)
    centre = min(st["pupil"], .53 + .94 * fold)
    delta = np.abs(st["fans"][pose][0][face] - centre - .06 * flutter[face])
    radius = .15 + .105 * note
    mark = hero & (delta < radius + .054)
    rgb[face_leds[mark]] *= .04
    breath = (.5 + .5 * note) * s.hero_light * alive
    tint(rgb, face_leds, mark * (delta < .062) * breath, c["iris"])
    tint(rgb, face_leds, mark * (delta > .11) * (delta < radius) * breath, c["gold"])
    tint(rgb, face_leds, mark * (delta > radius) * breath, c["sun"])
    rgb[j[bird & cross]] += c["jade"] * note * alive * s.hero_light
