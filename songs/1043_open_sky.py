"""A room without a roof. Each syllable tosses a buttercup higher, the kick
works the springboards and handclaps smack out across the floor. When the
chorus breaks the balls fly right out and blue daylight pours down the posts.
Later choruses skip between the two feet, then split into showers of skipping suns."""
import numpy as np
from cube_dance.songkit import Place, Score, Hero

API = 1
SONG = {"title": 'Happy - From "Despicable Me 2"', "artist": "Pharrell Williams", "bpm": 160.03, "seconds": 232}
SWATCHES = {"butter": "#ffcb03", "sky": "#00acff", "white": "#fffed6",
            "peel": "#ff5903", "pool": "#007bba"}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    # Leave the lid and its corners entirely out of the drawing.
    posts = np.flatnonzero(cube.posts)
    floor = np.flatnonzero((cube.rails & (y < 0)) | (cube.corners & (y < 0)))
    # 0 and 1 at the crowd, 2 and 3 behind.
    leg = (x[posts] > 0).astype(int) + 2 * (z[posts] < 0)
    horiz = (abs(z[floor]) > .75)
    centre = np.where(horiz, abs(x[floor]), abs(z[floor])) / .77
    return dict(score=Score(), voice=Hero("voice", 295, 825), posts=posts,
                leg=leg, y=.5 + y[posts] / 1.54, front=leg < 2,
                floor=floor, fp=centre, face=z[floor] > .75,
                corner=cube.corners[floor], laces=cube.diagonals[floor],
                foot=(x[floor] > 0).astype(int) + 2 * (z[floor] < 0),
                balls=[], kick=9., clap=9., turn=0, steps=0, clock=0.,
                splat=np.zeros(4), bass=0., left=0, skip=0)


def paint(rgb, idx, light, colour):
    for k in range(3):
        rgb[idx, k] += colour[k] * light


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["voice"]
    s = st["score"].follow(f, h)
    dt, e = f.dt / s.span, s.ear
    if f.discontinuity:
        st.update(balls=[], kick=9., clap=9., turn=0, steps=0, clock=0.,
                  splat=np.zeros(4), bass=0., left=0, skip=0)
    if e.beat:
        st["steps"] += 1
    if s.drop:
        st.update(steps=0, clock=0., balls=[], turn=0)
    st["clock"] += dt
    for key, hit in (("kick", e.kick), ("clap", e.snap)):
        st[key] = 0. if hit else st[key] + dt
    if e.kick:
        st["left"] ^= 1
    st["bass"] += (e.rumble - st["bass"]) * min(1., 7 * dt)
    st["splat"] *= np.exp(-dt * 3.8)
    st["skip"] += dt
    block = st["steps"] // 8
    reverse = block % 2
    act = (block // 4 + s.drops) % 3
    flood = min(1., max(0., (12 - s.since) / 4))
    live = min(1., 3 * f.energy)
    drive = max(s.drive, flood)
    build = min(1., .28 + max(0., s.togo) * .09)
    gain = live * build * (.51 + .38 * drive + .23 * flood)
    y, leg, front = st["y"], st["leg"], st["front"]
    foot, x, face = st["foot"], st["fp"], st["face"]
    corner, laces = st["corner"], st["laces"]

    # Bass squeezes a blue trampoline in from the ends. A kick buckles it
    # down the middle and up one pair of legs. Claps spread the other way.
    bass = st["bass"]
    active = (foot % 2 == st["left"]) | (foot < 2)
    pad = (x > .90 - .60 * bass) & (~corner | (~laces & active & ((foot < 2) | (flood > .5))))
    paint(rgb, st["floor"], pad * (.25 + .48 * bass) * gain * (.3 + .7 * drive), c["pool"])
    k = st["kick"]
    spring = np.clip((.29 - abs(x - 1.9 * k)) * 10, 0, 1)
    paint(rgb, st["floor"], spring * (~corner | laces) * gain, c["peel"])
    boot = (leg % 2 == st["left"]) | (drive > .7) & front
    rise = .08 + .37 * np.exp(-k * 3.1)
    paint(rgb, st["posts"], boot * (y < rise) * (.32 + .60 * e.thump) * gain, c["peel"])
    clap = st["clap"]
    ring = np.clip((.28 - abs(x - (1. - 2.25 * clap if reverse else 2.25 * clap))) * 12, 0, 1)
    hit = np.maximum(ring * ~corner, e.crack * laces)
    paint(rgb, st["floor"], hit * gain * (.27 + .53 * face), c["white"])

    # Every landing has a footprint. Syllables give the balls their launch
    # speed and their peak. On the chorus pickup all four leave the room.
    if s.drop:
        st["balls"] = [[j, 0., 1.6, 1.45] for j in range(4)]
    if (s.since > .60 and h.note) or (e.beat and st["skip"] > 1.4 and drive > .5):
        st["skip"] = 0.
        n = st["turn"]
        st["turn"] += 1
        hand = ((n % 2) if act != 2 else (0, 0, 1, 1)[n % 4]) ^ reverse
        height = .31 + .36 * h.pitch + .095 * (n % 4) + .08 * s.storm
        length = 1.25 + .60 * height
        st["balls"].append([hand, 0., length, height])
        if (block // 2) % 2 or s.storm > .65:
            st["balls"].append([3 - hand, -.18, length, height * .76])
        if act == 1 and n % 3 == 2:
            st["balls"].append([1-hand, 0., length, height * .86])
        st["balls"] = st["balls"][-10:]
    sun = np.zeros_like(y)
    trail = np.zeros_like(y)
    for ball in st["balls"]:
        j, age, length, height = ball
        ball[1] += dt
        if age < 0:
            continue
        if age + dt >= length:
            st["splat"][j] = 1.
        p = age / length
        pos = 4 * height * p * (1 - p)
        gap = y - pos
        size = (.111 if j < 2 else .074) + .025 * abs(2 * p - 1)
        np.maximum(sun, np.clip((size - abs(gap)) * 38, 0, 1) * (leg == j), out=sun)
        past = gap * (-1 if p < .5 else 1)
        np.maximum(trail, (leg == j) * (past > size) * np.clip(1.32 - 5.7 * past, 0, 1), out=trail)
    st["balls"] = [b for b in st["balls"] if b[1] < b[2]]
    paint(rgb, st["floor"], st["splat"][foot] * corner * gain * (.24 + .44 * face), c["butter"])
    # Sun shafts fall in unison the first time, in alternating pairs later.
    # When the beat thins, a single floating mote takes over on each side.
    if s.drops and s.storm > .52:
        offset = (leg // 2) * .26 + (leg % 2) * (.0, .0, .5, .25)[s.drops % 4]
        fall = (st["clock"] * (.5 if act else .75) + offset) % 1.
        depth = y - 1.12 + 1.6 * fall
        beam = np.clip((.15 + depth) * 10, 0, 1) * np.clip((.38 + flood * .29 - depth) * 6, 0, 1)
        paint(rgb, st["posts"], beam * gain * s.storm * (1 - sun) * (.61 + .39 * front), c["sky"])
    if drive < .6:
        mote = .56 + .27 * np.sin(st["clock"] * np.pi / 4 + leg * np.pi)
        paint(rgb, st["posts"], (abs(y - mote) < .095) * front * gain, c["butter"])
    rgb *= s.light
    strength = live * s.hero_light * (.55 + .45 * build) * (.68 + .32 * front)
    paint(rgb, st["posts"], trail * strength, c["peel"])
    paint(rgb, st["posts"], sun * strength * (.88 + .24 * h.level), c["butter"])
