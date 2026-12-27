"""Sendai's festival arcade. A high note parts two paper knots on the lintel, leaving a
child-sized gap. Pleated streamers hang from bamboo, one beat out of step, and a pair
of footsteps sends the hems flying. At the first drop a gust folds the tails up along
the roof. The returning gust catches the floor as well, lifting a second set upside down."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Sendai Song", "artist": "Logistics", "bpm": 175.0, "seconds": 293}
SWATCHES = {"salmon": "#ff4636", "wisteria": "#9042ff", "leaf": "#98ed52",
            "paper": "#fff6c6", "rose": "#ff86a1"}


def setup(cube):
    p = Place(cube)
    x, y, z = cube.xyz01.T
    # Each strip takes its own time to settle after the gust.
    posts = np.flatnonzero(p.post)
    side = np.flatnonzero(cube.rails & (abs(p.z) < abs(p.x)))
    cross = np.flatnonzero(cube.rails & (abs(p.z) >= abs(p.x)))
    order = (2*(z < .5) + (x > .5)).astype(np.float32)
    return dict(score=Score(), hero=Hero("lead", 330, 745),
                post=(posts, 1-y[posts], order[posts], p.lane[posts].astype(np.float32)),
                aisle=(side, 1-z[side], x[side] > .5, y[side] > .5),
                cross=(cross, 2*abs(x[cross]-.5), z[cross] > .5, y[cross] > .5),
                ties=np.flatnonzero(cube.diagonals & (y > .5)),
                feet=np.flatnonzero(cube.diagonals & (y < .5)),
                clock=0., step=0, foot=9., flick=9., breath=9., note=.35, gap=.35)


def ink(rgb, ids, colour, power):
    use = np.flatnonzero(power > .008)
    if use.size:
        ix = ids[use]
        strength = power[use]
        for k in range(3):
            rgb[ix, k] += strength * colour[k]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(clock=0., step=0, foot=9., flick=9., breath=9.)
    if s.drop:
        st["clock"] = 0.
    st["clock"] += dt
    t = st["clock"]
    section = int(t // 8)
    second = s.drops >= 2
    wind = max(0., min(1., (12-s.since)/4))
    go = max(wind, s.drive)
    strong = s.storm > .65 or wind > .1
    if not strong:
        go *= .68
    live = min(1., f.energy*3.5)
    if e.kick:
        st["step"] ^= 1
    st["foot"] = 0. if e.kick else st["foot"]+dt
    st["flick"] = 0. if e.snap else st["flick"]+dt
    st["breath"] += dt
    if h.note:
        st["note"] = .12 + .59*h.pitch
        st["breath"] = 0.
    age = st["breath"]
    if age < .16 and h.on:
        st["note"] = .12 + .59*h.pitch
    target = st["note"] + .21*h.level if h.on else .14 + .17*np.sin(t*.39)**2
    st["gap"] += (target - st["gap"])*(1-np.exp(-dt/(.065 if h.on else .67)))
    gap = st["gap"]
    foot, flick = st["foot"], st["flick"]
    thud = max(0., 1-foot/.95)
    snap = max(0., 1-flick/.72)
    pale, coral, purple = c["paper"], c["salmon"], c["wisteria"]
    if (section//4 + second) % 2:
        coral, purple = purple, coral

    # Pleats. Their lower edges separate as the little figure steps through.
    ids, down, rank, lane = st["post"]
    near = rank < 2
    wave = np.sin(.7854*(t-rank) + 1.7*lane - 5*down)
    lift = np.clip((7 + 2*rank + 4*lane - s.since)/4, 0, 1)
    if second:
        down = np.where(rank == 1, 1-down, down)
    height = (.61 + .17*go + .13*wave + .13*e.rumble - .22*gap*(rank == st["step"])
              - .4*lift - .16*thud*go*(rank == st["step"]))
    fold = (down*3.8 + .13*wave + .28*lane + .26*go*t % 1) % 1
    width = (.31 + .12*go + .045*e.rumble)
    visible = (down < height) & (fold < width) & (near | (strong & (rank == 2 + section%2)))
    visible &= (lane < .65) | near
    face = np.where(near, 1., .54) * (.46+.32*go+.19*wave) * (1-.34*h.level)
    pink = (rank == (section % 2)) | (rank == (3-section % 2))
    ink(rgb, ids, coral, face*visible*pink)
    ink(rgb, ids, purple, face*visible*~pink)
    # The bass pulls green fringes down past the pleats. The snare crimps a
    # bright travelling crease right through all four streamers.
    hem = np.abs(down-height-.045)
    ink(rgb, ids, c["leaf"], (hem < .024+.054*e.rumble)*(near | strong)*(.42+.55*e.rumble))
    if snap and go > .12:
        crease = abs(down - (.10+flick*1.25 if section//2%2 else .92-flick*1.25))
        ink(rgb, ids, pale, (crease < .081)*(near | strong)*snap*go)
    if snap > .18 or wind:
        rgb[st["ties"]] += c["leaf"]*(.43*wind+.7*snap*go)

    # Up the sides of the arcade. Kicks exchange feet, each print splitting
    # in two at the roof and running back in narrow concertina folds.
    ids, depth, right, roof = st["aisle"]
    active = right == st["step"]
    hit = abs(depth - (.12+.96*min(foot,1.2)))
    ink(rgb, ids, coral, (~roof & active & (hit < .19)) * (.42+.58*active) * thud*go)
    rgb[st["feet"]] += coral*(go*(.83*thud))
    invert = second & right
    overhead = roof != invert
    flutter = np.sin(13*depth - t*2 + 2*right)
    reach = .18+.22*go+.13*flutter+.52*wind+.28*go*snap
    cut = ((flutter > .1) & (strong | active)) | (wind > .5)
    ink(rgb, ids, purple, overhead*cut*(depth < reach)*(.44+.33*go+.28*wind))
    ink(rgb, ids, c["rose"], overhead*(abs(depth-reach)<.048)*strong*(.38+.55*go))
    if second or section%4 == 3:
        ink(rgb, ids, c["leaf"], (~overhead & (abs(depth-.68+.36*e.rumble)<.11))*go*.7)

    # Mirrored paper fans across the entrance. A gust flattens both across
    # the lintel. Their centres are left open for the tune.
    ids, out, front, top = st["cross"]
    spread = .09 + .22*go*e.rumble + .24*thud*go + .31*wind
    ink(rgb, ids, coral, (~top & ((out < spread) & (front | (wind > .2))))*(.38+.46*go)*np.where(front,1.,.54))
    ink(rgb, ids, purple, (top & ((out > gap+.22) & (out < gap+.43+.32*wind) & (front | strong)))*(.36+.38*go+.2*wind)*np.where(front,1.,.46))
    ink(rgb, ids, c["leaf"], (~top & (front & (abs(out-spread)<.053)))*(.32+.58*go))
    rgb *= live*s.light*(1-.35*min(1.,max(0.,(8-s.togo)/6)))
    # The highest notes spread the pair widest. An after-fold doubles the
    # lead below on alternate eight-beat answers.
    d = abs(out-gap)
    flare = max(h.level, max(0., 1-2*age))
    shine = (.45+.8*flare)*live*s.hero_light
    ink(rgb, ids, pale, (front & top & (d<.08+.08*flare))*shine)
    if section%2 or second:
        ink(rgb, ids, c["rose"], (front & ~top & (abs(out-1+gap)<.10))*shine*.92)
