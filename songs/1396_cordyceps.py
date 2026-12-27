"""Bodysnatchers. Rust ants marching on the floor, except for one that the guitar
yanks up a front leg, sometimes backwards. It clamps on and turns to ash in the break.
A bent ivory fruiting body erupts along the lintel, purple at the tip. The snare
sheds spores and from the second outbreak the ants on the other side have it too.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Bodysnatchers", "artist": "Radiohead", "bpm": 167.27, "seconds": 241}
SWATCHES = {"rust": "#ea2905", "jaw": "#ffab37", "ash": "#9ca3ac",
            "marrow": "#fff5bf", "club": "#a216ff", "dust": "#d597ff"}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    ground = np.flatnonzero((y < 0) & ~g.post & (z > -.58))
    legs = np.flatnonzero((g.post | g.corner) & ((z > 0) | (g.post & (abs(x) > .89))))
    roof = np.flatnonzero((y > 0) & ~g.post & (z > -.38))
    # Two paths out of a host, across the lintel or bent back along the side rail.
    horns = []
    for sign in (-1, 1):
        a, b = 1 - sign*x[roof], 1 - z[roof]
        horns.append((np.minimum(a + .42*b, b + .48*a + .17),
                      b < .31, y[roof] > .89, g.corner[roof]))
    return dict(score=Score(), hero=Hero("lead", 340, 988), horn=horns, roof=roof,
                ground=ground, road=g.around[ground]*12, low=g.corner[ground],
                front=z[ground] > .55, legs=legs, up=g.up[legs],
                home=z[legs] > 0, left=x[legs] < 0, grain=g.grain[legs],
                lace=cube.diagonals[legs], shift=0., time=0., spore=0., step=0,
                toe=.13, head=.13, kick=5., snap=5., bass=0., count=0)


def ink(rgb, ids, colour, a):
    for k in range(3):
        rgb[ids, k] += a * colour[k]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        st.update(kick=5., snap=5., bass=0., step=0, toe=.13, head=.13, count=0, spore=0.)
    if s.drop:
        st.update(count=e.beats, toe=.92, head=.92, step=0)
    n = e.beats - st["count"]
    answering, reverse = (n//8)%2, (n//16)%2
    stage = s.scene % 3
    live = min(1., 3.4*f.energy)
    drive = max(s.drive, .68*e.drive)
    if s.since < 9:
        drive = max(drive, .92)
    st["time"] += dt
    st["kick"] = 0. if e.kick else st["kick"] + dt
    st["snap"] = 0. if e.snap else st["snap"] + dt
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-dt/.18))
    bass = min(1., st["bass"])
    kick, snap = st["kick"], st["snap"]
    held = s.togo < 5 or s.calm > 5
    infected = min(1., s.storm*1.28) if s.drops else 0.
    side = (s.drops + stage) % 2 == 0

    # The guitar catches the insect by its joints. High notes pull harder.
    if h.note:
        st["step"] += 1
        twitch = (-.105 if st["step"] % 4 == 3 else .09 + .18*h.pitch)
        st["toe"] = .12 if st["toe"] >= .91 else min(.93, max(.11, st["toe"] + twitch))
    if held:
        st["toe"] = .92
    st["head"] += (st["toe"] - st["head"])*(1-np.exp(-dt/.068))
    jerk = np.exp(-h.since/(.28*s.span))
    st["shift"] += dt*(.14 + drive*(.18 + 1.52*np.exp(-kick/.21)))*(1-2*reverse)
    road = st["road"] - st["shift"]
    # A buckled line as the disease reaches the ground.
    road += infected*(.1 + .18*jerk)*np.sin(road*1.57 + st["step"])
    d = road % 1
    bodies = ((d < .20) | ((d > .34) & (d < .43)) | ((d > .52) & (d < .63)))
    floor = (.37 + .36*drive + .24*bass)*(.52+.48*st["front"])
    ink(rgb, st["ground"], c["rust"], bodies*floor)
    ink(rgb, st["ground"], c["jaw"], ((d > .54) & (d < .63))*floor*(.35+.65*e.thump))
    ink(rgb, st["ground"], c["club"], (d < .20)*infected*(.4+.48*answering))

    # Feet stamp out of the bottom corners. The bass distends the abdomen.
    i, u, near, left = st["legs"], st["up"], st["home"], st["left"]
    main = left == side
    weight = (.31+.69*near)*drive
    abdomen = (u < .065+.18*bass)*~st["lace"]
    ink(rgb, i, c["rust"], abdomen*weight*(.28+.6*bass))
    heel = .055 + (.58 if answering else .39)*min(1., kick*1.9)
    stamp = np.clip(1.4-9*np.abs(u-heel), 0, 1)*max(0., 1-kick)
    ink(rgb, i, c["jaw"], stamp*weight*(.45+.55*(main == bool(e.beats%2))))

    # Paired jaws scissor shut on the snare, leaving broken shards in the lacing.
    bite = np.abs(u-(.68 if reverse else .56))
    teeth = np.clip(1.5-16*np.abs(bite-max(.035,.39-.64*snap)), 0, 1)
    ink(rgb, i, c["dust"], teeth*weight*max(0., 1.-snap)*(.49+.51*~main))
    st["spore"] += dt*(.24 + .51*e.crack + .27*e.air)
    if infected > .03:
        gap = (u*3 + st["spore"] + .18*st["grain"] + .4*left) % 1
        snow = (gap < .28)*(.08+.85*(st["grain"] > .66))
        ink(rgb, i, c["dust"], snow*infected*(.31+.69*near))
    # First one crooked horn, then an opposed pair. The club crawls on each new note.
    for j, (length, facing, outer, joint) in enumerate(st["horn"]):
        first = j == int(not side)
        power = 1. if first else (.82 if s.drops >= 2 else .48*answering)
        if power <= 0:
            continue
        root = (length < .35) & joint
        ink(rgb, st["roof"], c["ash"] if held else c["rust"], root*power*(.42+.35*h.level))
        if infected < .03:
            continue
        size = (1.02 if first and s.drops < 2 else .59) + .24*h.pitch + .14*jerk
        end = .25 + size*min(1., .22+.52*s.since)
        bend = outer == (length < end*.49)
        stem = (length < end-.32) & bend
        cap = np.abs(length-end) < .17+.12*bass+.06*e.crack
        show = infected*power*(.34+.66*facing)
        ink(rgb, st["roof"], c["marrow"], stem*show*.68)
        ink(rgb, st["roof"], c["club"], cap*show*1.25)
        ink(rgb, st["roof"], c["dust"], (np.abs(length-end)<.07)*show*(.34+.57*jerk))
    squeeze = .34+.66*min(1., max(0., s.togo/8))
    rgb *= live*s.light*squeeze*(1.-.18*jerk)*(1.24 if s.since<9 else .91)

    # The stolen body stays sharply outlined in front of the colony.
    pos = st["head"]
    offset = u-pos
    if s.drops >= 2 or stage == 2:
        offset = np.where(main, offset, u-(1.-pos))
    else:
        offset = np.where(main, offset, u-pos+.21)
    shell = ((abs(offset)<.064) | (abs(offset+.18)<.046) | (abs(offset+.29)<.028))
    cast = (.08+.92*near)*np.where(main,1.,.05+.48*drive)*live*s.hero_light
    ink(rgb, i, c["ash"] if held else c["jaw"], shell*cast*(.59+.35*h.level))
    ink(rgb, i, c["marrow"], (abs(offset)<.065)*cast*(.27+.95*jerk))
