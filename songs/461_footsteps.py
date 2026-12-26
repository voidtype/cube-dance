"""Eyes On Me as Grandmother's Footsteps. An amber eye opens in a front post,
its black pupil jumping to each call. A crowd of little cobalt feet stops dead
in its gaze. The drop runs the eye over in blue, then the eye reopens on the
opposite post. Later both eyes are caught out by a pincer movement."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Ebm Eyes On Me  ROVA  RLL/JU", "artist": "Rova (NZ)", "bpm": 176.0, "seconds": 223}
SWATCHES = {"amber": "#ff7800", "iris": "#ffdc46", "feet": "#1041ff",
            "spark": "#65baff", "shade": "#2103c8"}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    front = z > .74
    crossbar = cube.rails & front
    base = np.flatnonzero((y < -.74) & (z > -.7) & ~cube.posts)
    paths = []
    for sign in (1, -1):
        # Distances along each branch to the watcher. The two rows of feet
        # come from the far post, with stragglers joining from the wings.
        eye = np.flatnonzero((x*sign > .74) & front & (cube.posts | cube.corners))
        rail = np.flatnonzero(crossbar | (cube.corners & front))
        wings = np.flatnonzero((z > -.75) | cube.posts)
        dx = .89 - sign*x
        depth = .89 - z
        along = np.where(cube.posts, np.where((dx < .3) & front, np.abs(y),
                         1.74 - np.abs(y) + dx + depth), .87 + dx + depth)
        along = np.where(cube.corners, .87 + dx + depth, along)
        paths.append((eye, y[eye], rail, dx[rail], y[rail] > 0,
                      wings, along[wings], front[wings], y[wings] > 0))
    return dict(score=Score(), voice=Hero("voice", 283, 535), paths=paths, base=base,
                toe=x[base], run=0., age=0., stop=0., gaze=0., pitch=0.,
                kick=10., snap=10., turn=0, calls=0, last=-1)


def ink(rgb, idx, colour, level):
    on = np.flatnonzero(level > .015)
    k, v = idx[on], level[on].astype(np.float32)
    for j in range(3):
        rgb[k, j] += colour[j] * v


def render(f, rgb):
    d, c = f.state, f.colour
    h = d["voice"]
    s = d["score"].follow(f, h)
    e, db = s.ear, f.dt/s.span
    if f.discontinuity:
        d.update(run=0., age=0., stop=0., gaze=0., pitch=0., kick=10., snap=10.,
                 turn=0, calls=0, last=-1)
    if s.drop:
        d.update(age=0., stop=0., run=0., last=0)
    d["age"] += db
    d["kick"] = 0. if e.kick else d["kick"] + db
    d["snap"] = 0. if e.snap else d["snap"] + db
    t = d["age"]
    block = int(t//8)
    if block != d["last"]:
        d["turn"] ^= 1
        d["last"] = block
    if h.note:
        d["calls"] += 1
        d["pitch"] = 1.07*(h.pitch-.5)
    watch = (h.note and d["calls"] % 3 != 0) or (e.snap and d["stop"] < -.7)
    d["stop"] = (.5 if s.drive > .55 else 1.28) if watch else d["stop"]-db
    rush = min(1., max(0., (10-s.since)*.5))
    blind = max(0., min(1., (s.since-.55)*1.6, (7.-s.since)*.67))
    caught = d["stop"] > 0 and not rush
    d["gaze"] += (float(caught) - d["gaze"])*(1-np.exp(-db/.12))
    stare = d["gaze"]
    drive = max(s.drive, rush)
    bass = min(1., e.rumble*1.23)
    live = min(1., f.energy*3.4)
    windup = .23 + .77*min(1., max(0., s.togo/9))
    if not caught:
        d["run"] += db*(.115 + drive*(.19 + .34*e.thump + .16*bass) + .64*rush)
    # A kick stamps two big heels across the floor. In the reply they
    # close on the centre instead, leaving the approaching blue file visible.
    heel = min(1., 1.23*d["kick"])
    if block//2 % 2:
        heel = 1.-heel
    gap = np.abs(np.abs(d["toe"])-heel)
    ink(rgb, d["base"], c["feet"], (gap < .225)*drive*(.17 + .88*e.thump))
    ink(rgb, d["base"], c["spark"], (gap < .106)*drive*e.thump*.73)
    # The blue procession halts as one. Under the bass each little point
    # casts a much longer shadow. A rush eats the post from both ends.
    eye, y, rail, dx, top, wings, route, face, upper = d["paths"][d["turn"]]
    stride = (.68, .84, .58, .96)[s.scene % 4]
    lane = route + d["run"] + upper*(.5*stride if block%2 else .12)
    step = lane/stride
    frac = (step - np.floor(step))
    thick = .074 + .039*drive + .052*rush
    toes = np.abs(frac-.19) < thick
    shadow = (frac > .19 + thick) & (frac < .265 + drive*(.11+.15*bass))
    visible = (route > .91 - .93*blind) & (face | ((drive > .5) & (upper | bool(block % 2) | bool(rush))))
    scale = np.where(face, 1., .39) * visible
    ink(rgb, wings, c["feet"], toes * scale * (.71+.38*drive+.35*rush))
    ink(rgb, wings, c["shade"], shadow * scale * face * (.24+.64*bass))
    ink(rgb, wings, c["spark"], (np.abs(frac-.16) < .039)*face*visible*(.44+.52*rush))
    # The rush forms a solid blue bite that swallows both lids. The
    # second time the other post takes the attack from the middle out.
    if s.since < 10:
        bite = np.clip((np.abs(y) + 1.12*blind - .9)*9, 0, 1)
        ink(rgb, eye, c["feet"], bite*rush*(.69+.29*bass))
        if s.drops >= 2:
            second, yy = d["paths"][1-d["turn"]][:2]
            ink(rgb, second, c["spark"], (np.abs(yy)<.84*blind)*rush*.82)
    # The clap throws a fan of amber down both rails. The upper and lower
    # lids take turns reaching the opposite corner first.
    delay = (top == bool(block%2))*.18
    fan = np.abs(dx - (d["snap"] - delay)*2.22)
    beam = np.clip((.11 + stare*(.73+.51*h.level) - dx)*8, 0, 1)
    ink(rgb, rail, c["amber"], ((fan < .31)*drive*np.exp(-d["snap"]*.96) +
         beam*.69)*(1-blind))
    rgb *= live*s.light*windup*(.97+.19*rush-.12*stare)

    # A pitch jump punches a black hole in the eye and leaves two hot rims.
    pupil = np.abs(y - d["pitch"])
    opening = .38 + .26*stare + .19*h.level
    iris = (pupil < opening) & (pupil > .126)
    rim = np.abs(pupil-.17)<.052
    shine = live*s.hero_light*(1-blind)*(.38+.62*windup)
    rgb[eye] *= 1.-(1-blind)*(pupil < .126)[:, None]
    ink(rgb, eye, c["amber"], iris*shine*(.61+.41*stare))
    ink(rgb, eye, c["iris"], rim*shine*(.58+.68*h.level))
