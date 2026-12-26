"""A kid scraping a match across the front of the box. The rasp draws a
vermilion head with a ragged spark trail, and the attempts die in little heaps
of coal. Then every beam is a match. The first batch burns from the tips, the
second from both ends and the last spits twin flames out of a black centre."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Firestarter - Empirion Mix", "artist": "The Prodigy/Empirion", "bpm": 140.01, "seconds": 471}
SWATCHES = {"head": "#ff0815", "coal": "#b51502", "fire": "#ff5806",
            "sulphur": "#ffdf57", "tip": "#fff1d4", "root": "#3531ff"}


def setup(cube):
    p = Place(cube)
    # Orient each stick individually. Let the different rows buckle in the heat.
    edge = np.zeros(cube.n, np.int32)
    u = np.zeros(cube.n, np.float32)
    for j, path in enumerate(cube.paths):
        edge[path] = j
        u[path] = np.linspace(0., 1., len(path))
    x, y, z = p.x, p.y, p.z
    rails = np.flatnonzero(cube.rails & (z > .79) & (edge < 4))
    feet = np.flatnonzero(cube.rails & (y < 0))
    posts = np.flatnonzero(cube.posts)
    sparks = np.flatnonzero((edge >= 8) | (cube.posts & (y > .04)))
    caps = np.flatnonzero(cube.corners)
    return dict(hero=Hero("voice", 310, 670), score=Score(), u=u, edge=edge,
                depth=np.where(z > .4, 1., .59).astype(np.float32),
                soot=p.grain, bend=(p.lane.astype(np.float32)-.5)*.13,
                rails=rails, high=y > 0, feet=feet, posts=posts, sparks=sparks,
                caps=caps, lacing=cube.diagonals, side=x > 0, wood=np.flatnonzero(cube.edges),
                clock=0., strike=9., kick=9., snap=9., hand=False, top=True, heat=0.,
                start=0, width=.5, burn=0., batch=0)


def ink(rgb, where, colour, amount):
    lit = np.flatnonzero(amount > .014)
    if lit.size:
        rgb[where[lit]] += amount[lit, None]*colour


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(strike=9., kick=9., snap=9., start=0, heat=0., batch=0, burn=0.,
                  clock=0., hero=Hero("voice", 310, 670))
    h = st["hero"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if s.drop:
        st["start"] = e.beats
        # A short chorus, a long run and a final set with the outro behind it.
        st["batch"] = s.drops
        if f.track and f.track.phrase:
            left = (f.track.next_phrase_in or 0)/s.span
            if left > 80 and (f.track.progress or 0) < .7:
                st["batch"] = 2
            elif (f.track.progress or 0) > .7:
                st["batch"] = 3
        st["burn"] = 0.
    count = e.beats-st["start"]
    reverse = count//8 % 2
    double = count//16 % 2
    style = s.scene % 4
    go = max(s.drive, min(1., max(0., (10-s.since)/2)))
    st["clock"] += dt
    st["kick"] = 0. if e.kick or s.drop else st["kick"] + dt
    st["snap"] = 0. if e.snap else st["snap"] + dt
    st["heat"] += (e.rumble-st["heat"])*(1-np.exp(-dt/.16))
    heat = st["heat"]
    st["strike"] += dt
    if h.note or s.drop:
        st.update(hand=not st["hand"], strike=0., top=bool(reverse) == (h.pitch < .56),
                  width=.48+.49*min(1., h.pitch+.14*double))
    time, k, snap = st["clock"], st["kick"], st["snap"]
    u, depth, soot = st["u"], st["depth"], st["soot"]
    lit_box = bool(st['batch'])
    growth = 1. if lit_box else min(1., .34+s.opened/64)
    scale = (.20+.80*go)*growth
    # A kick flings red tongues up the matchsticks. The flame breaks at
    # different heights on the different strands of a truss.
    i = st["posts"]
    rise = u[i] if style != 2 else np.where(st["side"][i], 1-u[i], u[i])
    bend = st["bend"][i] + .022*np.sin(35*rise-11*time)
    d = .18+1.27*min(1., k)-rise-bend
    if k < 1.1:
        tail = np.clip(1-d/.36, 0, 1)*(d>0)
        ink(rgb, i, c["fire"], tail*depth[i]*scale*np.where((st['side'][i] == bool((count//2)%2)) | double, 1., .3))
        ink(rgb, i, c["sulphur"], (np.abs(d)<.045)*depth[i]*scale*.76)
    # A low breath opens holes in the charred wood, brightening its rim.
    i = st["feet"]
    wood = (u[i]+st["bend"][i])*(2+double)
    hole = np.abs((wood+(.22 if reverse else -.22)*time)%1-.5)
    coal = (hole < .078+.15*heat)*(.38+.62*soot[i])
    ink(rgb, i, c["head"], coal*(.28+.64*heat)*(.44+.56*go)*growth)
    # The snare knocks showers of grouped sparks back into the cube.
    if snap < 1.08:
        i = st["sparks"]
        d = (1-u[i]) - (1.66*snap-.65*snap*snap) + st["bend"][i]
        flecks = ((np.abs(d)<.082) | ((np.abs(d+.28)<.060) & (soot[i]>.47)))
        ink(rgb, i, c["fire"] if reverse else c["sulphur"], flecks*scale*min(1., (1.08-snap)*3))
    # Air catches the crossed strikers on alternate corners.
    i = st["caps"]
    striker = (st["side"][i] ^ st["high"][i]) == bool((count+reverse)%2)
    hat = max(0., 1-abs(f.audio.beat-.5)*4.5)*min(1., e.air*3)
    ink(rgb, i, c["fire"], striker*st["lacing"][i]*depth[i]*(.04+.92*hat)*scale)
    ink(rgb, i, c["coal"], (~st['lacing'][i])*striker*(soot[i]>.63)*depth[i]*(.26+.53*heat)*scale)

    # Burning fronts. The black already burnt part separates the blue root
    # from detached beads of sulphur. Burn more slowly in a lull.
    blast = min(1., max(0., (10-s.since)/2))
    st["burn"] += dt*(.05+.20*go+.08*heat)
    strength = max(blast, go*(.44+.44*s.storm))
    i = st["wood"]
    j = st["edge"][i]
    along = np.where((j+reverse)%2 == 0, u[i], 1-u[i])
    mode = (st["batch"]+style+double-1)%3
    if mode == 1:
        along = 1-2*np.abs(along-.5)
    elif mode == 2:
        along = 2*np.abs(along-.5)
    stagger = (j*5 % 12)*(.015 if blast else .07)
    flame = (.20+(st["burn"]+stagger)%1*.90)-along+st["bend"][i]
    flame += .025*np.sin(23*along+13*time)
    # Until the first successful strike only one pair can catch.
    if not lit_box:
        strength = strength*((j == (5 if reverse else 7)) | (j == 3))*growth
    elif blast < .01:
        strength = strength*((j+count//4+style)%3 != 0)
    size = .57+.20*heat+.54*blast
    black = flame/size
    ink(rgb, i, c["fire"], ((black > -.035) & (black < .16))*strength*depth[i])
    ink(rgb, i, c["sulphur"], (np.abs(black)<.057)*strength*depth[i])
    ink(rgb, i, c["root"], (np.abs(black-.22)<.051)*strength*depth[i])
    ink(rgb, i, c["coal"], ((black>.31) & (black<.53) & (soot[i]>.80))*strength*.71)
    rgb *= s.light*(.24+.76*min(1., max(0.,s.togo/8)))*(1-.21*h.level)

    # The rasp cuts across the crowd at eye level. A failed strike leaves
    # just the red match head on the other rail, ready for the next attempt.
    i = st["rails"]
    along = u[i] if st["hand"] else 1-u[i]
    scrape = min(1., st["strike"]*(1.5+.6*go))
    pos = .08+st["width"]*.84*(1-(1-scrape)**2)
    side = st["high"][i] == st["top"]
    wake = pos-along
    head = .138+.044*h.shine
    lit = max(h.level, np.exp(-st["strike"]/.66))
    power = s.hero_light
    ink(rgb, i, c["head"], side*(np.abs(wake)<head)*(.47+.53*lit)*power)
    ink(rgb, i, c["tip"], side*(np.abs(wake)<.096)*lit*power)
    ink(rgb, i, c["sulphur"], side*(wake>head)*(wake<.58)*(soot[i]>.28)*lit*power)
    ink(rgb, i, c["head"], (~side)*(np.abs(along-.86)<.106)*power*(.56-.28*lit))
    rgb *= min(1., .12+3*f.energy)
