"""Plum and mint sawyers trade the vocal, hauling a serrated blade between them.
When they lose the beat it sags and catches at one end. Kick strokes eat into
honey timber and the snaps spit chips. On the chorus a tree teeters for a bar,
then crashes across the front. The second time two trees fold together."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "If We Don't", "artist": "Macon & VIZE feat. Coach Harrison",
        "bpm": 165.0, "seconds": 132}
SWATCHES = {"plum": "#bb17fb", "mint": "#1eff9e", "steel": "#a2bdde",
            "wood": "#f9ae45", "dust": "#ffec94", "edge": "#e1fff9"}


def put(rgb, idx, hue, value):
    j = np.flatnonzero(value > .01)
    v = value[j].astype(np.float32)
    q = idx[j]
    for k in range(3):
        rgb[q, k] += hue[k]*v


def setup(cube):
    p = Place(cube)
    x, y, z = (cube.xyz/1.3).T
    post = np.flatnonzero(p.post)
    saws = []
    for sign in (1, -1):
        # The blade turns up both front posts beyond the two ends of the rail.
        face = np.flatnonzero((z > .81) & ((y*sign < -.8) | p.post))
        u = x[face] + np.sign(x[face])*np.where(p.post[face], 1+y[face]*sign, 0.)
        saws.append((face, u))
    # A folded coordinate from the stump, up the tree, across the lintel, down the other side.
    tree = np.flatnonzero((z > .8) & (p.post | (y > .8)))
    arcs = []
    for sign in (1,-1):
        arcs.append(np.where(p.post[tree], np.where(x[tree]*sign<0, 1+y[tree], 5-y[tree]),
                             3+x[tree]*sign))
    floor = np.flatnonzero((y < -.8) & (np.abs(x)>.78))
    crown = np.flatnonzero((y > .8) & (np.abs(x)>.78))
    outside = z[post] > np.median(z[post][z[post]>.7])
    return dict(score=Score(), call=Hero("voice", 290, 605), x=x, y=y, z=z,
                post=post, tree=tree, arcs=arcs, floor=floor, crown=crown, outside=outside, saws=saws,
                grain=p.grain[floor], slide=0., aim=-1., time=0., chip=8., stroke=8.,
                singer=1, mouths=np.zeros(2), height=.4, tug=0., shiver=0.)


def render(f, rgb):
    st, c = f.state, f.colour
    v = st["call"]
    s = st["score"].follow(f, v)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        st.update(time=0., chip=8., stroke=8., slide=0., aim=-1., tug=0., shiver=0.)
        st["mouths"][:] = 0
    if s.drop:
        st.update(time=0., stroke=0., chip=0.)
    st["time"] += dt
    t = st["time"]
    act = int(t//8)
    fall = s.since
    rush = min(1., max(0., (11-fall)/3))
    drive = max(rush, s.drive)
    if e.kick:
        st["aim"] *= -1
        st["stroke"] = 0.
    if e.snap:
        st["chip"] = 0.
    st["chip"] += dt
    st["stroke"] += dt
    st["slide"] += (st["aim"]-st["slide"])*(1-np.exp(-dt*(2+5*drive)))
    st["tug"] += (e.rumble-st["tug"])*(1-np.exp(-dt/.19))
    pull, load = st["slide"], st["tug"]
    # A missed pull makes the teeth sag to one side and stick there.
    st["shiver"] += dt*(.08+.9*drive)*e.air
    st["mouths"] *= np.exp(-dt/.54)
    if v.note:
        st["singer"] ^= 1
        st["height"] = v.pitch
        st["mouths"][st["singer"]] = 1.
    if v.on:
        st["mouths"][st["singer"]] = max(v.level, st["mouths"][st["singer"]])

    x, y, z = st["x"], st["y"], st["z"]
    post, floor = st["post"], st["floor"]
    left, front = x[post]<0, z[post]>0
    high = 1+y[post]
    side = (act//2+s.drops)%2
    # The bite grows across the girth of the tree, leaving dark notches.
    trunk = (left == bool(side)) ^ ~front
    notch = .27+.59*load+.19*pull
    cut = np.abs(high-notch)
    wood = trunk & (cut > .12+.23*e.thump) & (high < 1.84)
    rings = .62+.33*np.cos(high*14+2*load)
    put(rgb, post, c["wood"], wood*rings*(.47+.37*drive)*(1-rush)*~st["outside"])
    # A kick splits off a moving collar all the way up the crossed pair.
    ring = np.abs(high-(.2+st["stroke"]*1.94))
    put(rgb, post, c["dust"], (ring<.24)*(.32+.58*drive)*np.where(trunk, 1., .55))

    # The blade flips overhead for the answer, or twins itself in the fast cut.
    for j, (idx, u) in enumerate(st["saws"]):
        main = j == ((act//2)%2)
        if not main and (drive < .5 or act%2 == 0):
            continue
        bias = 1 if main else -1
        offset = .31*pull*bias
        along = u - offset
        bowed = along + (1-drive)*.37*(1.-np.minimum(1., u*u))
        teeth = np.cos(bowed*(21 if act%2 else 16)+.35*np.sin(6*st["shiver"]))
        metal = (np.abs(along)<1.12) & (teeth>-.36)
        force = (.56+.28*drive+.18*e.air)*(1 if main else .45+.42*rush)
        put(rgb, idx, c["steel"], metal*force*(.62+.38*(teeth>.43)))
        for k, hue in enumerate(("plum", "mint")):
            grip = np.abs(along-(-1.25 if not k else 1.25))
            put(rgb, idx, c[hue], (grip<.17)*force*1.23)

    # The snap sprays sawdust from the cutting end down both side rails.
    a = st["chip"]
    d = 1-z[floor]
    cloud = a*(1.1+1.6*st["grain"])
    chips = (np.abs(d-cloud)<.26+.19*a) & (st["grain"]>.29)
    put(rgb, floor, c["dust"], chips*max(0., 1.2-.66*a)*(.55+.49*drive))
    # Ribbons of bark unroll along the floor under bass pressure.
    roll = np.abs(d-(.2+1.38*load+.17*np.sign(x[floor])*pull))
    put(rgb, floor, c["wood"], (roll<.13+.18*load)*(.32+.53*load))

    if rush:
        # Tip rocks at the hinge, accelerates across the roof and drops down the far post.
        a = min(1., max(0., (fall-4)/2.8))
        sweep = (.18+.17*np.sin(fall*np.pi*1.5))*(1-a) + 3.9*a*a
        tree = st["tree"]
        for j, arc in enumerate(st["arcs"]):
            if j and s.drops < 2:
                break
            gap = arc-sweep
            body = (gap>0) & (gap<2.12)
            bands = .83+.16*(np.cos(12*gap)>.04)
            rgb[tree[body]] *= 1-.86*rush
            put(rgb, tree, c["wood"], body*bands*rush)
            put(rgb, tree, c["plum" if j else "mint"], (np.abs(gap)<.16)*rush)
            put(rgb, tree, c["dust"], (np.abs(gap-2.12)<.25)*rush)
        # Branches fan out from the hinge, then shower splinters onto the floor.
        crown = st["crown"]
        dist = 1-z[crown]
        ribs = np.sin(10*dist-2.6*fall) > -.22
        reach = 1.85-1.25*a+.2*np.sin(fall*3)
        bark = (dist < reach) & ribs
        put(rgb, crown, c["wood"], bark*rush)
        put(rgb, crown, c["mint"], (np.abs(dist-reach)<.21)*rush)
        pieces = np.sin(9*d+fall*4) > .18
        put(rgb, floor, c["dust"], pieces*rush*(.58+.29*a))
        if a == 1:
            put(rgb, floor, c["dust"], (np.abs(d-1.3*(fall-6.8))<.48)*rush)
    build = .19+.81*min(1., max(0., s.togo/11))
    rgb *= s.light*build*(1-.24*v.level)*(.9+.24*rush)

    # The two workers have a separate head and coat. A syllable pulls one upright.
    for j, hue in enumerate(("plum", "mint")):
        answer = st["mouths"][j]
        base = .41+.24*pull*(1 if j else -1)
        length = (.32+.23*load+answer*(.35+.48*st["height"]))*(1-.48*rush)
        h = high-base
        figure = front & (left == (j==0)) & (st["outside"] | (~trunk & (rush < .5)))
        head = np.abs(h-length-.22)<.12
        coat = (h>0) & (h<length)
        bright = (.6+.57*answer)*s.hero_light
        rgb[post[figure & (coat | head)]] *= .1
        put(rgb, post, c[hue], figure*(coat | head)*bright)
        put(rgb, post, c["edge"], (figure & head)*answer*s.hero_light*.82)
    rgb *= min(1., 4*f.energy)
