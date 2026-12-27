"""A foot rule and a metric scale disagree across the front of the cube. Gold
swells wherever the marks line up. Each bass growl ratchets the brass rule by a
notch, kicks ram the end stops and the snare shakes loose white divisions.
At the drop a yard of oxblood snaps upright and advances a foot per beat. On
the next pass two columns converge and the scales turn up the posts."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Imperial", "artist": "Noisia, Phace", "bpm": 172.0, "seconds": 339}
SWATCHES = {"blood": "#ae0014", "brass": "#f38d17", "snow": "#b4e8ff",
            "edge": "#ffcb37", "gold": "#ffed78", "stamp": "#ff1810"}
FOOT = .3048
METRIC = .25


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    a = abs(cube.xyz).argmin(1)
    front = (a != 2) & (z > 0)
    side = a == 2
    def group(mask, *fields):
        return (np.flatnonzero(mask), *(v[mask] for v in fields))
    # Use the outer and inner chords of each truss for the two systems.
    scales = []
    for horizontal in (True, False):
        length, cross = (x, y) if horizontal else (y, x)
        t = np.sign(cross)*length + 1.3
        scales.append(group(front & (a == (0 if horizontal else 1)),
                            t, np.sign(cross), abs(cross)>1.15, abs(length)))
    return dict(score=Score(), h=Hero("bass", 60, 255), scales=scales,
                returns=group(side, 1.3-z, np.sign(x), np.sign(y)),
                iron=group(z > .10, x, y, z),
                backs=group((z<0) & ~side, np.where(a==0, x, y), a==1,
                            np.where(a==0, np.sign(y), np.sign(x))),
                clock=0., start=0, notch=0, shift=0., slide=0., kick=9., snap=9.,
                age=9., heft=0., beat=0., punch=1)


def bar(x, width):
    return np.clip(.5+52*(width-abs(x)), 0, 1)


def paint(rgb, idx, ink, amount):
    j = np.flatnonzero(amount>.005)
    if j.size:
        ids, a = idx[j], amount[j].astype(np.float32)
        for k in range(3):
            rgb[ids,k] += ink[k]*a


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["h"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        st.update(clock=0., start=0, notch=0, shift=0., slide=0., kick=9., snap=9.,
                  age=9., heft=0., beat=0., punch=1)
    if s.drop:
        st.update(start=e.beats, notch=0, shift=0., slide=0., beat=0., punch=1)
    n = e.beats-st["start"]
    rev = -1 if n//8%2 else 1
    part = (n//32+s.drops)%4
    twin = s.drops >= 2
    heavy = min(1., max(0., (16-s.since)/4))
    march = max(heavy, s.storm if s.drops else 0.)
    drive = max(s.drive,.64*e.drive,heavy)
    st["clock"] += dt
    st["beat"] = 0. if e.beat else st["beat"]+dt
    st["age"] += dt
    if h.note:
        st["notch"] += rev*(2 if h.pitch>.48 else 1)
        st["age"] = 0.
    if e.kick:
        st["kick"], st["punch"] = 0., -st["punch"]
    else:
        st["kick"] += dt
    st["snap"] = 0. if e.snap else st["snap"]+dt
    k, sn = st["kick"], st["snap"]
    st["heft"] += (.62*h.level+.38*e.rumble-st["heft"])*(1-np.exp(-dt/.22))
    force = st["heft"]
    growl = np.exp(-st["age"]/.48)
    # Each notch is an eighth of a foot. Only the slow drift is continuous.
    st["shift"] += (st["notch"]*FOOT/8-st["shift"])*(1-np.exp(-dt/.052))
    st["slide"] += dt*(.008+.011*force)*rev
    live = min(1., 3.3*f.energy)
    wind = min(1., .19+.10*max(s.togo,0.)) if not heavy else 1.
    active = min(1., .22+st["clock"]/32) if not s.drops else 1.
    power = live*wind*(1+.36*heavy)

    # Square end stops slide into the two front corners. Kick and clap
    # operate different diagonals. After sixteen beats swap the gearing.
    i, reach, side, high = st["returns"]
    diag = side*high if n//16%2 == 0 else high
    choose = diag == st["punch"]
    if k < 1.5:
        d = reach - (2.35*max(0., 1-k*1.5)**2+.1)
        paint(rgb, i, c["stamp"], bar(d,.40)*choose*(.35+.63*drive)*min(1.,(1.5-k)*1.5))
        paint(rgb, i, c["brass"], bar(d-.39,.068)*choose*drive)
    if sn < 1.55:
        gap = reach - 2.32*sn
        shards = bar(abs(gap)-.30, .13)*~choose
        paint(rgb, i, c["snow"], shards*(.31+.56*drive))
    if march > .35:
        stop = abs(reach-(n%8+1)*FOOT)
        paint(rgb, i, c["blood"], bar(stop,.22)*march*(~choose))

    # A pair of index tabs held against the far side. Bass pressure pushes
    # them apart in steps, their notches leave black slots between the teeth.
    i, along, post, sign = st["backs"]
    teeth = np.floor(force*6)*FOOT*.50
    lock = along - sign*rev*(teeth-.37)
    pair = post if part%2 == 0 else ~post
    paint(rgb, i, c["blood"], bar(lock,.36)*pair*(.37+.49*drive)*active)
    paint(rgb, i, c["brass"], bar(abs(lock)-.29,.047)*pair*drive*active)
    if sn < 1.25:
        paint(rgb, i, c["snow"], bar(abs(along)-sn*1.47,.16)*~pair*drive*active)
    rgb *= s.light*power

    # The upright yard. Its flat face is exactly three feet wide. A second
    # drop folds the march in half and sends a pair of edges at each other.
    if march > .30:
        i, x, y, z = st["iron"]
        step = n%16
        centre = (min(step,16-step)-4)*FOOT
        width = 1.5*FOOT
        # Ease just the last inch of each ratchet step, without changing
        # which beat it lands on. Turn around at the outside posts.
        if n > 0:
            centre -= (.0254 if 0 < step <= 8 else -.0254)*np.exp(-st["beat"]*9)
        off = x-centre
        if twin:
            off = abs(x)-abs(centre)
            width = FOOT
        if part == 3 and not heavy:
            off += .48*y*rev
        depth = z-(.56+.27*e.thump)
        slab = bar(off,width)*np.clip(depth*18, 0, 1)
        edge = bar(abs(off)-width,.061)*(depth>0)
        level = power*s.light*march
        paint(rgb, i, c["blood"], slab*level*1.14)
        paint(rgb, i, c["stamp"], slab*bar((y+.15)%FOOT-.15,.059)*level*.73)
        paint(rgb, i, c["edge"], edge*level*.91)

    # Right angles keep the two scales legible. In quiet passages one pair
    # drifts alone. At full weight snap the second pair onto the other axis.
    vertical = (part in (1, 2)) if not heavy else twin
    for axis, (i, t, sign, outer, distance) in enumerate(st["scales"]):
        main = axis == vertical
        slot = 1. if main else drive*active
        if slot < .13:
            continue
        drift = (st["shift"]+st["slide"])*(1 if main else -1)
        u = t + drift
        v = t.copy()
        # White ticks fly out of the way, then settle into a new zero point.
        if sn < 1.1 and not main:
            v += sign*.57*(1-sn/1.1)**2
        if heavy:
            v += sign*.52*np.exp(-st["beat"]*4)*heavy
        inch = (u+FOOT/2)%FOOT-FOOT/2
        cm = (v+METRIC/2)%METRIC-METRIC/2
        # Beat frequency of the two combs locates their coincidences.
        error = abs((u/FOOT-v/METRIC+.5)%1-.5)
        agree = bar(error,.069+.052*force+.039*growl)
        border = bar(error,.134+.064*force+.045*growl)
        if not main:
            window = bar(distance-(.24+.75*force), .33+.25*heavy)
        elif s.calm > 5:
            window = bar(t-1.3-.60*np.sin(st["clock"]*.38),.87)
        else:
            window = 1.
        level = slot*window*live*s.hero_light*(.30+.70*wind)
        # Clear both sides of a coincidence even when the column is
        # directly behind it. Let the new gold tick strike across both rows.
        dark = 1-.94*border
        rgb[i] *= (1-.86*border*slot*window)[:,None]
        # Oxblood enamel, interrupted by wide brass ticks and fine white hatching.
        paint(rgb, i, c["blood"], outer*bar(inch,.103)*level*dark*.76)
        paint(rgb, i, c["brass"], outer*bar(inch,.033)*level*dark*.88)
        paint(rgb, i, c["snow"], ~outer*bar(cm,.025)*level*dark*(.64+.21*e.air))
        paint(rgb, i, c["gold"], agree*level*(.62+.57*growl+.21*heavy))
        if main:
            # The longest graduations catch the treble like polished metal.
            shine = bar((v+.5)%1.-.5,.041)*~outer
            paint(rgb, i, c["snow"], shine*level*dark*e.air*.78)
        if k < .92 and not main:
            paint(rgb, i, c["stamp"], bar(distance-(1.36-1.65*k),.23)*slot*power*s.light)
