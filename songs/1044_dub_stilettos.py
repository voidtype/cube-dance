"""Mink & Shoes in a hall of mirrors. A champagne hand brushes the two
lapels of a sable coat, then its reflection does the same three quarters
of a beat late. The voice sends glints down the pile. In the break only
the collar and a pair of little shoes are left. The first drop kicks
the coat off the shoulders and the shoes grow into enormous cerise
stilettos. The second flips the mirrors, heels overhead in blue silk."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Mink & Shoes - Dub Mix", "artist": "Psychemagik", "bpm": 116.0, "seconds": 440}
SWATCHES = {"sable": "#ae4517", "honey": "#ff952a", "glove": "#ffedba",
            "shoe": "#ff0054", "silk": "#225aff"}
KNOBS = {"stride": Knob(1, .55, 1.3), "delay": Knob(.75, .25, 1.5)}
PADS = {"stamp": Pad("fire", "shoe"), "invert": Pad("toggle", "silk")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    # Unfold both lapels from the centre of the collar down to the toes.
    # Continue over the shoulders onto the depth rails for the echoes.
    ax = abs(x)
    along = np.where(cube.posts, 2-y, np.where(y > 0, ax, 4-ax))
    pile = np.empty(cube.n, np.float32)
    for r in cube.runs:
        knots = cube.rng.random((r.stop-r.start)//9 + 2)
        pile[r] = np.interp(np.arange(r.stop-r.start)/9, np.arange(len(knots)), knots)
    legs = np.flatnonzero(cube.posts)
    rail = np.flatnonzero(cube.rails & (z>-.6))
    front = np.flatnonzero((z>.73) & (abs(y)>.75))
    return dict(score=Score(), hero=Hero("voice", 286, 680), x=x, y=y, z=z, pile=pile,
                seam=along, depth=1-z, side=np.sign(x), t=0., count=0, foot=-1,
                steps=[], strokes=[], snap=9., brush=0., start=0, bass=0.,
                legs=legs, rail=rail,
                front=front, part=0, outer=(abs(x)+abs(z)>1.84))


def paint(rgb, i, mask, tone):
    j = np.flatnonzero(mask)
    if i is not None:
        j = i[j]
    rgb[j] += tone


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice", 286, 680), steps=[], strokes=[], snap=9.,
                 start=0, part=0, brush=0., t=0., count=0, bass=0.)
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, part=s.drops, steps=[], strokes=[], brush=0.)
        if f.track and getattr(f.track, "phrases", None):
            v["part"] = max(s.drops, sum(p.kind == "chorus" and
                (not j or f.track.phrases[j-1].kind != "chorus")
                for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.15))
    n = e.beats-v["start"]
    block, act = n//8 % 4, s.scene % 4
    now = min(1., max(0., (10-s.since)/2))
    go = max(now, s.drive)
    big = s.storm > .58 or now > 0
    silk = bool(v["part"] and v["part"]%2 == 0) ^ f.pad["invert"].active
    flip = silk and big and (act in (0, 2) or block == 3)
    x, y, z, side = v["x"], v["y"], v["z"], v["side"]
    delay, stride = f.knob["delay"], f.knob["stride"]
    v["t"] += b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.14))
    low = v["bass"]
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["brush"] += b*(.23+.36*go+.22*low)
    if h.note:
        v["strokes"] = v["strokes"][-3:]+[[0., -1 if v["count"]%2 else 1, h.pitch]]
        v["count"] += 1
    if s.drop or f.pad["stamp"].pressed or (e.kick and (not v["steps"] or v["steps"][-1][0]>.46)):
        v["foot"] *= -1
        v["steps"] = v["steps"][-4:]+[[0., v["foot"]]]
        if s.drop:
            v["steps"].insert(0, [0., -v["foot"]])

    # The coat moves in broad folds. Bass bunches up the fur below the hand.
    u = 4-v["seam"] if flip else v["seam"]
    back = v["depth"]
    q = u + .43*back + .24*side*np.sin(.84*v["t"])
    collar = 1.14 + .44*go + .38*low
    if big:
        # The lining reverses direction across the shoulders on the return.
        roll = (v["brush"] + .48*side*(block%2)) % 4
        if act == 0:
            d = abs(q - (3.25-.52*np.sin(roll*1.57)))
        elif act == 1:
            d = abs(q - 2 - side*1.38*np.sin(roll*1.57))
        elif act == 2:
            d = abs((q+side*roll)%2.35-1.175)*1.55
        else:
            d = abs(q-1.25-.75*np.cos(roll*1.57+2*back))
        if s.since < 3:
            d = abs(q - (.48+2.77*min(1., s.since/2.6)**2))
        hem = (.47+.28*low+.34*now)-d
    else:
        hem = collar-q+.42*np.sin(v["brush"]*1.6+side)
    brush = abs((q-v["brush"]+.1*side+2)%4-2)
    tuft = v["pile"]
    nap = (tuft < .30+.27*low) | (brush<.38)
    coat = (hem>0) & (z>-.1) & nap
    body = c["silk"] if silk else c["sable"]
    weight = (.42+.44*go+.26*now)*np.clip(.72+.45*z,.24,1)
    ink = coat*weight*(.55+.45*tuft)
    for ch in range(3):
        rgb[:,ch] += body[ch]*ink
    paint(rgb, None, (hem>0)&(brush<.28)&(z>.3), c["honey"]*(.46+.35*go))
    paint(rgb, None, (abs(hem)<.05)&(z>.15), c["glove"]*(.32+.31*low))
    # A snap parts the collar. Hat glints on its stitches.
    i = v["rail"]
    along = np.where(abs(x[i])<.78, abs(x[i]), 2-z[i])
    edge = y[i]<0 if flip else y[i]>0
    glint = abs(along-2.8*v["snap"]) < .27
    trim = abs((along*3.5 + block*.5)%1-.5)<.12
    paint(rgb, i, edge & glint, c["glove"]*.66*max(0.,1.15-v["snap"]))
    paint(rgb, i, edge & trim, c["honey"]*e.air*.45)

    # Heel and toe land together. The reflection is a dotted eighth late,
    # first along the floor, then on the opposite post behind the dancer.
    for step in v["steps"]:
        age, foot = step
        step[0] += b
        for j in range(3):
            a = age-j*delay
            if not 0 <= a < (1.28 if j == 0 else .78):
                continue
            hit = np.exp(-a/.72)
            sign = foot*(-1 if j == 1 else 1)
            shine = (1., .66, .43)[j]*hit
            tone = c["shoe"] if j != 1 else c["silk"] if not silk else c["honey"]
            i = v["legs"]
            up = (1+(-y[i] if flip else y[i]))*.5
            reach = min(1., (.35+.65*hit+.16*low)*stride)*(.32+.68*big)
            heel = (side[i]==sign) & ((z[i]>0)==(j!=2)) & (up<reach)
            if j:
                heel &= (up>reach-.23)
            elif not big:
                heel &= v["outer"][i]
            k = i[heel]
            rgb[k] = rgb[k]*(1-.92*hit) + tone*(1.25*shine)
            paint(rgb, i, heel & (abs(up-reach+.05)<.05), c["glove"]*.66*shine)
            i = v["front"]
            floor = (y[i]>0)==flip
            toe = x[i]*sign
            gap = abs(toe-(.76-.38*min(1., a*2)*stride))
            sole = floor & (gap<(.12+.16*big)*stride)
            paint(rgb, i, sole, tone*shine*1.3)
            paint(rgb, i, sole & (gap<.04), c["glove"]*shine*.68)
    v["steps"] = [a for a in v["steps"] if a[0]<1.65+2*delay]

    # The kick's weight travels out through the floorboards in the mirrors.
    i = v["rail"]
    run = (y[i]>0)==flip
    bands = abs((along*(1.1+.33*(block>1))-.5*v["brush"])%1-.5)
    paint(rgb, i, run & (bands<.09+.135*low), body*(.28+.63*low)*go)
    dim = min(1., .18+.82*max(0.,s.togo/8))
    rgb *= s.light*dim*(1-.24*h.shine)
    for stroke in v["strokes"]:
        a, hand, pitch = stroke
        stroke[0] += b
        for k in (0,1):
            age = a-k*delay
            if 0 <= age < (1.7 if not k else 1.15):
                d = abs(u-(.2+pitch+age*1.85))
                palm = (d<.135+.085*h.level) & (z>.69) & (side==hand*(1-2*k))
                paint(rgb, None, palm, (c["glove"] if not k else c["honey"])*max(0.,1.06-.57*age)*(1-.4*k)*s.hero_light*dim)
    v["strokes"] = [a for a in v["strokes"] if a[0]<2+delay]
    rgb *= min(1., 4*f.energy)
