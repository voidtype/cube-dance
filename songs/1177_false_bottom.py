"""Two brass doors and a travelling ivory die. A low clunk throws it to
the other side, the snare opens the empty door, and the little glitch notes
punch a new count of scarlet pips. In the break only the hinges and die remain.
All the doors fall open on the drop and a die falls through the roof. The
second time a second die bounces up through the false bottom to meet it."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Dice N' Flow - Disprove Remix", "artist": "Disprove/Audeka", "bpm": 100.0, "seconds": 297}
SWATCHES = {"ivory": "#ffebb6", "pip": "#ff1000", "brass": "#ff920e", "velvet": "#a30433"}


def setup(cube):
    g = Place(cube)
    x,y,z = g.x,g.y,g.z
    # Split the cabinet on the centre seam. Each door has a continuous folded
    # rim measured from its handle up to the hinge and back down the post.
    rim = np.flatnonzero((np.abs(z) > .75) & ~cube.posts)
    post = np.flatnonzero(cube.posts)
    side = np.flatnonzero(np.abs(z) < .75)
    return dict(score=Score(), tick=Hero("lead",320,710), wood=Hero("bass",48,192),
                rim=rim, x=x[rim], top=y[rim]>0, near=z[rim]>0,
                post=post, y=y[post], right=x[post]>0, front=z[post]>0,
                side=side, z=z[side], upper=y[side]>0, lace=cube.diagonals[rim],
                time=0., toss=9., door=9., roll=1, high=True, dir=1, count=0, stamped=9., weight=0.)


def mark(rgb, idx, mask, colour):
    rgb[idx[mask]] += colour


def render(f, rgb):
    d,c = f.state,f.colour
    h,w = d["tick"],d["wood"]
    s = d["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    w.hear(f.audio,e,f.dt,s.span)
    if f.discontinuity:
        d.update(time=0.,toss=9.,door=9.,count=0,stamped=9.,weight=0.,dir=1,high=True)
    if s.drop:
        d.update(time=0.,count=0,high=True)
    elif e.beat:
        d["count"] += 1
    d["time"] += dt
    block = d["count"]//8
    second = s.drops == 2
    act = (block//4 + s.drops) % 3
    finale = s.drops >= 3
    burst = min(1.,max(0.,(10-s.since)/2))
    busy = max(s.drive,burst)
    level = min(1.,f.energy*3.4)
    busy *= max(burst, min(1., f.energy*1.8))
    shut = .21+.79*min(1.,max(0.,s.togo/8))
    light = level*shut*s.light
    d["weight"] += (max(w.level,e.rumble)-d["weight"])*(1-np.exp(-dt*8))
    weight = d["weight"]
    for key in ("toss","stamped","door"):
        d[key] += dt
    if e.kick or s.drop or (w.note and d["toss"] > 1.65):
        d["toss"] = 0.
        d["dir"] *= -1
        d["high"] = True if s.drop else (block%2 == 0) if act != 2 else not d["high"]
    if e.snap or s.drop:
        d["door"] = 0.
    if h.note:
        d["roll"] = 1 + min(5,int(h.pitch*6))
        d["stamped"] = 0.
    # Short skid, hard stop, recoil. Both ledges carry the die in the final trick.
    t = d["toss"]
    skid = min(1.,t/.39)
    stop = .91 - .17*np.sin(np.pi*min(1.,max(0.,(t-.39)/.24)))
    centre = d["dir"]*((stop+.91)*skid**2-.91)
    rim,x = d["rim"],d["x"]
    near,top = d["near"],d["top"]
    pick = top == d["high"]
    hinge = np.abs(x)
    opening = max(0.,1-d["door"]/.96)
    angle = .13 + busy*(.11+.23*weight) - .39*opening
    # One door lies. The open side has only a tiny brass lip. On the snare,
    # toothed catches rush back along the depth beams and slam shut again.
    closed = (x*d["dir"] > 0) != (block%4 >= 2)
    gap = .91 - hinge
    moulding = (gap < angle) & ~d["lace"] & (closed | ((burst>0) & pick))
    mark(rgb,rim,moulding & near,c["brass"]*light*(.39+.25*weight))
    mark(rgb,rim,moulding & ~near & (burst>0),c["velvet"]*light*busy*.64)
    z,side = d["z"],d["side"]
    depth = .52-1.55*(1-opening)
    if opening:
        mark(rgb,side,(np.abs(z-depth)<.32) & (d["upper"] != d["high"]),c["brass"]*(light*(.4+.53*opening)))
        mark(rgb,rim,d["lace"] & ~closed & near & (busy>.32),c["pip"]*(light*opening))
    # The bass works the two velvet bellows inside the door jambs.
    y,post = d["y"],d["post"]
    front = d["front"]
    active = d["right"] == (d["dir"]>0)
    bellows = np.abs(y) if act == 0 else .77-np.abs(y) if act == 1 else (.77+y*d["dir"])*.5
    fold = (bellows < .065+.46*weight) & (np.cos(y*19+weight*3) > -.52)
    mark(rgb,post,fold & ((front & ~active) | (~front & active & (block%2==1))),c["velvet"]*(light*busy*(.6+.4*weight)))
    if busy > .32:
        notch = .59-.47*weight
        mark(rgb,side,(np.abs(np.abs(z)-notch)<.11) & (d["upper"] == (block%2 == 1)),
             c["pip"]*(light*busy*.68))
    # On impact throw two gold counterweights apart along the empty sill.
    if t < .83:
        bounce = np.abs(hinge-(.12+1.25*t)) < .25
        mark(rgb,rim,bounce & ~pick & ~d["lace"] & (near | (burst>0)),c["brass"]*(.85*light*busy))
    die = (np.abs(x-centre) < .22+.07*e.thump) & near & pick
    if finale and busy>.5:
        die = die | (near & ~pick & (np.abs(x+centre)<.23))
    ivory = level*s.hero_light*(.55+.28*shut)
    rgb[rim[die & ~d["lace"]]] = c["ivory"]*ivory
    rgb[rim[die & (d["lace"] | (np.abs(x-centre)<.048))]] = c["pip"]*ivory

    # The face of the die is stretched down the post under it. Each new
    # pitched click stamps one to six spots, cutting holes in the velvet.
    n = d["roll"]
    stamp = max(h.level,np.exp(-d["stamped"]*4))
    pos = y/.235+(n-1)/2
    dots = (np.abs(pos-np.rint(pos)) < .28+.09*stamp) & (np.abs(y)<.1175*n)
    spots = post[dots & front & (active | (burst>0) | (second & (busy>.6)))]
    rgb[spots] = c["pip"]*(ivory*(.57+.76*stamp))
    if stamp > .32 and (busy>.4 or block%2):
        mark(rgb,post,dots & front & ~active,c["ivory"]*(stamp*ivory*.8))
    # Roof trap. Brass hinges fold all the way back as the die falls past
    # them in diminishing bounces, changing sides at the ends of the bounce.
    if burst:
        hop = s.since % 2
        height = .76-1.52*(hop/.78)**2 if hop < .78 else -.76+.91*abs(np.sin((hop-.78)*5.15))*np.exp(-1.4*(hop-.78))
        dist = np.abs(y-height)
        if second or finale:
            dist = np.minimum(dist,np.abs(y+height))
        mark(rgb,post,dist<.25,c["brass"]*(.75*burst*light))
        mark(rgb,post,(dist<.172) & front,c["ivory"]*(.64*burst*light))
        rgb[post[(dist<.078) & front]] = c["pip"]*(burst*light)
        mark(rgb,side,(np.abs(z)>.38) & (d["upper"] == (hop<1)),c["velvet"]*burst*light)
        mark(rgb,rim,d["lace"] & near,c["pip"]*burst*light)
