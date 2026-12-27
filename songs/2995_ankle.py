"""Pull Me Under. The yellow ball skips between two white caps. Below a flat
aqua surface, feet scull past each other through petrol blue. A hand takes
one ankle and the cap vanishes for two beats. At the drop the water goes
over our heads and the ball follows the player down against the bubbles.
The second time both teams go under, coming face to face along the floor."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Pull Me Under", "artist": "Dimension", "bpm": 174.0, "seconds": 273}
SWATCHES = {"pool": "#0059cf", "line": "#00ffee", "deep": "#00ae49",
            "cap": "#bbffff", "ball": "#ffbd00", "seam": "#ff5200"}
KNOBS = {"depth": Knob(.33, .04, .63), "froth": Knob(1., .25, 1.8)}
PADS = {"dunk": Pad("fire", "line"), "pass": Pad("fire", "ball")}


def setup(cube):
    x, y, z = (cube.xyz.astype(np.float32)/1.3).T
    front = z > .75
    # Signed distance along the front perimeter, starting at the top centre.
    d = np.where(abs(y)>abs(x), np.where(y>0, x, np.sign(x)*(4-abs(x))), np.sign(x)*(2-y))
    rail = np.where(abs(x)<abs(z), x, z)
    return dict(score=Score(), voice=Hero("voice", 320, 990), x=x, y=y, z=z,
                post=np.flatnonzero(cube.posts | (cube.corners & (abs(z)>.82))),
                front=np.flatnonzero(front), rim=d[front], across=rail,
                floor=np.flatnonzero((y<-.79) & ~cube.posts),
                roof=np.flatnonzero((y>.79) & ~cube.posts),
                lane=cube.rng.random(len(cube.runs)).astype(np.float32)[
                    np.repeat(np.arange(len(cube.runs)), [a.stop-a.start for a in cube.runs])],
                grain=cube.rng.random(cube.n).astype(np.float32),
                t=0., kick=9., snap=9., dunk=9., manual=99., side=1, low=0.,
                hand=1, ball=0., start=0., end=.84, age=9., swim=0., turn=0, period=0)


def paint(rgb, i, colour, mask):
    j = np.flatnonzero(mask>.012)
    rgb[i[j]] += mask[j,None]*colour


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(voice=Hero("voice",320,990), kick=9., snap=9., dunk=9., manual=99.,
                 start=0., ball=0., end=.84, age=9., swim=0., period=0, turn=0)
    h = v["voice"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v.update(turn=e.beats, period=s.drops, age=0., start=v["ball"], end=3.85, hand=1)
        if f.track and f.track.phrase:
            v["period"] = sum(p.kind=="chorus" and (not n or f.track.phrases[n-1].kind!="chorus")
                              for n,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    second = v["period"] >= 2
    n = e.beats-v["turn"]
    act, swap = n//32%4, n//8%2
    v["manual"] = 0. if f.pad["dunk"].pressed else v["manual"]+b
    since = min(s.since, v["manual"])
    flood = min(1., max(0., (12-since)/3))
    go = max(s.drive, flood)
    v["t"] += b
    t = v["t"]
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.17))
    low = v["low"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap or s.drop else v["snap"]+b
    v["dunk"] += b
    if e.snap and v["dunk"]>3.6 and go>.35:
        v["side"] *= -1
        v["dunk"] = 0.
    under = max(flood, min(1.,max(0.,(s.storm-.5)*2.6)) if s.drops else 0.)
    v["swim"] += (under-v["swim"])*(1-np.exp(-b/(.48 if under>.5 else 2)))
    sub = v["swim"]
    surface = f.knob["depth"]+1.13*sub
    k, sn = v["kick"], v["snap"]
    # Opposed kicks on the two flanks of each post. The grip drags one
    # cap down hard and releases it with a much quicker upward stroke.
    i = v["post"]
    x, y, z, l = (v[key][i] for key in ("x","y","z","lane"))
    front = np.where(z>0,1.,.29)
    side = np.sign(x)
    caught = (side==v["side"]) & (z>0)
    pull = min(1.,v["dunk"]*3)*min(1., max(0.,(2.24-v["dunk"])*3.8))
    cap = f.knob["depth"]+.105-.91*pull*caught
    if sub>.01:
        # First all the way down, then struggle back up in long strokes.
        sink = np.clip(since/2.7,0,1)
        back = .45*np.sin(1.15*t + (side if second else 0.))*(since>3)
        cap = cap*(1-sub)+sub*(.57-1.2*sink+back+.34*(1-low))
    line = np.clip((.095-abs(y-surface))*45,0,1)
    paint(rgb,i,c["line"],line*front)
    paint(rgb,i,c["cap"],(abs(y-cap)<.113)*front*(.55+.21*h.level))
    ankle = (abs(y-cap+.22)<.09)*caught*pull
    paint(rgb,i,c["seam"],ankle*.92)
    spin = np.cos(t*(1.25+go)+side*(1.6 if swap else .6)+np.pi*(l>.48))
    foot = -.43+.28*spin-.22*np.exp(-k/.35)
    leg = np.clip((.105+.088*go-abs(y-foot))*23,0,1)
    paint(rgb,i,c["line"],leg*front*(.24+.25*go+.17*e.thump))
    # Exhaled silver chains over a green undertow. The second descent
    # makes two plumes diverge, afterwards they corkscrew a pair at a time.
    rise = (.84 if second else .62) + .14*act
    bubbles = (y*2.25-t*rise+.57*l+.22*side+.13*np.sin(t*2+9*l))
    bead = abs(bubbles-np.rint(bubbles))
    air = (bead<.074*f.knob["froth"])*(.36+.30*(v["grain"][i]>.45))
    paint(rgb,i,c["cap"],air*front*sub)
    trough = np.sin(6*y+side*3.1*low+1.4*t+3*l)
    paint(rgb,i,c["deep"],(trough>.55)*sub*front*(.54+.42*low))
    # The bass folds the pool tiles into moving caustics. A kick sends
    # a pair of heels out across the tiles, then back on alternate bars.
    i = v["floor"]
    u, l, z = (v[key][i] for key in ("across","lane","z"))
    water = c["pool"]*(1-sub)+c["deep"]*sub
    fold = np.sin((7+2*(act%2))*u + 4*l + t*.8 + 2.6*low)
    focus = np.where(z>.7,1.,np.where(z>-.7,.40,.12))
    paint(rgb,i,water,(fold > .64-.30*low)*focus*(.42+.4*low+.2*go))
    heel = min(1., k*1.55)
    if n//16%2:
        heel = 1-heel
    paint(rgb,i,c["line"],(abs(abs(u)-heel)<.21)*max(0.,1-k)*focus*go*.66)
    # The backbeat breaks the surface over the catcher's end of the pool.
    i = v["roof"]
    u, z, x = (v[key][i] for key in ("across","z","x"))
    travel = 1-u*v["side"] if not swap else 1-abs(u)
    spray = np.clip((.42-abs(travel-2.25*sn))*10,0,1)
    focus = np.where(z>.65,1.,np.where(z>-.65,.45,.11))
    paint(rgb,i,c["cap"],spray*focus*(.15+.32*go)*max(0.,1-sn*.74))
    glint = np.cos(10*u-1.7*t+3*v["lane"][i])
    paint(rgb,i,water,(glint>.68)*focus*(.38+.36*go+.3*sub))
    if flood:
        paint(rgb,i,c["line"],(glint<-.58)*focus*flood*.77)
    rgb *= s.light*(.24+.76*min(1.,max(0.,s.togo/8)))*(1-.18*h.shine)

    if not s.drops and s.opened<16:
        rgb[v["roof"]] *= .2+.8*s.opened/16
    # A clean yellow ball on each syllable. Its seam rolls over as it
    # travels. Under water a pass follows the U around the front floor.
    v["age"] += b
    if (h.note or f.pad["pass"].pressed) and (since>1.55 or f.pad["pass"].pressed):
        v["hand"] *= -1
        target = .34+.79*h.pitch if sub<.52 else 1.24+2.35*(1-h.pitch)
        v.update(age=0., start=v["ball"], end=target*v["hand"])
    p = min(1.,v["age"]/(1.4 if since<1.55 else .42))
    v["ball"] = v["start"]+(v["end"]-v["start"])*p*(2-p)
    power = .64+.28*max(h.level,np.exp(-v["age"]/.5))
    i = v["front"]
    for sign in ((1,-1) if second and sub>.4 else (1,)):
        d = v["rim"]-sign*v["ball"]
        dist = np.minimum(abs(d),8-abs(d))
        size = .16+.085*h.level+.04*flood
        rgb[i[dist<size+.093]] *= .12
        paint(rgb,i,c["ball"],(dist<size)*power*s.hero_light)
        paint(rgb,i,c["seam"],(abs(dist-size-.045)<.036)*power*s.hero_light)
    np.minimum(rgb, .81, out=rgb)
    rgb *= min(1.,.13+3*f.energy)
