"""Under the satin. One pink pointe shoe rises on a front corner, a red foot
quivering behind it. The voice draws the crossed ribbons tight, then lifts
the shoe in little steps, leaving a print where the toe touched the floor.
At the drop the satin peels backwards and you see five cramped red toes
and their bands of tape. The second time the pair leap in opposition."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Under The Surface (feat. Vinny Ferraro)", "artist": "Etherwood", "bpm": 158.64, "seconds": 129}
SWATCHES = {"satin": "#ff6197", "silk": "#ffe3cb", "ache": "#fe1309", "bruise": "#ac0640"}
KNOBS = {"leap": Knob(1., .25, 1.6), "binding": Knob(1., .55, 1.6)}
PADS = {"jete": Pad("fire", "silk"), "inside": Pad("toggle", "ache")}


def setup(cube):
    g = Place(cube)
    # Unfold two feet, each with a sole on the floor, a long ankle and
    # loose ends of the ribbon over the lintel. The corners stay intact.
    i = np.flatnonzero((abs(g.z) > .77) & ~np.isin(g.edge, [3,7,9,11]))
    x,y,z = g.x[i],g.y[i],g.z[i]
    u = np.where(abs(x)<abs(y), np.where(y<0, abs(x)-.94, 2.82-abs(x)), y+.94)
    j = np.flatnonzero(np.isin(g.edge,[3,7,9,11]))
    return dict(score=Score(), hero=Hero("voice",310,760), i=i, u=u.astype(np.float32),
                side=np.sign(x).astype(np.float32), front=z>0, lane=np.sign(abs(z)-.91).astype(np.float32),
                j=j, depth=g.z[j], high=g.y[j]>0, flank=np.sign(g.x[j]),
                clock=0., step=9., knee=9., snap=9., leg=1, count=0, pitch=.5, peel=0., bar=0)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(clock=0., step=9., knee=9., snap=9., count=0, peel=0., bar=0, hero=Hero("voice",310,760))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    t = v["clock"]
    if s.drop:
        v.update(bar=e.beats,leg=1)
    n = e.beats-v["bar"]
    bloom = np.clip((11-s.since)/2,0,1)
    drive = max(s.drive,bloom)
    v["knee"] = 0 if e.kick or s.drop else v["knee"]+b
    v["snap"] = 0 if e.snap else v["snap"]+b
    v["step"] += b
    if h.note or f.pad["jete"].pressed or s.drop:
        v.update(step=0.,pitch=h.pitch,count=v["count"]+1)
        if v["count"] % (2 if n//8%2 else 3)==0 or s.drop:
            v["leg"] *= -1
    exposed = s.drops>0 and (s.since<15 or s.storm>.58 and s.calm<5 and
                              (not f.track or not f.track.phrase or f.track.phrase.kind=="chorus"))
    if f.pad["inside"].active:
        exposed = not exposed
    v["peel"] += (float(exposed)-v["peel"])*(1-np.exp(-b/(.17 if exposed else 2)))
    peel = v["peel"]
    i,u,side,front = v["i"],v["u"],v["side"],v["front"]
    lead = side == v["leg"]
    echo = min(1.,t/24)*(.28+.42*drive)
    weight = np.where(lead,1.,max(echo,bloom)).astype(np.float32) * np.where(front,1.,.36+.14*drive).astype(np.float32)
    raw = np.where(front,peel,1-peel).astype(np.float32)
    note = max(h.level,.98*np.exp(-v["step"]/.48))
    # A call and a trailing foot. After the second reveal they trade
    # the weight at the top of each jump.
    a = np.clip((v["step"]-(~lead)*np.float32(.36))/(1.45-.55*drive),0,1)
    arc = 4*a*(1-a)
    if s.drops>=2 and exposed:
        arc = .32*arc+.94*(.5+.5*side*np.sin(np.pi*s.since/2))
    lift = arc*(.32+.62*v["pitch"]+.23*drive)*f.knob["leap"]
    pressure = np.exp(-v["knee"]/.38)
    shake = raw*(.018+.08*pressure+.042*e.rumble)*np.sin(13*t+side*2+v["lane"])
    d = u-lift+shake
    shoe = (d>-.17-.2*pressure)&(d<.89+.23*h.level)
    # Five unequal toes squeeze down into the box on a kick.
    toes = (d+.32+.08*pressure)/(.257-.048*pressure)
    tape = (toes%1 < .13)&(toes>=0)&(toes<5)
    flesh = (toes>=0)&(toes<5)&(toes%1>.42)
    hot = .66+.32*e.rumble+.32*bloom
    silk = shoe*(1-raw)*(.57+.17*drive+.18*note)
    pain = raw*flesh*hot
    gleam = np.clip(1-abs(d-.14-.56*v["pitch"])*6,0,1)*note
    # Two strips cross, winding higher as the voice sustains. Snare
    # tugs the free ends over the top, then lets the bow unwind.
    pull = np.exp(-v["snap"]/.53)
    ankle = u-.53*lift-.24*h.shine
    fold = 2.23*ankle+.16*np.sin(t*.76)+v["lane"]*(.14+.34*pull)*side
    lace = (ankle>1.)&(ankle<2.11+.59*note+.32*pull)&(abs(fold-np.rint(fold))<.143*f.knob["binding"])
    pink = silk+lace*(.46+.31*drive)*(1-raw)
    red = pain+lace*raw*(.55+.4*pull)
    heel = (u<-.12)&(abs(u+.2+.64*min(1,v["knee"]*1.3))<.13+.21*drive)
    print_ = heel*max(0,1-v["knee"])*1.6+(u<-.13)*(u>-.34-.46*e.rumble)*(.36+.38*drive)
    light = s.light*(.19+.81*np.clip(s.togo/8,0,1))
    power = weight*light*(.83+.38*bloom)
    rgb[i] += (pink*power)[:,None]*c["satin"]+(red*power)[:,None]*c["ache"]
    rgb[i] += (print_*power)[:,None]*(c["bruise"]+peel*c["ache"]*.72)
    shine = gleam+.64*raw*tape+lace*(.16+.55*pull+.38*note)
    rgb[i] += (shine*weight*s.hero_light)[:,None]*c["silk"]
    # Side view of the turnover. The ribbons slip back, the bruising
    # comes forward along the sole in a wedge.
    j,z = v["j"],v["depth"]
    edge = 1-2*peel
    loose = abs(z-edge+.56*np.sin(.62*t+v["flank"])-pull*.66)
    sole = abs(z-.43*np.sin(.45*t)*v["flank"])
    hem = np.where(v["high"],loose<.23+.23*drive,sole<.18+.39*e.rumble+.21*bloom)
    rgb[j] += (hem*light*(.38+.28*drive+.26*bloom))[:,None]*np.where((z>edge)[:,None],c["ache"],c["satin"])
    rgb *= min(1.,.25+f.energy*3.5)
