"""A fountain pen hesitates above a dotted line. Each horn note dips the
nib farther down the margin, leaving a bead of wet violet ink. The first
bass drop signs the page in one long loop and turns the dots copper.
The quieter reply signs backwards. Two pens race to countersign the last
page, meeting on the brow, and the last strokes dry to pinpricks."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "All Yours - S.P.Y Remix", "artist": "Submotion Orchestra",
        "bpm": 175.0, "seconds": 367}
SWATCHES = {"paper": "#afa9ba", "ink": "#4210ed", "wet": "#a32bff",
            "nib": "#ffdeff", "copper": "#ff7324"}
KNOBS = {"pressure": Knob(1., .48, 1.6), "drying": Knob(1., .45, 1.45)}
PADS = {"initial": Pad("fire", "wet"), "countersign": Pad("hold", "copper")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    face = np.flatnonzero(abs(z)>.81)
    # The paper folds at each corner. From lower left the nib follows
    # the baseline, right margin, header and left margin, in that order.
    d = np.where(abs(x)>abs(y), np.where(x>0,1.5+.5*y,3.5-.5*y),
                 np.where(y<0,.5+.5*x,2.5-.5*x))[face]
    side = np.flatnonzero(abs(z)<=.81)
    return dict(hero=Hero("lead", 330, 980), score=Score(), u=d, i=face,
                front=z[face]>0, lane=cube.normals[face,2].astype(np.float32),
                j=side, depth=(1-z[side])*.5, high=y[side]>0, right=x[side]>0,
                dots=(d<1)&(abs(10*d-.5-np.rint(10*d-.5))<.206),
                clock=0., page=0, signed=False, travel=0., spur=0., tap=8., pitch=.5,
                down=9., snap=9., flick=1, count=0, base=0, low=0., mark=99.)


def wrap(u):
    return u-4*np.rint(.25*u)


def stamp(rgb, i, col, level):
    j = np.flatnonzero(level>.006)
    rgb[i[j]] += col * level[j,None].astype(np.float32)


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("lead",330,980),clock=0.,page=0,signed=False,travel=0.,
                 spur=0.,tap=8.,down=9.,snap=9.,base=0,low=0.,mark=99.)
    h = a["hero"]
    s = a["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    for k in ("clock","tap","down","snap","mark"):
        a[k] += dt
    if s.drop:
        a["page"] = s.drops
        if f.track and f.track.phrase:
            phrases = f.track.phrases
            a["page"] = max(s.drops, sum(p.kind=="chorus" and
                (not k or phrases[k-1].kind!="chorus") for k,p in enumerate(phrases)
                if p.time <= (f.track.elapsed or 0)+.2*s.span))
        a.update(signed=True,travel=0.,base=e.beats,down=0.,tap=0.,spur=0.)
    if (s.calm>7 and s.since>20) or s.togo<8:
        a["signed"] = False
    if f.pad["initial"].pressed:
        a.update(mark=0.,tap=0.)
    if e.kick:
        a["down"] = 0.
    if e.snap:
        a["snap"] = 0.
        a["flick"] *= -1
    if h.note or (h.on and abs(h.pitch-a["pitch"])>.16 and a["tap"]>.23):
        a.update(tap=0.,pitch=h.pitch,count=a["count"]+1)
        a["spur"] += .12+.24*h.pitch
    a["low"] += (e.rumble-a["low"])*(1-np.exp(-dt/.21))
    n = e.beats-a["base"]
    clock, low, nib = a["clock"], a["low"], a["tap"]
    kick = np.exp(-a["down"]/.42)
    voice = max(np.exp(-nib/.48), .72*h.level)
    hit = min(1.,max(0.,(12-s.since)/3))
    go = max(hit,s.drive)
    act = n//32%4
    if not a["page"] and a["mark"]>=5:
        go *= .52
    reverse = a["page"]%2 == 0
    two = f.pad["countersign"].held or (a["page"]>=3 and act!=2)
    sign = a["signed"] or a["mark"]<5
    pressure = f.knob["pressure"]
    dry = f.knob["drying"]
    i, u, front = a["i"], a["u"], a["front"]
    depth = np.where(front,1.,.038+.039*go+.068*hit).astype(np.float32)
    wide = .075+.07*low
    # Kicks stamp a copper seal at the foot of the paper, then squeeze
    # it into two lobes. The snare flicks a stroke over the opposite edge.
    line = abs(wrap(u-.5))
    seal = abs(line-.54*min(1.,a["down"]*1.68))
    press = np.clip((.17+.085*go-seal)*32,0,1)*max(0.,1-a["down"])*go
    stamp(rgb,i,c["copper"],press*depth)
    flick = a["flick"]*(1 if n//16%2 else -1)
    slash = abs(wrap(u-2.5)-flick*(.68-1.65*a["snap"]))
    cut = np.clip((.18-slash)*19,0,1)*max(0.,1-a["snap"])*(.19+.81*go)
    stamp(rgb,i,c["wet"],cut*depth)

    # A small upstroke on one side rail for each dip. Bass fills the
    # reservoir from the front, interrupted by dark bands of trapped air.
    j, z = a["j"],a["depth"]
    rising = a["high"] == bool(n//8%2)
    air = abs(4*z-low-.28*np.sin(clock*.91)-np.rint(4*z-low-.28*np.sin(clock*.91)))
    blot = (z < .28+.56*low+.12*hit)*(air>.17)
    stamp(rgb,j,c["ink"],blot*(.075+.40*go)*(.18+.82*rising))
    skip = abs(z-(a["snap"]*1.36))
    stamp(rgb,j,c["copper"],(skip<.17)*go*(a["right"]==(flick>0)))
    stamp(rgb,j,c["wet"],(abs(z-.15-nib*.64)<wide)*(.3+.56*voice)*~a["high"])
    rgb *= 1-.26*voice

    if sign:
        # Pressure and little reversals turn a continuous stroke into script.
        # The join is back on the first dot exactly four beats after release.
        pull = a["spur"]*(1-np.exp(-dt/.17))
        a["spur"] = max(0., min(1.,a["spur"]-pull))
        if s.since<4:
            a["travel"] = s.since
        else:
            a["travel"] += dt*((.29,.42,.20,.51)[act]+.24*low+.23*kick)+pull
        travel = a["travel"]
        if a["mark"]<5:
            travel = a["mark"]
        way = -1 if reverse else 1
        nib_at = travel+.11*np.sin(travel*np.pi*2)
        if act==2 and not hit:
            nib_at = 1.82*abs(np.sin(travel*1.28))
            way *= 1 if np.sin(travel*1.28)>0 else -1
        reach = (.96+.58*low+.30*go+.45*hit)*dry*(.64 if two else 1.)
        reach = min(reach, travel+.16)
        for p in range(2 if two else 1):
            side = way*(1-2*p)
            pos = (.96 if reverse else .04)+side*nib_at
            back = side*(pos-u)+.036*a["lane"]
            lag = back-4*np.floor(back*.25)
            curl = abs(wrap(back))
            # Narrow return strokes leave breaks in the wet downstrokes.
            broad = np.sin(9.42*u+.8*travel+.5*a["lane"])
            window = np.clip((reach-lag)*5,0,1)*(1-.65*lag/max(.1,reach))
            stroke = window*(broad>-.42-.22*low-.28*hit)*depth
            ink = c["ink"] if not p else c["copper"]
            stamp(rgb,i,ink,stroke*(.75+.3*hit+.28*low))
            stamp(rgb,i,c["wet"],(lag<min(reach,(.33+.22*kick)*pressure))*depth*.78)
            stamp(rgb,i,c["nib"],(curl<(.065+.075*voice)*pressure)*depth*(.66+.44*voice))
        crossed = (u if not reverse else 1-u) < travel
        if two:
            crossed |= (1-u)<travel
    else:
        # Hover at the left margin, plunge to the line, lift without
        # signing. Pitch sets how far it lifts. An answering nib appears
        # across the page with the drums.
        lift = min(1.,abs(nib-.24)*2.6)
        height = (.32+.52*a["pitch"])*lift+.07*np.sin(clock*.76)
        lead = wrap(u+height-.045)
        body = ((lead<0)&(lead>-.53-.18*low))*(.5+.5*np.cos(lead*7))
        stamp(rgb,i,c["ink"],body*depth)
        stamp(rgb,i,c["wet"],(abs(lead)<.19*pressure)*depth*.8)
        stamp(rgb,i,c["nib"],(abs(lead)<.082*pressure)*depth*(.52+.52*voice))
        reply = abs(wrap(u-1.08-.64*low))
        stamp(rgb,i,c["wet"],(reply<.24+.13*kick)*go*depth*.76)
        stain = abs(wrap(u-.04))<.074+.15*low
        stamp(rgb,i,c["ink"],stain*depth*.6)
        crossed = np.zeros_like(u, dtype=bool)
    rgb *= s.light*(.25+.75*min(1.,s.togo/8))
    dots = a["dots"]
    rgb[i[dots]] = np.where(crossed[dots,None],
                             c["copper"],c["paper"]*.58)*depth[dots,None]*s.hero_light
    rgb *= (.24+.76*min(1.,3*f.energy))*(.72+.26*go+.27*hit)
