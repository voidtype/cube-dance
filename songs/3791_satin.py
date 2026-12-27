"""Five rose-gold fingertips behind black satin. Each chord presses another
dimple into the cloth. Bass spreads the hand, a kick draws in the wrist,
and the index strokes down a post, leaving a faint impression that heals.
The palm pushes through and holds for a bar. The satin snaps back through
the cube in two folds. The next hand comes in sideways, thumb underneath."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Marvins Touch (Original Mix)", "artist": "T.Markakis", "bpm": 121.0, "seconds": 333}
SWATCHES = {"rose": "#ff3a62", "gold": "#ffcfaf", "copper": "#ef4825",
            "satin": "#30138f", "silk": "#8551fc"}
KNOBS = {"Spread": Knob(1,.63,1.28), "Memory": Knob(1,.22,2.5)}
PADS = {"Palm": Pad("fire","copper"), "Trace": Pad("hold","gold")}
RES = 512
FAN = np.array([-2.25,-1.16,-.18,.87,2.36],np.float32)
PACE = np.array([.39,.54,.63,.46,.32],np.float32)


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    front = (z>.85)&(cube.corners|cube.posts|(abs(x)<abs(z)))
    back = (z<-.85)&(cube.corners|cube.posts|(abs(x)<abs(z)))
    i = np.flatnonzero(front)
    # A continuous bolt of cloth pinned round the face, zero at the crown.
    r = np.maximum(abs(x),abs(y))
    u = np.where(abs(x)>abs(y),np.sign(x)*(2-y/r),np.where(y>0,x/r,4-x/r))
    cell = np.rint(u*RES/8).astype(int)%RES
    grid = np.arange(RES,dtype=np.float32)*(8/RES)
    j = np.flatnonzero(~(front|back))
    k = np.flatnonzero(back)
    return dict(score=Score(),h=Hero("stab",305,960),front=i,cell=cell[i],grid=grid,
                bias=((r[i]>1)*.068+(z[i]>1)*.038).astype(np.float32),
                imprint=np.zeros(RES,np.float32), tips=FAN.copy(), press=np.zeros(5,np.float32),
                side=j, depth=1-z[j], twist=np.sign(y[j]*x[j]), rear=k, across=x[k], y=y[k],
                wave=(y[k]+.32*x[k]).astype(np.float32), u=u[i], tick=0., beat=99., slap=99.,
                age=99., drag=99., start=0, turn=0, last=2, tap=0, tension=0., stroke=1)


def ridge(x,r):
    return np.clip(.5+(r-abs(x))*24,0,1)


def arc(x):
    return abs(x-8*np.rint(x/8))


def ink(rgb,i,c,a):
    lit = np.flatnonzero(a>.008)
    rgb[i[lit]] += c*a[lit,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v["imprint"].fill(0)
        v["press"].fill(0)
        v.update(tick=0.,beat=99.,slap=99.,age=99.,drag=99.,start=0,turn=0,tap=0,
                 tension=0.,h=Hero("stab",305,960))
        v["tips"][:] = FAN
    h = v["h"]
    s = v["score"].follow(f,h)
    e, b = s.ear,f.dt/s.span
    for key in ("tick","beat","slap","age","drag"):
        v[key] += b
    if e.kick or s.drop:
        v["beat"] = 0.
    if e.snap:
        v["slap"] = 0.
    if s.drop or f.pad["Palm"].pressed:
        v.update(age=0.,start=e.beats,turn=v["turn"]+1)
        if s.drop and f.track and f.track.phrase:
            ph = f.track.phrases
            v["turn"] = max(s.drops,sum(p.kind=="chorus" and (not n or ph[n-1].kind!="chorus")
                                        for n,p in enumerate(ph) if p.time <= (f.track.elapsed or 0)+.15*s.span))
        v["imprint"].fill(0)
        v["press"][:] = 1.
    t,k,a,age = v["tick"],v["beat"],v["slap"],v["age"]
    n = e.beats-v["start"]
    act,mirror = (n//32+v["turn"])%4, -1 if n//16%2 else 1
    second = v["turn"]>0 and v["turn"]%2==0
    palm = min(1.,max(0.,(4.26-age)*4))
    release = age-4
    big = min(1.,max(0.,(11-age)/3))
    go = max(s.drive,big)
    low = min(1.,max(e.rumble,f.audio.bass))
    v["tension"] += (low-v["tension"])*(1-np.exp(-b/.16))
    low = v["tension"]
    shade = .21+.79*min(1.,max(0.,s.togo/8))
    live = s.light*shade
    # A new chord plants a different finger. The accented finger lingers
    # after the chord leaves, while the old indentation slowly fills in.
    press = v["press"]
    press *= np.exp(-b/.53)
    if h.note:
        v["tap"] += 1
        finger = int(np.clip(h.pitch*5,0,4))
        if finger==v["last"]:
            finger = (finger+(1 if n//8%2 else 3))%5
        v["last"] = finger
        press[finger] = 1.25
    if h.on:
        press[v["last"]] = max(press[v["last"]],h.level*.68)
    if (e.snap and n%8>=5 and v["drag"]>5) or f.pad["Trace"].pressed:
        v.update(drag=0.,stroke=mirror)
    if f.pad["Trace"].held and v["drag"]>3.5:
        v["drag"] = 0.
    # Folding along the grain. The snare tugs opposite corners in pairs.
    i = v["side"]
    d, polarity = v["depth"],v["twist"]
    shear = .23*polarity*np.sin(t*.66)+.16*low
    fold = d-.35-shear
    out = polarity*mirror>0
    ink(rgb,i,c["satin"],ridge(fold,.07+.14*low)*(.34+.63*go)*out)
    slap = d-2.55*a+.14*polarity*mirror
    ink(rgb,i,c["silk"],ridge(slap,.23)*max(0.,1.-a*.95)*go*(~out))
    if 0<=release<3:
        roll = d-release*1.63
        ink(rgb,i,c["rose"],ridge(roll,.44))
        ink(rgb,i,c["gold"],ridge(roll,.09))
        ink(rgb,i,c["silk"],ridge(roll+.94,.24))
    # Rear seam, caught only where the fabric is steep enough to shine.
    i = v["rear"]
    y,x = v["y"],v["across"]
    seam = v["wave"]-.54*np.sin(t*.59+2*x)
    ink(rgb,i,c["satin"],ridge(seam,.10+.13*low)*go*.76*(x*mirror>0))
    if 1<release<4.6:
        curl = abs(x if second else y)-1.14+1.1*(release-1.15)
        ink(rgb,i,c["copper"],ridge(curl,.34))
        ink(rgb,i,c["rose"],ridge(curl-1.04,.23))
    rgb *= live
    # A fan which can curl in, sweep sideways or fold thumb over palm.
    spread = (.55+.34*low+.17*go)*f.knob["Spread"]
    fan = FAN*spread
    sway = .25*np.sin(t*PACE+FAN)+.13*mirror*np.cos(.35*t)
    if act==1:
        sway += .46*np.sin(t*.39)
    elif act==2:
        fan = fan*.76+.28*np.sin(t*.37+FAN)
        sway += .72*mirror
    elif act==3:
        sway += .46*np.cos(t*.78)*np.sign(FAN)
    dest = fan+sway
    if n//8%2:
        dest = -dest[::-1].copy()
    if v["drag"]<3.5:
        finger = 3 if v["stroke"]>0 else 1
        dest[finger] = v["stroke"]*(.94+1.92*min(1.,v["drag"]/3)**1.5)
        press[finger] = max(press[finger],.93)
    if palm:
        dest = FAN*(.99+.06*e.thump)
    angle = (2 if second else 0)*big
    dest += angle
    tips = v["tips"]
    tips += (dest-tips)*(1-np.exp(-b/(.045 if palm else .22)))
    grid, memory = v["grid"],v["imprint"]
    dist = grid[:,None]-tips
    dist = arc(dist)
    sizes = .125+.072*press+.025*go+.052*palm
    hit = ridge(dist,sizes)
    hollow = ridge(dist,sizes*.44)
    lips = (hit-.66*hollow)*(.46+.55*press+.23*go)
    memory *= np.exp(-b/(.87*f.knob["Memory"]))
    np.maximum(memory,lips.max(axis=1),out=memory)
    i,cell = v["front"],v["cell"]
    u = v["u"]-angle
    # Both sides of the wrist pull together with the kick. The palm holds
    # the cloth between fingers in copper, with a dark crease along its edge.
    wrist = arc(u-4)
    squeeze = min(1.,k*1.65)
    cuff = ridge(wrist-1.19+.98*squeeze,.19+.062*low)
    ink(rgb,i,c["rose"],cuff*go*max(0.,1.-k)*live)
    ink(rgb,i,c["satin"],ridge(wrist-.32,.075+.16*low)*(.41+.53*go)*live)
    if palm:
        edge = arc(u)-v["bias"]
        palmprint = ridge(edge,2.58)*(1-ridge(edge-1.65,.22))*(1-ridge(edge-.49,.11))
        ink(rgb,i,c["copper"],(palmprint*.69+ridge(wrist,.73)*.83)*palm*live)
    if 0<=release<1.25:
        ink(rgb,i,c["silk"],ridge(wrist-3.6*release,.44)*live)
    # Long violet dimples underneath the five pink lips. A ripple crosses
    # the front every clap, then disappears into the folds at the sides.
    ink(rgb,i,c["satin"],memory[cell]*live*.62)
    pull = arc(u-1.6*mirror)
    ink(rgb,i,c["silk"],ridge(pull-a*4,.21)*go*max(0.,1-a)*live)
    strength = s.hero_light*(.48+.52*shade)
    ink(rgb,i,c["rose"],lips.max(axis=1)[cell]*strength)
    glint = (hollow*(.28+.82*press+.46*palm)).max(axis=1)
    ink(rgb,i,c["gold"],glint[cell]*strength)
    rgb *= min(1.,.15+3*f.energy)
