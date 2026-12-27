"""Design: 2: 3. Follow the shadows of a pen in empty space. Its horizontal
swing writes twice along the rails for every three passes up the posts.
The ink slips out of register, each clear tone pinning a pale pair of marks
at the pen's coordinates. At the chorus the drawing locks. A coral pen tipped
on its side writes the reciprocal on the returns, then sews through the blue."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Design: 2: 3", "artist": "Sweet Trip", "bpm": 127.0, "seconds": 377}
SWATCHES = {"ink": "#1943fc", "nib": "#91eaff", "blot": "#5353ff", "coral": "#ff533d", "silk": "#ffdacf"}
KNOBS = {"drift": Knob(1.,0.,2.4), "memory": Knob(1.,.48,1.6)}
PADS = {"register": Pad("hold","nib"), "overprint": Pad("fire","coral")}
PAPER = 160
TAU = np.pi*2


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    lines = []
    for axis,u,other,mask in (
            (0,x,y,(~cube.posts & (z>.73))),
            (1,y,x,(cube.posts & (z>.73))),
            (2,z,x,cube.rails & (abs(x)>.74)),
            (3,y,x,cube.posts & (z<0))):
        i = np.flatnonzero(mask)
        d = u[i]
        lines.append((i,d,np.sign(other[i]),np.clip(((d+1)*PAPER/2).astype(int),0,PAPER-1),
                      cube.diagonals[i],y[i]>0))
    return dict(score=Score(), pen=Hero("lead",330,905), lines=lines, phase=0., drift=0.,
                trace=np.zeros((4,PAPER),np.float32), bins=np.linspace(-1,1,PAPER,dtype=np.float32),
                pins=np.zeros(4), hold=9., pitch=.5, slip=0., jump=0., k=9., crack=9., bar=0,
                low=.0, copy=9., chorus=False, locked=999., ink=0.)


def paint(rgb,i,w,tone):
    j = np.flatnonzero(w>.012)
    a = w[j].astype(np.float32)
    rows = i[j]
    for channel in range(3):
        rgb[rows,channel] += a*tone[channel]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v["trace"].fill(0.)
        v["pins"].fill(0.)
        v.update(pen=Hero("lead",330,905), hold=9., k=9., crack=9., copy=9., bar=0, chorus=False,
                 locked=999., ink=0., phase=0., drift=0., slip=0., jump=0., low=0.)
    h = v["pen"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["bar"] += e.beat
    chorus = bool(f.track and f.track.phrase and f.track.phrase.kind=="chorus")
    landing = (chorus and not v["chorus"] and f.energy>.045) or (s.drop and v["locked"]>16)
    v["chorus"] = chorus
    v["locked"] = 0. if landing else v["locked"]+b
    if landing:
        v.update(bar=0, phase=0., slip=0., jump=0.)
        v["trace"].fill(0.)
    if f.pad["overprint"].pressed:
        v["copy"] = 0.
    v["copy"] += b
    n = v["bar"]
    block, flip = n//32%4, n//8%2
    fixed = v["locked"]<16 or f.pad["register"].held
    storm = max(float(v["locked"]<10),s.storm if s.drops else 0.)
    lock = max(float(fixed),min(1.,(20-s.togo)/16) if s.togo<20 else 0.)
    echo = max(storm,max(0.,min(1.,4-v["copy"])))
    # The middle instrumental verses carry plenty of treble but very little kick.
    v["ink"] += (min(1.,2.25*f.energy)-v["ink"])*(1-np.exp(-b/2))
    go = max(s.drive, .68*v["ink"], echo)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.20))
    bass = v["low"]
    v["k"] = 0. if e.kick or landing else v["k"]+b
    v["crack"] = 0. if e.snap else v["crack"]+b
    v["hold"] += b
    hit = h.note or (h.on and v["hold"]>.38 and abs(h.pitch-v["pitch"])>.14)
    if hit:
        v["hold"],v["pitch"] = 0.,h.pitch
        v["jump"] += .07+.09*h.pitch
    impulse = v["jump"]*(1-np.exp(-b/.22))
    v["jump"] -= impulse
    speed = .054+.043*go+.028*echo
    v["phase"] += TAU*b*speed + impulse*(1-lock)
    v["drift"] += (.041+.022*bass)*b*f.knob["drift"]
    # Pull the drifting relative phase onto the nearest turn without rewinding.
    target = (1-lock)*1.5*np.sin(v["drift"])
    v["slip"] += (target-v["slip"])*(1-np.exp(-b/.42))
    t,delta = v["phase"],v["slip"]
    twist = -.5 if block==2 else .5
    X,Y = np.sin(2*t+delta),np.sin(3*t+.36)
    Z,W = np.sin(3*t-delta+.36),np.sin(2*t+twist*delta)
    pen = (.93*X,.82*Y,.82*Z,.81*W)
    if hit or landing:
        v["pins"][:] = pen
    # Each line is a strip of photographic paper. An older exposure can
    # cross a new one and brighten again, even after the pen has turned.
    table = v["trace"]
    table *= np.exp(-b/((.255+.055*echo)*f.knob["memory"]))
    for axis,(i,u,sign,j,diag,top) in enumerate(v["lines"]):
        p = pen[axis]
        dist = abs(u-p)
        nib = np.clip((.124+.036*bass-dist)*24,0,1)
        trail = table[axis]
        np.maximum(trail,np.clip((.15-abs(v["bins"]-p))*12,0,1),out=trail)
        rear = axis>=2
        other = (Y,X,W,Z)[axis]
        # Switch which impression lies over the other every two bars.
        strong = sign*other*(1-2*flip)>0
        shadow = np.where(strong,1.,.28+.34*go)
        if rear:
            depth = (.09+.30*go+.55*echo) if axis==2 else (.025+.075*go+.54*echo)
            if axis==3 and echo<.12:
                continue
            if axis==2:
                shadow *= np.where(top == bool(n//16%2),1.,.49)
        else:
            depth = 1.
        blue = c["ink"] if block!=3 else c["blot"]
        hue = c["coral"] if rear or (echo>.6 and axis==1 and not flip) else blue
        tone = c["silk"] if rear else c["nib"]
        mark = np.maximum(nib, .76*trail[j])
        # Kick splits the horizontal image in two. Snare tears the vertical
        # impression sideways onto the other post, with its polarity reversed.
        if axis==0:
            r = min(1.,v["k"]*1.62)
            mark = np.maximum(mark,(abs(abs(u-p)-r)<.16)*(1-r*r)*go)
        elif axis==1:
            mark = np.maximum(mark,(abs(u+p)<.30)*max(0.,1-v["crack"]*1.65)*go)
        elif axis==2:
            mark = np.maximum(mark,(abs(abs(u)-.71*bass)<.125)*bass)
        paint(rgb,i,mark*shadow*depth*(.78+.38*go),hue)
        # Contact prints. At the lock the extrema of the two swings become
        # a fixed two-by-three pattern of dashes behind the moving pair.
        if echo>.08 or (not rear and block in (1,2)):
            stations = np.abs(abs(u)-(.62 if axis in (1,2) else .74))
            if axis in (0,3):
                stations = np.minimum(stations,abs(u))
            wire = (stations<.071+.048*echo) & ~diag
            paint(rgb,i,wire*(.18+.82*echo)*depth, c["coral"] if axis in (0,1,2) else c["blot"])
        # A sustained line ties the two copies together, then the knot
        # turns over. The two sweeps cross at the middle of the same bar.
        if not rear and block==3 and go>.45:
            reverse = np.clip((.115-abs(u+p))*26,0,1)
            paint(rgb,i,reverse*(~strong)*(.31+.62*h.shine),c["coral"])
        if not rear:
            # Hat on the corner cross that the pen is moving towards.
            paint(rgb,i,diag*strong*(u*X>0)*(.18+.62*e.air)*go, c["blot"])
        # Pinned at the point of attack. The moving nib escapes underneath.
        pin = abs(u-v["pins"][axis])
        punch = max(0.,1-v["hold"]/.63)
        glint = np.clip((.09+.115*punch-pin)*28,0,1)*punch
        tip = (dist<.069+.036*h.level)*(.42+.48*h.level)
        paint(rgb,i,np.maximum(glint,tip)*shadow*depth*1.1,tone)
    exposure = 1. if v["locked"]<2 else (.18+.82*min(1.,3.4*f.energy))*s.hero_light
    rgb *= exposure*(.12+.88*min(1.,max(0.,s.togo/8)))
