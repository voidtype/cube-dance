"""Behind the Moon, a satellite stores the singer's voice as a string of
green bars along a violet crescent. The horns close in until the signal
disappears. The satellite clears the limb on the drop and transmits the
last eight beats in four. On the next pass a second horn answers in reverse.
The bass rocks the shadow and the break sends shock fronts down the links."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Satellite (Original Mix)", "artist":"Dimension & Alison Wonderland", "bpm":172.0, "seconds":205}
SWATCHES = {"umbra":"#4a11aa","moon":"#862fff","ice":"#d2baff","radio":"#91ff06","hot":"#edffb1"}
KNOBS = {"Orbit":Knob(1.,.25,2.), "Bandwidth":Knob(1.,.45,1.55)}
PADS = {"Transmit":Pad("fire","radio"), "Retrograde":Pad("toggle","moon")}
TAU = 2*np.pi


def setup(cube):
    x,y,z = cube.xyz.T
    # Angular distance around the front, measured in beats of storage.
    # Lines on the inside chord fall into shadow before the outer rim.
    i = np.flatnonzero((z>.94)&((z>1.13) | cube.diagonals | (~cube.corners & (np.maximum(np.abs(x),np.abs(y))>1.17))))
    a = np.arctan2(y[i],x[i])*(8/TAU)
    j = np.flatnonzero((np.abs(z)<.96)&cube.rails)
    k = np.flatnonzero((z<-.96)&(cube.diagonals|(cube.posts & (z<-1.16))))
    return dict(hero=Hero("voice",305,1030),score=Score(),face=i,angle=a,
                outer=(np.maximum(np.abs(x[i]),np.abs(y[i]))>1.17),
                diagonal=cube.diagonals[i], radius=np.hypot(x[i],y[i]),
                near=z[i]>1.16, link=j, depth=(1-z[j])*.5, high=y[j]>0,
                west=x[j]<0, back=k, echo=np.arctan2(y[k],x[k])*(8/TAU),
                now=0.,turn=0.,boost=0.,word=9.,pitch=.5,history=[],saved=[],
                transmit=99.,kick=8.,snap=8.,low=0.,base=0,side=0,phase=0.)


def add(rgb,i,tone,light):
    hit = np.flatnonzero(light>.015)
    if hit.size:
        rgb[i[hit]] += tone*light[hit,None].astype(np.float32)


def wrap(d):
    return d-8*np.rint(d*.125)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(now=0.,turn=0.,boost=0.,word=9.,pitch=.5,history=[],saved=[],
                 transmit=99.,kick=8.,snap=8.,low=0.,base=0,side=0,phase=0.,
                 hero=Hero("voice",305,1030))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    for name in ("now","word","kick","snap","transmit"):
        v[name] += b
    if e.kick or s.drop:
        v["kick"] = 0.
    if e.snap:
        v["snap"],v["side"] = 0.,1-v["side"]
    v["low"] += (min(1.,e.rumble)-v["low"])*(1-np.exp(-b/.13))
    bass = v["low"]
    # Store note onsets, including the gaps, on a rolling eight-beat tape.
    now = v["now"]
    v["history"] = [(t,p) for t,p in v["history"] if now-t<8]
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.165 and v["word"]>.29):
        v.update(word=0.,pitch=h.pitch,boost=v["boost"]+.13+.16*h.pitch)
        v["history"].append((now,h.pitch))
    if s.drop:
        v.update(base=e.beats,turn=1.,side=0)
    n = e.beats-v["base"]
    mirror = (n//8)%2
    act = (s.scene+max(0,s.drops-1))%3
    if s.drop or f.pad["Transmit"].pressed or (s.drive>.6 and e.beat and n%16==0 and v["transmit"]>12):
        v["saved"] = [(8+t-now,p) for t,p in v["history"]]
        v["transmit"] = 0.
    age = v["transmit"]
    burst = max(0.,min(1.,(6-age)*.5))
    launch = max(0.,min(1.,(11-s.since)/3))
    go = max(s.drive,launch)
    direction = -1 if (n//16%2) ^ f.pad["Retrograde"].active else 1
    push = v["boost"]*(1-np.exp(-b/.23))
    v["boost"] -= push
    v["turn"] += direction*(b*(.09+.22*go+.32*launch)+push)*f.knob["Orbit"]
    v["phase"] += b*(.32+.8*bass)
    build = max(0.,1-s.togo/16)
    opening = (1-build)*(.69+.46*go+.74*bass+.15*launch)
    if act==2:
        opening += .34*np.sin(v["phase"])
    opening = max(.12,opening)
    pivot = v["turn"]+.44*np.sin(v["phase"]*.75)
    i,a = v["face"],v["angle"]
    u = wrap(a-pivot)
    r = np.abs(u)
    # Viewed from Earth the dark disc bites into the lit one at an angle.
    # Lit truss chords change from three deep to one at the tips.
    rim = opening-r+.47*(v["radius"]-1.3)
    limb = (rim>0)&(v["outer"] | (rim>.73) | v["diagonal"])
    edge = np.clip((.12-np.abs(rim))*20,0,1)
    rock = .49+.23*np.cos(5.5*a-v["phase"])+.16*v["near"]
    add(rgb,i,c["moon"],limb*rock*(.7+.31*go))
    add(rgb,i,c["ice"],edge*(.49+.44*bass))
    # The kick punches a second pair of arcs outwards on the unlit side.
    # A snare shears off the tip and sends it the other way.
    k,snap = v["kick"],v["snap"]
    if k<1.15:
        shock = np.abs(r-3.92*min(1.,k/.94))
        add(rgb,i,c["moon"],(shock<.37)*go*min(1.,(1.15-k)*2))
        add(rgb,i,c["ice"],(shock<.076)*go*.68)
    if snap<1.1:
        tip = (opening+3.1*snap)*(1-2*v["side"])
        shard = np.abs(wrap(u-tip))
        add(rgb,i,c["radio"],(shard<.37)*go*min(1.,(1.1-snap)*2))
    # Side rails are the uplink and downlink. Each snare swaps the pair.
    j,d = v["link"],v["depth"]
    pair = v["high"] ^ v["west"] ^ bool(v["side"])
    tx = np.abs(d-1.38*snap)
    rx = np.abs(d-1+1.17*k)
    add(rgb,j,c["radio"],pair*(tx<.23)*(.28+.72*go))
    add(rgb,j,c["moon"],(~pair)*(rx<.27)*(.33+.66*go))
    if burst:
        bit = np.abs(np.sin(9*d+3.14*age))<.58
        add(rgb,j,c["ice"],bit*burst*.75)
    # Behind the Moon, the distant image lags and turns the other way.
    j = v["back"]
    shadow = np.abs(wrap(v["echo"]+pivot-.5))
    add(rgb,j,c["umbra"],(shadow<opening)*(.34+.53*go))
    add(rgb,j,c["radio"],(np.abs(shadow-opening)<.21)*go*.56)
    rgb *= s.light*(1-.85*build)
    # A tapered bar for each stored syllable. In eclipse they stack
    # at one horn. In transmission their original spacing is restored.
    sign = -1 if mirror else 1
    width = f.knob["Bandwidth"]
    msg = np.zeros_like(a)
    if burst:
        for offset,pitch in v["saved"]:
            delta = age*2-offset
            if s.drops>1 and mirror:
                delta = age*2-8+offset
            if -.22<delta<4.4:
                gap = np.abs(wrap(u-sign*(opening+delta)))
                if act==2:
                    gap = np.minimum(gap,np.abs(wrap(u+sign*(opening+delta))))
                mark = (gap<(.082+.113*pitch)*width)*max(.24,1-delta*.17)
                np.maximum(msg,mark,out=msg)
            if s.drops>1:
                reverse = age*2-8+offset
                if -.22<reverse<4.4:
                    gap = np.abs(wrap(u+sign*(opening+reverse)))
                    np.maximum(msg,(gap<.155*width)*max(.24,1-reverse*.17),out=msg)
    if not burst or age>4.5:
        for index,(t,pitch) in enumerate(reversed(v["history"][-6:])):
            gap = np.abs(wrap(u-sign*(opening+.43*index)))
            strength = (.68-.074*index)*max(0.,1-(now-t)*.16)
            np.maximum(msg,(gap<(.088+.081*pitch)*width)*strength,out=msg)
    if launch:
        # A pair of flank panels springs apart on acquisition.
        wing = np.abs(r-(3.76-.85*min(1.,s.since/2)))
        add(rgb,i,c["moon"],(wing<.47)*launch*.87)
        add(rgb,i,c["radio"],(wing<.18)*launch*.92)
    strength = max(h.level,np.exp(-v["word"]/.38))
    craft = np.abs(wrap(u-sign*opening))
    packet = (craft<.19+.26*v["pitch"])*(.64+.36*strength)
    # The receiver blanks the underlying moonlight around the carrier.
    quiet = (craft<.44+.26*v["pitch"]) | (msg>.04)
    rgb[i[quiet]] *= .085
    add(rgb,i,c["radio"],np.maximum(msg,packet)*s.hero_light)
    add(rgb,i,c["hot"],(craft<.11+.11*strength)*strength*s.hero_light)
    rgb *= min(1.,.16+3.6*f.energy)
