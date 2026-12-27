"""Five trays of syrup, blackstrap to clear spirit. The voice rocks a tray,
bass feeds the burner and each kick sends two fat bubbles up through the
valves. They hang under each tray and break through together. A clap pops
the lid. At full boil all five spill at once and the top spits white distillate
round the corner. The second boil fires from both ends into the condenser."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Booty Percolatin'", "artist": "Will Clarke/dj funk", "bpm": 124.0, "seconds": 350}
SWATCHES = {"tar":"#9a0c04", "treacle":"#ff3002", "amber":"#ff8100",
            "straw":"#ffdf38", "clear":"#fff7d4", "steam":"#fffefa"}
KNOBS = {"viscosity":Knob(1,.6,1.85), "froth":Knob(1,.5,1.5)}
PADS = {"vent":Pad("fire","steam"), "boil over":Pad("hold","amber")}


def setup(cube):
    x,y,z = cube.xyz.astype("f").T
    p = np.flatnonzero(cube.posts)
    j = np.flatnonzero(cube.corners)
    top = np.flatnonzero(cube.rails & (y>0))
    low = np.flatnonzero(cube.rails & (y<0))
    # Five weirs, each with its own resonant frequency. The three rods
    # of a post cut a curved meniscus at slightly different heights.
    level = np.clip((y[p]+1)*2.5,0,4.999)
    tray = level.astype(int)
    return dict(hero=Hero("voice",295,790),score=Score(),p=p,t=top,l=low,j=j,
                tray=tray, u=level-tray, level=level, side=np.sign(x[p]), near=z[p]>0,
                outer=(abs(x[p])>1.16) & (abs(z[p])>1.16),
                bowl=np.where(abs(x[p])>1.16,.05,-.06).astype('f'),
                foot=np.where(abs(x[low])<1.06,x[low],z[low]).astype("f"),
                fire=z[low]>.9, flank=abs(x[low])>1.06,
                left=(x[top]<0), roof=abs(x[top])<1.06, lip=z[top]>1.06,
                run=np.where(abs(x[top])<1.06,x[top],z[top]).astype('f'),
                cap=y[j]>0, face=z[j]>0, cross=cube.diagonals[j], valve=np.sign(x[j]),
                grain=cube.rng.random(len(top)).astype('f'),
                spring=np.zeros(5), speed=np.zeros(5), freq=np.array([4.1,4.9,5.8,6.3,7.6]),
                kick=9., clap=9., jet=9., age=9., pressure=0., source=1, turn=0,
                gas=[], count=0, start=0, tick=0., second=False, selected=0, tilt=1)


def light(rgb,i,tone,amount):
    k = np.flatnonzero(amount>.01)
    rgb[i[k]] += tone*amount[k,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v["gas"].clear()
        v["speed"].fill(0)
        v["spring"].fill(0)
        v.update(hero=Hero("voice",295,790),kick=9.,clap=9.,jet=9.,age=9.,pressure=0.,
                 second=False,start=0,count=0,tick=0.,source=1)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["tick"] += b
    v["pressure"] += (e.rumble-v["pressure"])*(1-np.exp(-b/.14))
    for key in ("kick","clap","jet","age"):
        v[key] += b
    if s.drop:
        v.update(start=e.beats,jet=0.,count=0,source=1,second=s.drops>=2)
        if f.track and f.track.phrase:
            v["second"] = any(q.kind=="down" and q.time<f.track.phrase.time for q in f.track.phrases)
        v["speed"][:] = 1.85
        v["gas"].clear()
    n = e.beats-v["start"]
    flip, stagger, pattern = n//8%2,n//16%2,n//32%3
    second = v["second"]
    peak = max(0., min(1.,(10-s.since)*.5))
    boil = max(peak, float(f.pad["boil over"].held),s.storm if s.drops else 0.)
    go = max(peak,s.drive,boil)
    phrase = f.track.phrase.kind if f.track and f.track.phrase else ""
    if phrase=="down" or phrase=="intro":
        go *= .28
    elif phrase=="up":
        go *= .68+.12*flip
    low,t = v["pressure"],v["tick"]
    viscosity = f.knob["viscosity"]
    if h.note:
        v["selected"] = min(4,int(h.pitch*5))
        v["tilt"] *= -1
        v["age"] = 0.
        v["speed"][v["selected"]] += v["tilt"]*2.15
    if e.kick or s.drop:
        v["kick"] = 0.
        v["count"] += 1
        first = 1 if (v["count"]+flip)%2 else -1
        v["gas"] = v["gas"][-3:]+[[0.,first]]
        v["speed"][v["count"]%5] += 1.5*first
    if e.snap:
        v["clap"] = 0.
        v["speed"][-1] -= 1.5
        if v["jet"]>1.2 and boil>.52:
            v["jet"],v["source"] = 0.,-v["source"]
    if f.pad["vent"].pressed:
        v["jet"],v["source"] = 0.,-v["source"]
    # Damped rocking. Both edges of a tray see the same liquid move.
    speed,roll = v["speed"],v["spring"]
    dt = min(.12,b)
    speed -= dt*(roll*v["freq"]**2+speed*3.6)
    roll[:] = np.clip(roll+speed*dt,-.27,.27)
    k,clap,jet = v["kick"],v["clap"],v["jet"]
    voice = max(h.level,np.exp(-v["age"]/.49))
    i,u,idx = v["p"],v["u"],v["tray"]
    front,side = v["near"],v["side"]
    gain = np.where(front,1.,.18+.27*boil).astype("f")
    shake = .095*np.sin(t*2.2+idx*1.7)*go
    if peak:
        shake = shake*(1-peak)+peak*.18*np.sin(5.6*s.since)
    height = .33+.14*low+.095*boil+side*(roll[idx]+shake)+v["bowl"]
    if pattern==2:
        height += .12*side*np.sin(t*1.4+idx)
    delta = u-height
    liquid = (delta<=0) & (u>.085)
    # A warm, opaque body and a fine, much brighter moving rim.
    scale = np.array([c[q] for q in ("tar","treacle","amber","straw","clear")])
    power = gain*(.43+.25*go+.18*low+.21*peak)
    if phrase=="intro":
        power *= np.where(idx<2+n//8,1.,.14)
    if phrase=="down":
        power *= np.where(idx==v["selected"],1.,.34)
    rgb[i] += scale[idx]*(power*liquid)[:,None]
    rim = (abs(delta)<.056+.041*boil)*gain
    light(rgb,i,c["straw"],rim*(.43+.38*go))
    # Two bubbles per kick. Dwell just beneath a valve, then accelerate
    # into the next tray, with a much shorter delay in the second boil.
    headroom = (u>.105) & (u<.92)
    for pair in v["gas"]:
        pair[0] += b*(1.07+.6*go+.44*boil+.32*second)/viscosity
        age,lead = pair
        if age>5.9:
            continue
        delay = .36 if not stagger else .71
        phase = age-(side!=lead)*delay
        if second and pattern==1:
            phase += (side!=lead)*.86
        centre = phase+.12*np.sin(phase*2*np.pi)
        radius = (.245+.114*np.sin(np.pi*phase)**2+.064*boil)*f.knob["froth"]
        shell = abs(v["level"]-centre)-radius+.09*v["outer"]
        bubble = (abs(shell)<.07+.04*go)*front*headroom
        light(rgb,i,c["clear"],bubble*(.29+.58*go)*(.53+.47*(v["level"]>centre)))
        light(rgb,i,c["amber"],(shell<-.11)*front*headroom*(.16+.36*low)*go)
    v["gas"] = [pair for pair in v["gas"] if pair[0]<5.9]

    # The burner. A deep bass note opens the gas; two horns draw apart
    # under the pot, and the snare breaks the seal at the top.
    l,q = v["l"],v["foot"]
    radius = abs(q) if not stagger else abs(q-.23*np.sin(t*1.45))
    gas = v["fire"] | (v["flank"] & (q>-.3))
    light(rgb,l,c["tar"],gas*(radius<.24+.74*low)*(.57+.55*go))
    jets = abs(radius-(.11+.71*min(1.,k*1.63)))
    light(rgb,l,c["treacle"],gas*(jets<.23)*(k<1.02)*(.42+.58*go))
    light(rgb,l,c["straw"],(jets<.092)*v["fire"]*(k<.75)*go)
    j = v["j"]
    hot = (~v["cap"]) & v["face"]
    light(rgb,j,c["treacle"],hot*(v["cross"] | (v["valve"]==v["tilt"]))*(.22+.68*low)*go)
    lid = v["cap"] & v["face"]
    light(rgb,j,c["straw"],lid*v["cross"]*e.crack)
    r,q = v["t"],v["run"]
    main = v["lip"]
    pop = abs(abs(q)-1.77*clap)
    light(rgb,r,c["amber"],(pop<.28)*main*(.29+.71*go))
    fizz = (v["grain"]>.78) & (abs(q-.64*np.sin(t*1.5))<.28+.26*boil)
    light(rgb,r,c["steam"],fizz*main*min(1.,2.4*e.air))
    if jet<1.75 or peak:
        source = v["source"]
        twin = second or (pattern==2 and not peak)
        path = 1-abs(q) if twin else 1-q*source
        path = np.where(v["roof"],path,1-q)
        use = main | (~v["roof"] & ((v["left"]==(source<0)) | twin))
        lead = 2.25*jet-path
        steam = np.clip(1.34-lead,0,1)*(lead>-.22)
        # Black air just ahead of the jet separates it from the lid.
        blank = np.flatnonzero(use & (lead>-.49) & (lead<1.34))
        rgb[r[blank]] *= .07
        light(rgb,r,c["steam"],steam*use*1.15)
        light(rgb,j,c["clear"],lid*((v["valve"]==source)|twin)*max(0.,1.22-jet))
        light(rgb,r,c["amber"],main*(abs(q)<.27+.48*low)*peak*.64*(lead>1.32))
    rgb *= s.light*max(.1,min(1.,s.togo/8))*(1-.15*h.shine)
    # The syllable tips one tray right over, leaving a bright overhanging lip.
    tip = front & (idx==v["selected"]) & (side==v["tilt"])
    light(rgb,i,c["steam"],tip*(abs(delta)<.32)*headroom*(.32+.82*voice)*s.hero_light)
    light(rgb,i,c["treacle"],front*(idx==v["selected"])*(~tip)*(u>.53)*voice*s.hero_light)
    rgb *= min(1.,.16+f.energy*3.7)
