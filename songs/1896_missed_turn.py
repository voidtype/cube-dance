"""Mota. Through the windscreen the road fans out from the centre of
the bonnet. A seven-fingered green air freshener swings above it. Guitar
attacks tug its thread, kicks throw the headlights wide and a snare
knocks the same neon petrol sign past the window, over and over.
The chorus sends the car backwards through violet exhaust. On the next
turn one lane keeps going forward. Finally both verges curl up overhead."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Mota", "artist": "The Offspring", "bpm": 178.8, "seconds": 177}
SWATCHES = {"pine": "#07da58", "lime": "#adff59", "road": "#ffe4ac",
            "haze": "#9212ff", "neon": "#0affbc"}
KNOBS = {"swing": Knob(1.,.25,1.6), "gears": Knob(1.,.4,1.8)}
PADS = {"U turn": Pad("toggle","haze"), "pull in": Pad("fire","neon")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    front = z>.79
    i = np.flatnonzero(front & (y>.79) & ~cube.posts)
    # Unroll the windscreen frame from the centre of the bonnet,
    # around the lower elbows and up both pillars.
    j = np.flatnonzero(front & ((y<-.79) | cube.posts))
    d = np.where(cube.posts[j],2+y[j],np.where(cube.corners[j],abs(x[j])+1+y[j],abs(x[j])))
    k = np.flatnonzero((cube.rails & ~front & (abs(x)>.8)) | (cube.corners & front & (y>0)))
    m = np.flatnonzero((cube.posts & ~front) | (cube.rails & ~front & (y<0)))
    return dict(score=Score(),hero=Hero("lead",315,980),
                fan=(i,x[i],y[i]>.92,z[i]>.92),
                verge=(j,d,np.sign(x[j]),(np.abs(x[j])+np.abs(z[j])>1.86) | (y[j]<-.93)),
                station=(k,1-z[k],np.sign(x[k]),y[k]>0,cube.diagonals[k]),
                fumes=(m,x[m],y[m],z[m]),
                pos=0., speed=.3, swing=0., velocity=0., spin=0., tug=9., finger=3,
                pitch=.5, kick=9., sign=9., window=1, start=0, act=0, low=0.,
                time=0., pair=False, haze=0.)


def add(rgb,i,tone,amount):
    a = np.flatnonzero(amount>.01)
    rgb[i[a]] += tone*amount[a,None]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead",315,980),swing=0.,velocity=0.,kick=9.,sign=9.,tug=9.,
                  start=0,act=0,low=0.,haze=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        st.update(start=e.beats,act=s.drops,spin=0.,velocity=-1.2)
        if f.track and f.track.phrase:
            st["act"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                  for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.08))
    n = e.beats-st["start"]
    act = st["act"]
    st["time"] += b
    t = st["time"]
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["sign"] += b
    if (e.snap and st["sign"]>.69) or f.pad["pull in"].pressed:
        st.update(sign=0.,window=-st["window"] if n//8%2 else 1,pair=f.pad["pull in"].pressed)
    st["tug"] += b
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.17 and st["tug"]>.31):
        finger = int(round(6*h.pitch))
        if st["finger"]==finger:
            finger = (finger+1)%7
        st.update(pitch=h.pitch,finger=finger,tug=0.)
        st["velocity"] += (.75+.64*h.level)*(1 if st["swing"]<=0 else -1)
    burst = min(1.,max(0.,(10-s.since)/2))
    go = max(s.drive,burst)
    st["low"] += (min(1.,e.rumble)-st["low"])*(1-np.exp(-b/.18))
    low = st["low"]
    st["haze"] += (float(s.storm>.61)-st["haze"])*(1-np.exp(-b/.65))
    haze = max(burst,st["haze"])
    way = -1 if (haze>.45) != f.pad["U turn"].active else 1
    # A flywheel keeps the dash spacing intact across a gear change.
    speed = (.19+.15*go+.31*low+.27*burst)*way*f.knob["gears"]
    st["speed"] += (speed-st["speed"])*(1-np.exp(-b/.14))
    st["pos"] += st["speed"]*b
    pos = st["pos"]
    alive = min(1.,.24+f.energy*3.)
    i,d,x,edge = st["verge"]
    wrong = (act==2 and haze>.5) or (s.scene%3==2 and go>.5)
    lane = np.where(x<0,-1.,1.) if wrong else 1.
    # Perspective. The gap between the centre lines stretches as the
    # car gets closer. The headlights swing out into the next bend.
    dist = np.sqrt(.16+d)*3.24+.15*x*np.sin(t*.55)
    line = dist-pos*lane+.20*edge
    dash = np.abs(line-np.rint(line))
    beams = np.clip((.39-abs(d-(.12+2.68*st["kick"]**1.45)))*10,0,1)
    bend = np.sin(4.3*d-2.7*pos+x*1.4)
    hard = (dash<.12+.065*low) & (edge | (d<1) | (burst>.6))
    add(rgb,i,c["road"],hard*(.34+.37*go+.25*burst))
    add(rgb,i,c["lime"],beams*(.21+.83*go))
    # Low end flexes the verge. It turns violet at the reversal.
    width = .32+.75*low+.3*burst
    bank = (bend>1-width) & ~hard & ((d<1.85) | (act>=3) | (haze>.4))
    tone = c["pine"]*(1-haze)+c["haze"]*haze
    add(rgb,i,tone,bank*(.36+.35*go+.31*low))
    # Two neon stripes over a pool of light. Same logo every time.
    # It crosses the side rails and whips past the front pillar.
    age = st["sign"]
    if age<1.65:
        chosen = (x==st["window"]) | st["pair"]
        sign = 2.84-2.25*age if way>0 else .15+2.25*age
        gap = d-sign
        mark = (abs(gap)<.21) | (abs(gap-.39)<.07)
        add(rgb,i,c["neon"],chosen*mark*(.42+.59*go))
    i,d,x,high,cross = st["station"]
    if age<1.65:
        r = d-(1.63-2.5*age if way>0 else -1.48+2.5*age)
        pole = (abs(r)<.27) | (abs(r-.45)<.095)
        add(rgb,i,c["neon"],pole*((x==st["window"])|st["pair"])*(.38+.58*go))
    side = d*1.46-pos+.22*x
    add(rgb,i,c["road"],(abs(side-np.rint(side))<.14)*(~high)*(.38+.32*go))
    add(rgb,i,tone,high*(~cross)*(np.cos(5*d+pos*2)>.21)*(.26+.39*go+.45*burst))
    # The exhaust folds back over the sides like two rolling scrolls.
    i,x,y,z = st["fumes"]
    curl = np.sin(4*y+3*z+pos*2.6+1.2*np.sin(4*x-t*.61))
    add(rgb,i,tone,np.clip((curl-.72+.46*low+.21*burst)*6,0,1)*(.11+.19*go+.39*haze))
    build = .14+.86*min(1.,max(0.,s.togo/8))
    rgb *= s.light*build*alive

    # A damped pendulum. Each attack twists a different finger towards
    # the audience. Seven individual blades collapse into one edge-on.
    st["velocity"] += b*(-1.68*st["swing"]-.83*st["velocity"]+.23*np.sin(t))
    st["swing"] += b*st["velocity"]
    st["spin"] += b*(.34+.32*go+2.7*haze)*way
    spin = st["spin"]
    centre = .33*np.tanh(st["swing"])*f.knob["swing"]
    i,x,upper,out = st["fan"]
    face = np.cos(spin)
    scale = (.085+.107*abs(face)+.023*haze)
    u = (x-centre)/scale*(1 if face>0 else -1)
    digit = np.rint(u)
    within = abs(digit)<=3
    # Keep all seven tips on the visible outer rod. Foreshorten
    # each one progressively away from the stem.
    tip = .42-.048*abs(digit)
    blade = (abs(u-digit)<tip+.035*haze)&within
    thread = upper & (abs(x-centre*.53)<.038+abs(centre)*.48)
    half = upper | (abs(digit)<1.5) | (out & (abs(digit)==2))
    note = max(np.exp(-st["tug"]/.58),h.level*.6)
    light = s.hero_light*alive
    add(rgb,i,c["pine"],blade*half*light*(.92+.25*go))
    add(rgb,i,c["neon"],thread*light*.7)
    new = abs(digit-st["finger"]+3)<.6
    add(rgb,i,c["lime"],(abs(u-st["finger"]+3)<.48)*light*note*1.45)
    add(rgb,i,c["lime"],blade*out*(~upper)*light*(.29+.52*note))
    # On the last lap both verges roll up over the top corners.
    if act>=3 and haze>.35:
        rim = abs(x)>.71+.12*np.cos(2.7*pos)
        add(rgb,i,c["haze"],rim*(~blade)*light*haze)
    if haze>.02:
        blur = (abs(x-centre)<.79)&(~blade | ~half)&(~upper | (abs(u)>3.65))
        add(rgb,i,c["haze"],blur*light*haze*(.47+.51*burst))
