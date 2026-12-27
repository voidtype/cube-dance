"""Supernova in a carbon arc lamp. Two hot carbon tips creep together overhead,
strike, then draw a blue-white plasma star out between them. Each lead note
bends the arc. The bass heats its cables, kick closes the switch below and
snare showers the posts with sparks. Burn-through sends the star tearing
round the proscenium, leaving a violet scar. Successive discharges split it,
fold the circuit in half, then strike from both ends at once. In the coda
the carbons cool and try to strike again."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Supernova", "artist": "Spor", "bpm": 173.0, "seconds": 358}
SWATCHES = {"carbon":"#ee1904","plasma":"#009eff","core":"#defaff","scar":"#7900ff","ash":"#9c0c1e"}
KNOBS = {"gap":Knob(1,.48,1.5),"voltage":Knob(1,.42,1.65)}
PADS = {"blow":Pad("fire","core"),"reverse":Pad("toggle","scar")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T
    # Distance in metres along the front circuit, zero at the striking point.
    # Include the lacing so each corner flares out in a little radial burst.
    front = (z>.94) & (cube.posts | cube.corners | (np.abs(x)<1.01))
    i = np.flatnonzero(front)
    X,Y = x[i],y[i]
    across = np.abs(Y)>np.abs(X)
    arc = np.where(across,np.where(Y>0,X,5.2-X),np.where(X>0,2.6-Y,7.8+Y))
    r = np.flatnonzero(cube.rails & (np.abs(z)<1.01))
    lane = np.zeros(cube.n,np.float32)
    for run in cube.runs:
        lane[run] = cube.rng.random()
    return dict(score=Score(),hero=Hero("lead",290,960),i=i,arc=arc%10.4,
                x=X,y=Y,ax=np.abs(X),post=cube.posts[i],cap=cube.corners[i],
                lace=cube.diagonals[i],top=Y>1.,floor=Y< -1.,lane=lane[i],
                grain=cube.rng.random(i.size).astype(np.float32),
                r=r,d=1-z[r],upper=y[r]>0,side=np.sign(x[r]),
                time=0.,age=99.,base=0,passage=0,last=9.,kick=9.,note=9.,
                pitch=.5,low=0.,charge=0.,shift=0.,pos=0.,way=1,shove=0.,fan=1)


def add(rgb,i,tone,power):
    j = np.flatnonzero(power>.008)
    rgb[i[j]] += power[j,None]*tone


def band(d,w):
    return np.clip((w-np.abs(d))*32+.5,0,1)


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(time=0.,age=99.,base=0,passage=0,last=9.,kick=9.,note=9.,
                  pitch=.5,low=0.,charge=0.,shift=0.,pos=0.,way=1,shove=0.,
                  hero=Hero("lead",290,960))
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,db = s.ear,f.dt/s.span
    st["time"] += db
    st["age"] += db
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+db
    st["last"] = 0. if e.snap or s.drop else st["last"]+db
    if e.snap:
        st["fan"] *= -1
    st["note"] += db
    if h.note or (h.on and st["note"]>.32 and abs(st["pitch"]-h.pitch)>.17):
        st.update(note=0.,pitch=h.pitch,shove=.42+.54*h.pitch)
    st["low"] += (min(1.,e.rumble)-st["low"])*(1-np.exp(-db/.13))
    if s.drop or f.pad["blow"].pressed:
        act = s.drops if s.drop else st["passage"]+1
        if s.drop and f.track and f.track.phrase:
            act = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                      for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
        st.update(age=0.,base=e.beats,pos=0.,passage=act,way=1 if act%2 else -1,shove=0.)
    n = e.beats-st["base"]
    scene,flip,fold = n//32%3,n//8%2,n//16%2
    age,act,t = st["age"],st["passage"],st["time"]
    blaze = np.clip((11-age)/3,0,1)
    go = max(blaze,s.drive)
    free = max(blaze,min(1.,s.storm*1.65)*max(0.,1-s.calm/6)) if act else 0.
    low,k,snap = st["low"],st["kick"],st["last"]
    note = np.exp(-st["note"]/.36)
    live = min(1.,.31+3*f.energy)
    hold = .20+.80*np.clip(s.togo/8,0,1)
    x,y,a,i = st["x"],st["y"],st["ax"],st["i"]
    post,cap,lane = st["post"],st["cap"],st["lane"]
    # The current climbs both bus bars, twisting up the separate copper strands.
    hot = .26+.71*low
    contact = .82-.73*min(1.,k*2.2)
    coil = np.abs(y+.59-.95*low+.29*np.sin(t*.87+lane*6+x))
    supply = post*(coil<.33+.36*low)
    add(rgb,i,c["carbon"],supply*hot*(1-.63*free))
    switch = st["floor"]*band(a-contact,.16+.17*low)
    add(rgb,i,c["carbon"],switch*(.53+.45*go))
    add(rgb,i,c["core"],switch*band(a-contact,.085)*max(0.,1-1.3*k)*go)
    soot = np.where(st["lace"],.08,.57)*((x*st["fan"]>0) ^ (y>0))
    add(rgb,i,c["ash"],cap*soot*(.71+low)*(1-.74*free))
    # Splinters leave the hot tip at different speeds and fall under gravity.
    # The snare also sends the high-voltage return down the two upper rails.
    flight = 1.03-.47*snap-1.24*snap**2+lane*.59*snap
    shards = band(y-flight,.24+.14*go)*post*(.28+.72*(st["grain"]>.39))
    add(rgb,i,c["plasma"],shards*(.34+.66*go)*np.where(x*st["fan"]>0,1.,.48))
    r,d,upper = st["r"],st["d"],st["upper"]
    spurt = np.where(upper,snap,k)
    pulse = band(d-2.35*spurt,.25+.15*low)
    add(rgb,r,c["scar"],pulse*(.21+.72*go))
    add(rgb,r,c["carbon"],(d<.15+.43*low)*(~upper)*(.36+.45*go))
    if blaze:
        add(rgb,r,c["plasma"],(np.abs(d-.90-.42*np.sin(age*2.2+st["side"]))<.53)*blaze*.81)
    rgb *= s.light*hold

    # The lamp strikes every time the rods make contact. A few strips remain
    # black between the glowing carbon tips and the unlit electrode holders.
    st["shift"] += ((st["pitch"]-.5)*.62-st["shift"])*(1-np.exp(-db/.20))
    st["charge"] += db*(.72+.38*go+.26*h.level)
    phase = st["charge"]%16
    width = .81*max(0.,1-phase/5) if phase<5 else min(1.,(phase-5)*.95)*(.37+.16*low)
    width = min(.84,.045+width*f.knob["gap"])
    if free<.99:
        gap = np.abs(x-st["shift"]*.52)
        lamp = st["top"]*(1-free)*s.hero_light*(.27+.73*hold)
        add(rgb,i,c["ash"],lamp*(gap>width)*(gap<width+.24)*.75)
        add(rgb,i,c["carbon"],lamp*band(gap-width,.109)*1.1)
        if phase>=5 or h.on:
            arc = x-st["shift"]-.07*np.sin(lane*14+t*4)
            filaments = (gap<width)*(.3+.7*(lane>.44))
            add(rgb,i,c["plasma"],lamp*filaments*(.62+.51*h.level))
            add(rgb,i,c["core"],lamp*band(arc,.068+.125*note+.089*h.level))
    # Burn-through. Note attacks accelerate the star, then friction brings
    # it down to speed again. The scar trails several metres behind the core.
    if free>.01:
        push = st["shove"]*(1-np.exp(-db/.16))
        st["shove"] -= push
        way = st["way"]*(-1 if f.pad["reverse"].active ^ bool(flip) else 1)
        speed = (1.18+.87*low+.38*scene+.48*e.thump)*f.knob["voltage"]
        st["pos"] = (st["pos"]+way*(speed*db+min(.80,push)))%10.4
        path = st["arc"]
        period = 5.2 if act>=3 or scene==2 else 10.4
        tail = (way*(st["pos"]-path)+.72)%period-.72
        if act in (2,4) or fold:
            twin = (-way*(-st["pos"]-path)+.72)%period-.72
            tail = np.where(np.abs(twin)<np.abs(tail),twin,tail)
        edge = tail-.24*lane
        glow = free*s.hero_light
        scar = np.clip(1-edge/(1.78+.75*low+blaze),0,1)*(edge>0)
        add(rgb,i,c["scar"],scar*glow*(.72+.31*low))
        # With multiple arcs only the leading head ionises all the way to white.
        # The other heads leave a blue corona with a cooler centre.
        dist = np.abs(path-st["pos"])
        primary = np.minimum(dist,10.4-dist)<1.35
        corona = np.where(primary,1.,.65)
        add(rgb,i,c["plasma"],band(edge-.30,.59+.25*low)*glow*corona)
        add(rgb,i,c["core"],band(tail,.14+.19*note+.12*h.level)*glow*np.where(primary,1.,.32))
    rgb *= live
