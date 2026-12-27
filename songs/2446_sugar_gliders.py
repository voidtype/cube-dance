"""Five sugar gliders, silver against midnight, with pink noses. Each hears a
different band of the voices and scrambles in short hops towards the roof.
The beatbox kicks their branches, a clap shakes out the membranes. They crouch
at the lip together, then leap in crossing arcs. On later flights they split,
bank round opposite corners and catch each other's branches feet first.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Starships", "artist": "Pentatonix", "bpm": 128.0, "seconds": 182}
SWATCHES = {"night":"#1536ca","fur":"#8394bc","nose":"#ff2777","wing":"#e0f3ff"}
KNOBS = {"span":Knob(1.,.55,1.55), "scamper":Knob(1.,.4,1.9)}
PADS = {"leap":Pad("fire","nose"), "bank":Pad("toggle","wing")}
PERCH = np.array([-1.24,1.24,-.54,.54,0.])
ORDER = np.array([0,3,1,4,2])


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Unroll the front doorway from the middle of the roof, clockwise.
    # An integral coordinate is a corner and a half-step is half a beam.
    i = np.flatnonzero(z>.7)
    u,v = x[i],y[i]
    a = np.maximum(abs(u),abs(v))
    dist = np.where(abs(v)>=abs(u),np.where(v>0,u/a,4-u/a),
                    np.where(u>0,2-v/a,-2+v/a)).astype('f')
    rail = np.flatnonzero((abs(z)<=.7)&cube.rails)
    rear = np.flatnonzero((z<-.7)&(cube.posts | cube.corners))
    return dict(score=Score(), hero=Hero("lead",430,886), i=i, dist=dist, lane=z[i]>.9,
                rail=rail, deep=(.72-z[rail])*.7, high=y[rail]>0, side=x[rail]>0,
                rear=rear, back=y[rear], branch=x[rear]>0,
                heat=np.zeros(5), level=np.zeros(5), peak=np.full(5,.001), wait=np.zeros(5),
                target=np.array([-2.7,2.34,-1.68,1.21,.08]), pos=np.zeros(5), way=np.ones(5),
                tick=0., k=9., snap=9., age=999., start=0, flock=0, initialized=False)


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead",430,886),age=999.,k=9.,snap=9.,tick=0.,start=0,
                  flock=0,initialized=False)
        st["heat"][:] = st["level"][:] = st["wait"][:] = 0.
        st["peak"][:] = .001
        st["target"][:] = [-2.7,2.34,-1.68,1.21,.08]
    h = st["hero"]
    s = st["score"].follow(f,h)
    b,e = f.dt/s.span,s.ear
    st["tick"] += b
    t = st["tick"]
    st["k"] = 0. if e.kick or s.drop else st["k"]+b
    st["snap"] = 0. if e.snap else st["snap"]+b
    k,r = st["k"],st["snap"]
    st["age"] += b
    if s.drop or f.pad["leap"].pressed:
        st.update(age=0.,start=e.beats,flock=st["flock"]+1)
        if s.drop and f.track and f.track.phrase:
            parts = f.track.phrases
            st["flock"] = max(1,sum(p.kind=="chorus" and (not j or parts[j-1].kind!="chorus")
                                    for j,p in enumerate(parts) if p.time<=(f.track.elapsed or 0)+.08))
        st["heat"][:] = 1.
    a = st["age"]
    n = e.beats-st["start"]
    first = min(1.,max(0.,(11-a)/3))
    go = max(first,s.drive)
    flying = a<12 or (s.storm>.63 and s.togo>8 and a<64)
    bank = bool((st["flock"])%2==0) ^ f.pad["bank"].active
    # Five vocal registers, normalised separately. A held chord need not
    # start five new hops at each drum hit.
    wave = f.audio.wave
    if wave is not None and len(wave)>=64:
        mono = np.asarray(wave).mean(1)
        spectrum = abs(np.fft.rfft(mono*np.hanning(len(mono)),512))/len(mono)
        energy = np.maximum.reduceat(spectrum[:198],[9,23,42,68,99])
    else:
        energy = np.array([e.rumble, f.audio.bass,e.voice,h.level,e.air])
    st["peak"] = np.maximum(st["peak"]*np.exp(-b/20),np.maximum(energy,.001))
    voiced = energy/st["peak"]
    st["wait"] -= b
    hit = (voiced>.39)&(voiced>st["level"]*1.32+.08)&(st["wait"]<0)
    st["level"] += (voiced-st["level"])*(1-np.exp(-b/.29))
    if h.note:
        hit[3+int(h.pitch>.53)] = True
    st["wait"][hit] = .34
    st["heat"] *= np.exp(-b/.64)
    st["heat"][hit] = 1.
    heat = st["heat"]
    # They climb from both sides. At the top each scurries to a fresh
    # branch. Eight beats before takeoff all five find assigned places.
    if not st["initialized"]:
        st["pos"][:] = st["target"]
        st["initialized"] = True
    target,pos = st["target"],st["pos"]
    for j in np.flatnonzero(hit):
        towards = 1 if target[j]<0 else -1
        if abs(target[j])<.26:
            target[j] = -towards*(2.36+.14*((n+j)%5))
        else:
            target[j] += towards*(.21+.31*voiced[j])*f.knob["scamper"]
    if s.togo<=8:
        target[:] = PERCH
    if flying:
        # The front is continuous at the bottom. Their two paths cross
        # there before landing on opposite posts, with staggered returns.
        # Change time aloft without moving a landing on the bar line.
        cycle = 2*(a//8)+(a%8)/4
        if int(a//8)%2:
            cycle += .19*np.sin(np.pi*(a%8)/4)
        phase = cycle-ORDER*.085*min(1.,a/5)
        leap = phase%1.
        reach = .5-.5*np.cos(np.pi*np.minimum(1.,leap*1.33))
        if bank:
            reach = 1-(1-reach)**2
        sign = np.where(PERCH<0,-1.,1.)
        if bank:
            sign[2:] *= -1
        leg = sign*(5.38-.38*ORDER)
        away = np.floor(phase).astype(int)%2
        pos[:] = PERCH+leg*np.where(away,1-reach,reach)
        st["way"][:] = sign*(1-2*away)
        sail = np.sin(np.pi*np.minimum(1.,leap*1.33))**.5
        target[:] = (pos+4)%8-4
    else:
        delta = (target-pos+4)%8-4
        st["way"][abs(delta)>.025] = np.sign(delta[abs(delta)>.025])
        pos[:] = (pos+delta*(1-np.exp(-b/.19))+4)%8-4
        sail = .33*heat
    # Every low hit bends the bottom branch. The air leaves a comb of
    # dark blue twigs on the rail above each animal.
    d = st["dist"]
    floor = abs(d-4)
    floor = np.minimum(floor,8-floor)
    recoil = np.clip((.36-abs(floor-1.7*min(1.,k*1.45)))*17,0,1)*max(0.,1-k)
    blue = (floor<.18+.65*e.rumble)*(.36+.35*go)
    wingbeat = max(0.,1-r*1.85)
    frame = (blue+recoil*go)[:,None]*c["night"]
    frame += (recoil*.52*go)[:,None]*c["nose"]
    silver = np.zeros_like(d)
    noses = np.zeros_like(d)
    fur = np.zeros_like(d)
    for j in range(5):
        gap = d-pos[j]
        gap -= 8*np.rint(gap/8)
        lag = -gap*st["way"][j]
        width = (.17+.076*go+.28*sail[j]+.12*wingbeat)*f.knob["span"]
        skin = abs(lag-.17+(.095+.08*sail[j])*st["lane"])
        # A hollow membrane between two bright wrists, a darker tail,
        # and the pink nose in front of both.
        wrist = np.clip((.057-abs(skin-width*.65))*32,0,1)
        spread = np.clip((width*.68-skin)*24,0,1)
        tip = np.clip((.093+.056*heat[j]-abs(lag+.14))*30,0,1)
        tail = ((lag>.08)&(lag<width+.23)&st["lane"])*.62
        np.maximum(fur,spread*(.61+.34*heat[j])+tail,out=fur)
        np.maximum(silver,wrist*(.36+.28*go+.34*sail[j]+.22*wingbeat),out=silver)
        np.maximum(noses,tip*(.84+.43*heat[j]+.33*first),out=noses)
    frame += fur[:,None]*c["fur"]*(.71+.22*first)
    frame += silver[:,None]*c["wing"]
    frame *= (1-np.minimum(1.,noses*2.4))[:,None]*s.light
    frame += noses[:,None]*c["nose"]*s.hero_light
    rgb[st["i"]] = frame
    # The depth rails catch their shadows. A beatbox snare pushes them off.
    i,u = st["rail"],st["deep"]
    slap = np.clip((.24-abs(u-1.58*r))*16,0,1)*max(0.,1-r)
    trail = (np.cos(10*u-3*t+st["side"]*3)>.48)&(st["high"]==bool(n//8%2))
    rgb[i] = ((trail*(.49+.38*e.air)*go)[:,None]*c["night"]+
              (slap*go)[:,None]*c["fur"])*s.light
    back = st["back"]-np.where(st["branch"],1.,-1.)*.67*np.cos(t*1.57)
    rgb[st["rear"]] = c["night"]*((abs(back)<.12+.26*first)*go*.7*s.light)[:,None]
    rgb *= (.28+.72*np.clip(s.togo/8,0,1))*(.8+.3*first)*min(1.,.24+3*f.energy)
