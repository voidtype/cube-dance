"""Two claret goblets, rocking out of step. Each sung syllable drops an emerald
of poison from one lip. The kick stamps the feet, the snare clinks the rims.
They drain in the build. At the chorus the wine leaps UP, setting into a gold
crown with ruby studs. Now the poison bounces out, then the cups trade contents
and finally turn upside down, still dancing."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Rasputin", "artist":"Boney M.", "bpm":126.57, "seconds":220}
SWATCHES = {"wine":"#ff003d", "gold":"#ff9c0a", "venom":"#35ff70", "pearl":"#eeffbd"}
KNOBS = {"slosh":Knob(1,.1,1.6), "dose":Knob(1,.45,1.8)}
PADS = {"poison":Pad("fire","venom"), "crown":Pad("hold","gold")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.30).T
    # Distances along the lip and foot, measured from the axis of the glass.
    bars = []
    for sign in (1,-1):
        i = np.flatnonzero((~cube.posts) & (y*sign>0))
        d = 1-np.minimum(abs(x[i]),abs(z[i]))
        bars.append((i,d,z[i],x[i],cube.diagonals[i],np.maximum(abs(x[i]),abs(z[i]))>.97))
    i = np.flatnonzero(cube.posts)
    return dict(hero=Hero("voice",320,875),score=Score(),bars=bars,post=i,
                y=y[i],side=np.sign(x[i]),front=z[i]>0,stem=abs(x[i])+abs(z[i])>1.93,
                drops=[],hand=1,t=0.,step=0,kick=9.,clink=9.,bass=0.,note=9.,pitch=.5)


def put(rgb,i,tone,v):
    j = np.flatnonzero(v>.012)
    pick, light = i[j], v[j].astype(np.float32)
    for ch in range(3):
        rgb[pick,ch] += light*tone[ch]


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("voice",320,875),drops=[],kick=9.,clink=9.,note=9.,t=0.,bass=0.,step=0)
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    a["t"] += b
    if s.drop:
        a.update(step=0,t=0.,drops=[])
    elif e.beat:
        a["step"] += 1
    n,t = a["step"],a["t"]
    a["kick"] = 0. if e.kick or s.drop else a["kick"]+b
    a["clink"] = 0. if e.snap or s.drop else a["clink"]+b
    a["bass"] += (e.rumble-a["bass"])*(1-np.exp(-b/.16))
    a["note"] += b
    blast = max(0.,min(1.,(12-s.since)/3))
    go = max(blast,s.drive)
    toast = max(blast,float(f.pad["crown"].held),s.storm*go if s.drops else 0.)
    act = (n//32 + max(0,s.drops-1))%4
    tilt = (1 if n//8%2 else -1)
    low = a["bass"]
    raise_cup = min(1.,max(0.,s.togo/8))
    k,r = a["kick"],a["clink"]
    # The two stems and bowls. First one glass rises while the other dips.
    # Later one turns over, finally both pour towards one another.
    i,y,x,front = a["post"],a["y"],a["side"],a["front"]
    flip = (x==tilt) if act==2 and n%16<8 else (x!=0) if act==3 and n%16>=8 else (x==0)
    u = np.where(flip,-y,y)
    weight = np.where(front,1.,.06+.31*blast+.25*go*(x==tilt)*(n>=16)).astype(np.float32)
    counter = x if act!=1 else np.sign(.5-front.astype(np.float32))
    sway = (.08+.20*go)*f.knob["slosh"]*np.sin(t*np.pi/(4 if act==0 else 2))*counter
    base = -.29+sway+.14*e.thump
    level = base+(.17+.36*low+.10*go)*raise_cup
    if s.since<1.4:
        level = .98
        base = base - .48 + .95*s.since
    wine = (u>base)&(u<level)
    put(rgb,i,c["wine"],wine*(.48+.38*go+.27*blast)*weight)
    put(rgb,i,c["gold"],((abs(u-base)<.06)|(abs(u-level)<.045)|
                        (a["stem"]&(u<base-.12)))*weight*(.46+.36*low))
    if toast>.1:
        # The wine strikes the ceiling and hangs from it in scallops.
        fall = .28+.19*np.sin(t*1.57+x*tilt)+.24*e.thump
        put(rgb,i,c["wine"],(y>1-fall)*weight*toast)
        put(rgb,i,c["gold"],(abs(1-y-fall)<.055)*weight*toast)
    # Kick spreads the foot across the table. Snare sends a clink along
    # the opposite rim. Offbeat high percussion catches the cut facets.
    for top,(j,d,z,xpos,facet,outer) in enumerate(a["bars"]):
        w = np.where(z>.79,1.,np.where((z>-.60)&(xpos*tilt>0),.24+.35*go,.055)).astype(np.float32)
        if top==1:
            spread = .18+.20*low+.30*e.thump
            foot = (d<spread)&(outer&~facet)
            put(rgb,j,c["gold"],foot*w*(.37+.38*go))
            ring = np.maximum(0,1-abs(d-.10-k*1.36)/.23)
            put(rgb,j,c["wine"],ring*w*(.36+.78*go))
            if n//16%2:
                put(rgb,j,c["wine"],(abs(xpos)<.14+.38*low)*(z>.8)*.75*go)
        else:
            lip = (d<.22+.12*h.level)&(~facet)&(outer|(xpos*tilt>0))
            put(rgb,j,c["gold"],lip*w*(.39+.31*go))
            clink = np.clip((.23-abs(d-min(1.25,r*1.85)))*14,0,1)*max(0.,1-r)
            put(rgb,j,c["pearl"],clink*w*(.24+.28*go))
            if toast>.1:
                cut = abs(np.cos(np.pi*(d*(3 if act%2 else 4)+.25*tilt*np.sin(t*1.57))))
                put(rgb,j,c["gold"],(cut>.72)*w*toast)
                put(rgb,j,c["wine"],(cut<.34)*w*toast)
            put(rgb,j,c["pearl"],facet*w*min(1.,e.air*3)*max(0.,1-abs(f.audio.beat-.5)*5)*.29)
    rgb *= s.light*(.24+.76*raise_cup)*(1-.18*h.shine)
    # Each pearl has its own flight. High notes accelerate. At the toast
    # they bounce back out of the bowl instead of sinking into the stem.
    if h.note or (h.on and abs(h.pitch-a["pitch"])>.21 and a["note"]>.32) or f.pad["poison"].pressed:
        a.update(hand=-a["hand"],note=0.,pitch=h.pitch)
        a["drops"] = a["drops"][-4:]+[[0.,a["hand"],.85+.42*h.pitch,toast>.55]]
    for bead in a["drops"]:
        bead[0] += b*bead[2]
        age,side,_,bounce = bead
        pos = .85-1.74*(4*age*(1-age) if bounce else age*age)
        near = abs(u-pos)
        ball = np.clip((.215*f.knob["dose"]-near)*21,0,1)
        v = front*(x==side)*max(0.,min(1.,(1.12-age)*6))*s.hero_light
        pick = np.flatnonzero(ball*v>.02)
        rgb[i[pick]] *= .10
        put(rgb,i,c["venom"],ball*v*.81)
        put(rgb,i,c["pearl"],(near<.052)*v*.78)
    a["drops"] = [q for q in a["drops"] if q[0]<1.12]
    rgb *= min(.88,.24+3*f.energy)
