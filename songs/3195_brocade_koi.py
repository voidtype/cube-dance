"""Covet. Two brocade koi want the same gold dragonfly. Each clear tone
whisks it sideways while a kick drives the fish a little closer. The bass
unfurls their tails and snare ripples mark the pond surface. Both jump for
the insect at the drop and fall back through a fan of spray. The next time
the pond tips over and the koi dive for its reflection on the floor."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Covet", "artist": "Tokyo Prose", "bpm": 174.0, "seconds": 355}
SWATCHES = {"pond": "#009782", "spray": "#77ffdc", "scale": "#fa2041",
            "silk": "#ffb5b2", "wing": "#ffce2c", "eye": "#fffadb"}
KNOBS = {"fins": Knob(1,.5,1.65), "flight": Knob(1,.24,1.35)}
PADS = {"leap": Pad("fire","silk"), "reflection": Pad("toggle","pond")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    depth = cube.rails & (abs(z)<abs(x))
    grain = cube.rng.random(cube.n).astype(np.float32)
    strand = np.zeros(cube.n,np.float32)
    for run in cube.runs:
        strand[run] = cube.rng.random()
    # Distance along each bank. Zero at bottom centre, two at the insect.
    front = (z>0)&~depth
    banks = []
    for side in (-1,1):
        i = np.flatnonzero(front & (x*side>=0))
        across = abs(x[i])<abs(y[i])
        u = np.where(across,np.where(y[i]>0,2-abs(x[i])*.5,abs(x[i])*.5),1+y[i]*.5)
        banks.append((i,u,2-u,strand[i],cube.diagonals[i]))
    lips = []
    for sign in (1,-1):
        i = np.flatnonzero(front & (y*sign>0) & ~cube.posts)
        lips.append((i,x[i],strand[i],cube.diagonals[i]))
    # The longest path a splash can take is round a corner and down a rail.
    i = np.flatnonzero(~front)
    shore = np.where(depth,(1-z)*.5,1+np.where(cube.posts,1-abs(y),1-abs(x))*.5)
    return dict(hero=Hero("lead",308,735),score=Score(),banks=banks,lips=lips,
                pond=(i,shore[i],x[i]>0,y[i]>0,grain[i],strand[i]),
                time=0.,start=0,hop=99.,k=9.,snap=9.,note=9.,count=0,pitch=.5,
                perch=0.,fly=0.,low=0.,pondflip=False,leader=0,bank=0,
                noses=np.array([.88,.64]),wake=[])


def add(rgb,i,tone,alpha):
    j = np.flatnonzero(alpha>.009)
    rgb[i[j]] += tone*alpha[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",308,735),time=0.,start=0,hop=99.,k=9.,snap=9.,
                 note=9.,count=0,perch=0.,fly=0.,low=0.,pondflip=False,wake=[],noses=np.array([.88,.64]))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    t = v["time"]
    if s.drop:
        v.update(start=e.beats,pondflip=s.drops%2==0)
        if f.track and getattr(f.track,"phrases",None):
            drops = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                        for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.2)
            if drops:
                v["pondflip"] = drops%2==0
    invert = v["pondflip"] ^ f.pad["reflection"].active
    n = e.beats-v["start"]
    swap,duet,scene = n//8%2,n//16%2,(n//32+int(invert))%4
    v["hop"] = 0. if s.drop or f.pad["leap"].pressed else v["hop"]+b
    age = v["hop"]
    leap = max(0.,min(1.,(11-age)/3))
    go = max(s.drive,leap)
    k = v["k"] = 0. if e.kick or s.drop else v["k"]+b
    a = v["snap"] = 0. if e.snap else v["snap"]+b
    if e.kick:
        v["leader"] ^= 1
    if e.snap or s.drop:
        v["bank"] ^= 1
        v["wake"] = v["wake"][-2:]+[[0.,v["bank"],go]]
    low = v["low"] = v["low"]+(min(1.,e.rumble)-v["low"])*(1-np.exp(-b/.18))
    # The insect changes its perch in a quick dart, then settles. A repeat
    # of the same note puts it on the other side of its reflection.
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["note"]>.31) or s.drop:
        v["count"] += 1
        v.update(pitch=h.pitch,note=0.)
        v["perch"] = (-1 if v["count"]%2 else 1)*(.14+.43*h.pitch)
    v["fly"] += (v["perch"]-v["fly"])*(1-np.exp(-b/.108))
    fly = (v["fly"]*f.knob["flight"]+.06*np.sin(t*1.3))*(1-.76*leap)
    call = max(h.level,np.exp(-v["note"]/.52))
    # Every impact leaves an expanding pair of green crests across the
    # depth rails. In the break only the reflection of the fish remains.
    i,d,right,above,grain,strand = v["pond"]
    water = above==invert
    slant = .058*np.sin(strand*7+t*1.2)
    ref = abs(d-.67-.47*np.sin(t*.54+3.1*right)-slant)
    add(rgb,i,c["pond"],(ref<.072+.105*low)*water*(.42+.44*go))
    ripples = np.zeros_like(d)
    for w in v["wake"]:
        w[0] += b
        delta = d-.875*w[0]+slant
        ring = (abs(delta)<.09) | (abs(delta+.26)<.032)
        weight = 1. if duet else .33+.67*(right==w[1])
        ripples += ring*weight*((.36+.64*w[2])*max(0.,1-w[0]/2.14))
    add(rgb,i,c["pond"],ripples)
    v["wake"] = [w for w in v["wake"] if w[0]<2.12]
    if leap:
        foam = np.sin(d*13-3*age+strand*4+.65*grain)>.08
        add(rgb,i,c["spray"],foam*leap*(grain<.57)*np.where(water,.58,.88))
    # The two banks have opposite curvature. A kick snaps the leading
    # fish ahead of the other, the bass spreads its two translucent fins.
    for side,(i,bank,mirror,strand,lace) in enumerate(v["banks"]):
        u = mirror if invert else bank
        phase = t*(.37+.33*go)+side*(1.4 if duet else 3.14)
        lunge = max(0.,1-k/.9)
        leader = side==(v["leader"]^swap)
        follow = (.1 if side else -.1)*fly
        hover = .91+(.14+.14*go)*np.sin(phase)+follow
        goal = hover+.37*e.lift+.12*low+lunge*(.44 if leader else .17)
        if scene==2:
            goal += .14*np.cos(2*phase)
        if age<8:
            # First launch together, then two shorter leaps, out of phase.
            q = (age if age<2.8 else age+.74*side)%2.8
            goal = .85+1.07*max(0.,1-((q-.85)/1.17)**2)
        elif s.storm>.66 and n%16 in (14,15) and leader:
            goal = 1.79
        v["noses"][side] += (goal-v["noses"][side])*(1-np.exp(-b/(.115 if goal>v["noses"][side] else .34)))
        gap = np.float32(v["noses"][side])-u
        size = .301+.108*go+.094*leap+.055*leader
        tail = (gap-size)/f.knob["fins"]
        wave = .079*np.sin(phase*3+strand*8+tail*5)
        veil = (tail>.032)&(tail<.14+.24*low+wave+.12*leap)
        torn = np.sin(tail*29+wave*11+phase)>-.32
        strength = (.61+.22*go+.22*leap) if side==swap or go>.4 else .47
        add(rgb,i,c["silk"],veil*torn*strength*(.62+.31*low))
        body = (gap>0)&(gap<size)
        patch = np.sin(gap*26+strand*6+side*2)+.32*np.cos(gap*46)
        spots = (patch>(-.36 if side else .55)) ^ lace
        rgb[i[body & ~spots]] += c["scale"]*strength
        rgb[i[body & spots]] += c["silk"]*(strength*.86)
        eye = abs(gap-.046)
        rgb[i[eye<.034]] *= .045
        rgb[i[eye<.012]] += c["eye"]*strength
        # Split spray races down from the snare, over the fish's back.
        crest = abs(u-1.85+1.54*a)
        edge = (crest<.096) | (abs(crest-.185)<.026)
        rgb[i[edge & ~body]] += c["spray"]*((.37+.61*go)*max(0.,1-a*.72))
        # A kick leaves a widening V in the water behind each tail.
        wash = abs(u-.16-.72*k)<(.08+.126*low)
        rgb[i[wash & (gap>size)]] += c["pond"]*((.39+.53*go)*max(0.,1-k*.78))
    rgb *= s.light*(.18+.82*min(1.,max(0.,s.togo/8)))*(1-.16*h.shine)
    # Four gold wings straddle the bright pin of the body. The snare
    # shakes its reflection into pieces on the opposite bank.
    for echo in (0,1):
        i,x,lane,lace = v["lips"][int(invert)^echo]
        offset = .15*np.sin(8*x+t*2)*e.crack if echo else 0.
        d = abs(x-fly+offset)
        span = .227+.145*call+.052*np.sin(t*5+lane*3)
        wings = (d>.086)&(d<span)&(~lace)&(abs(d-.197)>.014)
        if echo:
            add(rgb,i,c["pond"],wings*(.42+.54*e.crack)*s.light)
        else:
            rgb[i[d<span+.055]] *= .09
            add(rgb,i,c["wing"],wings*(.83+.36*call)*s.hero_light)
            add(rgb,i,c["eye"],(d<.049)*s.hero_light*(.84+.35*call))
    rgb *= min(1.,.24+3*f.energy)
