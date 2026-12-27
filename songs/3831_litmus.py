"""How Will I Know. A lilac test strip unrolls from the lintel, almost
touches the pool and thinks better of it. The wet end changes its answer
on every syllable. Kicks send rings out from the drip, the bass rocks the
pool and a clap flicks a bead of water up the other post. On the hook the
strip plunges in and the answer runs hot pink up the paper, across the
ceiling and down the far strips. The last time both ends go in at once.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "How Will I Know", "artist": "Whitney Houston", "bpm": 119.5, "seconds": 275}
SWATCHES = {"pool":"#134bff","ring":"#51dfff","paper":"#bf89ff",
            "yes":"#ff0075","glint":"#ffdeff"}
KNOBS = {"Dip":Knob(1,.48,1.3),"Wick":Knob(1,.6,1.6)}
PADS = {"Dunk":Pad("fire","yes"),"Blue answer":Pad("hold","pool")}


def setup(cube):
    at = Place(cube)
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Depth from the top of a strip. The different fibres wick at
    # different speeds across the width of each truss.
    p = np.flatnonzero(cube.posts)
    top = np.flatnonzero((y>0)&~cube.posts)
    pool = np.flatnonzero((y<0)&~cube.posts&(z>-.72))
    lane = at.lane.astype(np.float32)
    ways = []
    for hand in (-1,1):
        # Shortest distance over the roof to the other three hangers.
        across = (1-hand*x[top])*.5
        away = (1-z[top])*.5
        ways.append((across+away, across, away))
    wet = [(a*x[pool]>.74)&(z[pool]>.74) for a in (-1,1)]
    wet.append(wet[0] | wet[1])
    return dict(wet=wet,px=x[pool],shore=(1-z[pool])*.5,px2=z[pool]>.64,
                ripple=5*x[pool]+3*z[pool],spark=12*x[pool]+7*z[pool]+2*lane[pool],
                sides=[.5*(1-a*x[pool])+.5*(1-z[pool]) for a in (-1,1)],
                roof=lane[top],dust=at.grain[top]>.91,back=cube.diagonals[top] | (lane[top]<.28),
                score=Score(),hero=Hero("voice",390,1260),p=p,top=top,pool=pool,
                side=np.sign(x[p]),front=z[p]>0,depth=.5-.64*y[p],fibre=lane[p],
                ways=ways,diag=cube.diagonals[pool],
                clock=0.,dip=.26,tip=.24,ask=0,pitch=.5,note=9.,clap=9.,kick=9.,
                dye=99.,drop=0,start=0,splash=[],bass=0.,flow=0.,hand=-1,fold=0.)


def stroke(x,r):
    return np.clip((r-abs(x))*45+.5,0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",390,1260),clock=0.,dip=.26,tip=.24,ask=0,pitch=.5,
                 note=9.,clap=9.,kick=9.,dye=99.,drop=0,start=0,splash=[],bass=0.,
                 flow=0.,hand=-1,fold=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(drop=s.drops,start=e.beats)
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    plunge = s.drop or f.pad["Dunk"].pressed
    if plunge:
        v.update(dye=0.,flow=0.,tip=1.,dip=1.,hand=1 if v["drop"]==2 else -1)
    v["clock"] += b
    v["flow"] += b*f.knob["Wick"]
    v["dye"] += b
    age,t = v["dye"],v["clock"]
    soak = max(0.,min(1.,(11-age)/3))
    go = max(s.drive,soak)
    n = e.beats-v["start"]
    verse = n//8%2
    reply = n//16%2
    act = s.scene%3
    both = v["drop"]>=3 and (soak>0 or reply)
    if e.beat and n%16==0 and age>12:
        v["hand"] *= -1
    hand = v["hand"]
    v["kick"] = 0. if e.kick or plunge else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.16))
    v["note"] += b
    if h.note or (h.on and v["note"]>.24 and abs(h.pitch-v["pitch"])>.18):
        v.update(pitch=h.pitch,ask=v["ask"]+1,note=0.)
        v["dip"] = .28+.68*(1-h.pitch) if v["ask"]%3 else .98
    if e.kick or plunge:
        v["splash"] = v["splash"][-2:]+[[0.,hand if not verse else -hand]]
    kick = max(0.,1-v["kick"]/.87)
    snap = max(0.,1-v["clap"]/1.25)
    bass = v["bass"]
    voice = max(h.level,np.exp(-v["note"]/.5))
    # Before a chorus the corner can't decide. After it, pink is carried
    # farther and farther into the fibres by the sustained voice.
    yes = (soak>0 or (s.storm>.62 and v["drop"]) or v["ask"]%2) and not f.pad["Blue answer"].held
    ink = c["yes"] if yes else c["pool"]
    goal = v["dip"]+.13*np.sin(.87*t)+.11*bass-.22*snap
    if s.calm>4:
        goal = .39+.22*np.sin(.46*t)+.18*voice
    goal = min(1.,max(.19,goal*f.knob["Dip"]))
    v["tip"] += (max(soak,goal)-v["tip"])*(1-np.exp(-b/.32))
    v["fold"] += (reply-v["fold"])*(1-np.exp(-b/.65))
    tip = v["tip"]
    flow = .46+1.10*v["flow"]
    # The pool. The wave from the last kick keeps going after the next
    # one starts. Its reflection breaks up as the bass rolls underneath.
    i = v["pool"]
    x = v["px"]
    swell = .32*np.sin(v["ripple"]-2*t)+.19*np.sin(8-16*v["shore"]+1.36*t)
    edge = abs(x-.18*np.sin(.63*t))+.23*swell
    water = (edge<.22+.43*bass+.19*soak)*v["px2"]
    gleam = (np.sin(v["spark"]-3*t)>.19)
    blue = water*(.31+.45*gleam+.22*go)
    ring = np.zeros_like(x)
    for wave in v["splash"]:
        wave[0] += b
        d = v["sides"][int(wave[1]>0)]
        r = wave[0]*(1.28+.32*verse)
        curl = stroke(d-r,.09+.038*go)+.37*stroke(d-r+.21,.05)
        np.maximum(ring,curl*max(0.,1-wave[0]/1.85),out=ring)
    v["splash"] = [a for a in v["splash"] if a[0]<1.85]
    water_rgb = blue[:,None]*c["pool"]+(ring*(.30+.51*go))[:,None]*c["ring"]
    wet = v["wet"][2 if both else int(hand>0)]
    rgb[i] = water_rgb + (wet*(.27+.41*voice+.18*kick)*(v["diag"] | (tip>.78)))[:,None]*ink
    # The paper curls forward and back. The hem and the clap's flying
    # droplet cross on opposite posts. In the bridge it is one thin strip.
    p = v["p"]
    side,front,d,l = v["side"],v["front"],v["depth"],v["fibre"]
    home = side==hand
    main = (home | both)&front
    flutter = .08*np.sin(3.4*t+5*l+6*d)*(.35+voice)
    fall = np.where(main,tip,.16+.33*v["fold"]+.21*snap)
    fall = np.where(front,fall,.06+.17*go)
    gap = fall+flutter-d
    paper = (gap>0)&(l<.52+.35*go)&(front | ((go>.6)&(l<.45)))
    body = paper*(.29+.31*main)*(.64+.36*voice)
    dye = stroke(gap-.055,.079+.105*voice)*main
    # The drop moves from the immersed tip to the ceiling, then down.
    path = np.where(main,1-d,1+d+(~front)+(~home)*(not both))
    if soak:
        behind = flow-path+.20*(l-.5)
        # The first tide leaves a moving tide mark. As the wet paper
        # folds back, dark pleats open up behind its leading edge.
        pleat = np.cos(7.6*path-2.7*t+.88*l+1.6*kick)
        dark = (.46-.58*front)
        wick = (behind<.62) | (pleat>dark)
        dye = np.maximum(dye,np.clip(behind*12,0,1)*soak*wick)
        body *= 1-np.clip(behind*12,0,1)*soak
    else:
        behind = gap
    bead = 4*snap*(1-snap)*(.64+.32*bass)
    drop = stroke(d-1+bead,.071+.065*go)*snap*(~home | both)
    paper_rgb = body[:,None]*c["paper"]+dye[:,None]*ink
    paper_rgb += (drop*(.31+.49*go))[:,None]*c["ring"]
    glint = stroke(behind,.034+.021*voice)*(main | (soak>.1))
    rgb[p] = paper_rgb + (glint*(.36+.43*voice))[:,None]*c["glint"]
    # A fold comes off the spool at each new syllable. At full immersion
    # the capillary front forks down the two sides of the roof.
    k = v["top"]
    dist,a,away = v["ways"][int(hand>0)]
    if both:
        dist = np.minimum(a,1-a)+away
    fold = .13+.32*(1-tip)+.10*np.sin(.9*t)+.1*verse
    trail = (dist<fold)*(.38+.21*go)
    crease = stroke(dist-fold,.057+.05*voice)
    if act==1:
        crease = np.maximum(crease,stroke(dist-fold-.22,.042)*go)
    stain = np.clip((flow-1-dist+.17*v["roof"])*9,0,1)*soak
    if soak:
        roll = np.cos(8*dist-2.85*t+1.4*snap+.35*v["roof"])
        stain *= ((flow-1-dist<.48) | (roll>(.41-.55*(away<.18))))
        stain *= (away<.87) | v["back"]
        trail *= 1-.76*soak
    roof_rgb = (trail*(1-stain))[:,None]*c["paper"]+stain[:,None]*ink
    roof_rgb += (crease*(.33+.47*voice))[:,None]*c["glint"]
    fleck = v["dust"]&(dist<fold+.35)
    rgb[k] = roof_rgb + (fleck*e.air*.75)[:,None]*c["ring"]
    rgb *= min(1.,.18+3*f.energy)*s.light*(.24+.76*min(1.,max(0.,s.togo/8)))
