"""Born To Rise. Four bell ropes with striped wool grips ring the changes.
One stubborn little ringer won't let go. The lead lifts his feet off the
floor and the snare sends the clapper across the roof. The drop hauls all
four ropes up, flinging him over the lintel. Next time he somersaults
backwards, then races a second ringer who caught the opposite rope.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Born To Rise", "artist": "The Prototypes", "bpm": 174.0, "seconds": 326}
SWATCHES = {"wool":"#ff0822","rope":"#2345ff","chalk":"#fff4ec",
            "ringer":"#dcff10","shadow":"#3110ab"}
KNOBS = {"swing":Knob(1.,.38,1.27), "grip":Knob(1.,.6,1.38)}
PADS = {"heave":Pad("fire","ringer"), "unison":Pad("hold","wool")}
# Plain hunt on four bells. Adjacent ropes exchange places after each row.
ROWS = ((0,1,2,3),(1,0,3,2),(1,3,0,2),(3,1,2,0),
        (3,2,1,0),(2,3,0,1),(2,0,3,1),(0,2,1,3))


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # First and third ropes are towards the crowd.
    bell = np.where(x<0,np.where(z>0,0,3),np.where(z>0,2,1))
    outer = (np.abs(cube.xyz)>1.27).sum(axis=1)>=2
    post = np.flatnonzero(cube.posts & ((z>0) | outer | (abs(x)>.98)))
    rail = np.flatnonzero(cube.rails & ((z>.73) | outer))
    corner = np.flatnonzero(cube.corners & ((z>0) | cube.diagonals))
    rod = abs(x[post])+abs(z[post])
    front = np.flatnonzero(z>.78)
    u = np.where(abs(x)>abs(y),np.where(x<0,1+y,5-y),
                 np.where(y>0,3+x,7-x))
    return dict(hero=Hero("lead",360,1010),score=Score(),post=post,rail=rail,
                corner=corner,x=x,y=y,z=z,bell=bell,front=front,route=u[front],
                d=np.where(z>.72,1.,np.where(z<-.72,.38,.52)).astype(np.float32),
                cross=cube.diagonals, cord=rod>rod.max()-.055,
                foot=(abs(x[front])>.94) ^ (z[front]>.94),
                along=np.where(abs(x[rail])<abs(z[rail]),x[rail],z[rail]),
                pull=np.full(4,9.), stroke=np.zeros(4), clock=0.,age=99.,
                note=9.,pitch=.5,kick=9.,snap=9.,which=0, start=0, stage=0,
                way=1,low=0.,person=0.,height=np.full(4,-.46),hand=1)


def paint(rgb,i,tone,a):
    j = np.flatnonzero(a>.012)
    if j.size:
        rgb[i[j]] += a[j,None]*tone


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",360,1010),clock=0.,age=99.,note=9.,
                 kick=9.,snap=9.,which=0,start=0,stage=0,low=0.,person=0.)
        v["pull"].fill(9.)
        v["height"].fill(-.46)
        v["stroke"].fill(0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    for name in ("clock","age","kick","snap","note","pull"):
        v[name] += b
    v["stroke"] *= np.exp(-b/.63)
    if s.drop or f.pad["heave"].pressed:
        stage = s.drops or 1
        if f.track and f.track.phrase:
            stage = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                        for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.23*s.span) or stage
        v.update(stage=stage,age=0.,start=e.beats,hand=1 if stage%2 else -1)
        v["pull"].fill(0.)
        v["stroke"].fill(1.)
    t,age = v["clock"],v["age"]
    n = e.beats-v["start"]
    act = (n//32+v["stage"])%4
    stage = v["stage"]
    rush = max(0.,min(1.,(12-s.togo)/12))
    launch = max(0.,min(1.,(10-age)/2))
    go = max(s.drive,launch)
    hush = (not stage and t<112 and s.togo>24) or s.calm>7
    if hush and not launch:
        go *= .46
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.17))
    low = v["low"]
    # The kick pulls the next rope. In the answering bars its opposite
    # joins it, while on the snare a different pair returns the stroke.
    if e.kick or s.drop:
        v["kick"] = 0.
        v["which"] += 1
        j = v["which"]
        rope = ROWS[(j//4+stage)%8][j%4]
        v["pull"][rope] = 0.
        if go>.5:
            v["pull"][rope^2 if n//8%2 else rope^1] = 0.
    if e.snap:
        v.update(snap=0.,way=-v["way"])
        v["stroke"][[0,1] if v["way"]>0 else [2,3]] = 1.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.2 and v["note"]>.33):
        v.update(note=0.,pitch=h.pitch)
        v["stroke"][0 if v["hand"]>0 else 2] = 1.
    kick,snap = v["kick"],v["snap"]
    call = max(h.level,np.exp(-v["note"]/.52))
    v["person"] += (call*(.34+.56*v["pitch"])-v["person"])*(1-np.exp(-b/.21))
    j = np.arange(4)
    phase = v["pull"]
    # Down on the pull, then the rope whips back up. A free bell rocks
    # more slowly until it is caught again. All four gather at the bottom.
    if f.pad["unison"].held:
        phase = np.full(4,kick)
    tug = -np.exp(-phase/.21)+1.25*np.exp(-((phase-.67)/.38)**2)
    idle = np.sin(t*np.array([.57,.43,.64,.37])+j*1.63)
    target = -.31+.19*idle+(.22+.42*go)*tug+.21*v["stroke"]+.14*low
    target[0 if (v["hand"] if age<6 or not stage else -v["hand"])>0 else 2] += .4*v["person"]
    if act==2:
        target[[1,3]] *= -1
    target = target*(1-rush)-.57*rush
    target *= f.knob["swing"]
    if age<2.4:
        spring = min(1.,age/.86)
        top = -.57+1.37*(1-(1-spring)**2)
        target = top+np.clip((age-1.18)/1.22,0,1)*(target-top)
    v["height"] += (np.clip(target,-.72,.79)-v["height"])*(1-np.exp(-b/.105))
    pos = v["height"]
    # A thin blue cord on a single rod and a thick striped sally on all
    # four. The knot trails a little below the grip as it changes direction.
    i = v["post"]
    bell = v["bell"][i]
    y,z,d = v["y"],v["z"],v["d"]
    gap = y[i]-pos[bell]
    wide = f.knob["grip"]*(.195+.055*go+.049*launch)
    band = gap/wide
    back = np.where(z[i]>0,1.,.35+.28*go)
    if hush and not launch:
        back *= z[i]>0
    cord = v["cord"] & (abs(band)>1) & (gap>-.63)
    paint(rgb,i,c["rope"],cord*back*(.37+.46*go))
    body = (abs(band)<1)*back*(.68+.25*go+.17*launch)
    paint(rgb,i,c["wool"],body*(band<-.21))
    paint(rgb,i,c["chalk"],body*(abs(band)<=.21))
    paint(rgb,i,c["rope"],body*(band>.21))
    paint(rgb,i,c["wool"],(abs(band+1.31)<.13)*back*.65)
    # A kick travels the length of the free rope and hits the bell.
    strike = abs(gap-1.92*kick)
    paint(rgb,i,c["rope"],(strike<.2)*(gap>wide)*go*back*1.15)
    i = v["corner"]
    ring = np.maximum(v["stroke"],np.exp(-((phase-.72)/.41)**2))
    paint(rgb,i,c["wool"],(y[i]>0)*d[i]*(.065+ring[v["bell"][i]]*.86)*(.5+.5*go))
    paint(rgb,i,c["chalk"],(y[i]>0)*v["cross"][i]*d[i]*ring[v["bell"][i]]*.79)
    # A swinging clapper answers the snare. Bass stretches two shadows
    # from the feet, broken apart by the tramp of the kick.
    i,a = v["rail"],v["along"]
    top = y[i]>0
    swing = .8*np.cos(np.pi*min(1.,snap/1.24))*v["way"]
    dist = abs(a-swing)
    if act==3:
        dist = np.minimum(dist,abs(a+swing))
    paint(rgb,i,c["wool"],top*(dist<.27+.10*launch)*d[i]*(.32+.61*go))
    paint(rgb,i,c["chalk"],top*(dist<.13)*d[i]*np.exp(-snap/.81))
    heel = abs(a)-(.79-.45*low)
    paint(rgb,i,c["shadow"],(~top)*(abs(heel)<.11+.20*low)*d[i]*(.22+.54*go))
    stomp = abs(abs(a)-.88*min(1.,kick*1.55))
    paint(rgb,i,c["wool"],(~top)*(stomp<.24)*d[i]*max(0.,1-kick)*go*1.32)
    if launch:
        # The bells turn over. Broad sound waves fork along the roof,
        # doubled below when the second man gets caught up in the ropes.
        echo = np.cos(5.7*a+np.sign(z[i])*age*3.1)
        paint(rgb,i,c["rope"],(echo>.18)*(top | (stage>1))*d[i]*launch*.91)
        i = v["corner"]
        paint(rgb,i,c["rope"],(y[i]<0)*v["cross"][i]*d[i]*launch*.78)
    rgb *= s.light*(1-.79*rush)
    # Little yellow ringer. Two feet on separate rods kick out of phase.
    i = v["front"]
    for hand in ((1,-1) if stage>=3 and go>.52 else (v["hand"],)):
        landing = -hand if stage else hand
        p = max(.12,1+pos[0 if landing==1 else 2]-.31)
        if age<6:
            if age<1:
                p = .2+1.8*(1-(1-age)**2)
            elif age<3.8:
                p = 2+2*((age-1)/2.8)**1.45
            else:
                p = 4+(2-p)*(1-(1-(age-3.8)/2.2)**2)
        direction = hand if age<6 and stage else (-hand if stage else hand)
        route = v["route"] if direction>0 else 6-v["route"]
        off = route-p
        head = abs(off)<.08+.055*call
        legs = abs(off+.24+.105*np.sin(8*t+3.14*v["foot"]))<.052
        person = np.where(head,1.,np.where(legs,.72,0.))
        k = np.flatnonzero(person)
        rgb[i[k]] = c["ringer"]*(person[k]*(.71+.27*call)*s.hero_light)[:,None]
    rgb *= min(1.,.32+3*f.energy)
    np.minimum(rgb,.84,out=rgb)
