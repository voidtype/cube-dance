"""A frost-rimmed nest box. A tinny knock at the square entrance and another
wren squeezes in, displacing its neighbours. Sixty places in four nested
rings, all twitching independently until everything goes quiet. On the last
knock the box buckles and wings spill out of all eight corners. They settle
in diagonal pairs, then the middle rings work loose and slip backwards."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Packt Like Sardines In a Crushd Tin Box", "artist": "Radiohead",
        "bpm": 124.64, "seconds": 240}
SWATCHES = {"ice": "#4ab6ed", "frost": "#bbf7ff", "nut": "#d4551b",
            "breast": "#ffb967", "wing": "#f77b32"}
KNOBS = {"squeeze": Knob(1.,.62,1.34), "flutter": Knob(1.,.12,2.)}
PADS = {"let in": Pad("fire","breast"), "wings": Pad("hold","ice")}


def setup(cube):
    x,y,z = cube.xyz.T
    rail = cube.rails & (abs(x)<.999)
    frame = cube.posts | rail
    i = np.flatnonzero(frame & (z>.99))
    post = cube.posts[i]
    # Clockwise along the four lengths of truss, starting at the hole.
    q = np.where(post, np.where(x[i]>0,3-y[i],7+y[i]),
                 np.where(y[i]>0,1+x[i],5-x[i]))
    rim = np.where(post,abs(x[i]),abs(y[i]))>1.14
    row = 2*(z[i]<1.14).astype(int) + (~rim).astype(int)
    # Kinks in the queue can travel independently on the four chords.
    order = np.arange(60).reshape(4,15)
    fill = np.empty(60,int)
    fill[order.T.ravel()] = np.arange(60)
    corner = np.flatnonzero(cube.corners)
    port = np.flatnonzero(cube.corners & (x<0) & (y>0) & (z>0))
    depth = np.flatnonzero(cube.rails & ~rail)
    rear = np.flatnonzero(frame & (z<0))
    return dict(hero=Hero("lead",255,405), score=Score(), i=i, q=q.astype(np.float32),
                row=row, rim=rim, post=post, fill=fill, port=port, corner=corner,
                ring=np.flatnonzero(frame & (z>1.14) & (np.maximum(abs(x),abs(y))>1.14)),
                depth=depth, rear=rear, x=x,y=y,z=z, diag=cube.diagonals,
                hole=np.flatnonzero(cube.rails & ~rail & (x<0) & (y>0)),
                phase=cube.rng.uniform(0,6.28,60).astype(np.float32),
                rate=cube.rng.uniform(1.4,3.7,60).astype(np.float32),
                grain=cube.rng.random(cube.n).astype(np.float32),
                t=0., arriving=9., kick=9., clap=9., birds=1, turn=0,
                full=0., slide=0., stamp=0, step=0., gate=0., split=99., side=1.)


def put(rgb,i,tone,w):
    j = np.flatnonzero(w>.01)
    rgb[i[j]] += tone*w[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",255,405), arriving=9., kick=9., clap=9.,
                 birds=1, full=0., stamp=0, step=0., gate=0., split=99., slide=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    v["t"] += b
    for key in ("arriving","kick","clap","split"):
        v[key] += b
    if s.drop:
        v.update(split=0., birds=60, stamp=e.beats, kick=0., clap=0.)
    if e.kick:
        v["kick"] = 0.
    if e.snap:
        v["clap"] = 0.
        v["side"] *= -1
    n = e.beats-v["stamp"]
    t,age = v["t"],v["split"]
    big = max(0., min(1.,(13-age)/4))
    go = max(s.drive,big)
    tense = max(0.,min(1.,(17-s.togo)/13))
    alive = min(1.,.13+3.4*f.energy)
    wing = max(big,float(f.pad["wings"].held))
    manual = f.pad["let in"].pressed
    if h.note or manual:
        v["gate"] = 1.
        v["turn"] = (v["turn"]+1)%4
    # A knock slides the neighbours along one place. In a full box only
    # the front row moves, then the pressure passes to the next row.
    if manual or (h.note or e.beat and n%2==0) and v["arriving"]>1.26:
        v["arriving"] = 0.
        v["birds"] = min(60,v["birds"]+1)
        v["step"] += (-1 if n//16%2 else 1)*(.45 if v["birds"]<60 else 1.)
    v["gate"] *= np.exp(-b/.46)
    v["slide"] += (v["step"]-v["slide"])*(1-np.exp(-b/.21))
    # The outer rows tuck under one another on alternate phrases.
    folds = (38,47,32,43)[s.scene%4]
    need = min(folds,max(v["birds"], 12+20*go if s.opened>5 else 7))
    if age<14:
        need = 60
    if s.calm>5:
        need = min(need,22)
    v["full"] += (need-v["full"])*(1-np.exp(-b/2.1))
    if s.drop:
        v["full"] = 60.
    # Thin blue box in the cold, one rod wide. A back wall of splinters
    # contracts on a kick, in the gaps behind the warm front rings.
    i = v["ring"]
    put(rgb,i,c["ice"],(.125+.12*e.air+.065*(1-go))*(v["grain"][i]>.11))
    k,r = v["kick"],v["clap"]
    i = v["rear"]
    u = np.where(f.cube.posts[i],v["y"][i],v["x"][i])
    radius = abs(u) if n//8%2 else 1-abs(u)
    press = abs(radius-1.03+min(1.,k*1.65))
    put(rgb,i,c["ice"],(press<.2)*(k<.76)*(.18+.53*go))
    # Each bird has its own breathing rate. The bass leans the posts
    # outwards, opening a sliver of black behind each copper breast.
    i,q,row = v["i"],v["q"],v["row"]
    pulse = np.sin(v["phase"]+t*v["rate"])
    bow = (.12+.29*e.rumble+.42*wing)*np.sin(q*np.pi*.5)
    if s.scene%3==1:
        bow *= np.sign(v["x"][i])
    lag = v["slide"] - (v["step"]-v["slide"])*row*.26
    reverse = (row%2==1) & (s.drops>0 or n//16%2==1)
    pos = (q + bow*np.where(v["rim"],1.,-1.))*1.875 + .36*row
    pos += np.where(reverse,-lag,lag)
    # Compression travels up the two sides from the floor on the kick.
    dist = abs(q-5)
    surge = np.clip(1.5-abs(dist-5.1*k)*2,0,1)*go
    pos += surge*.37*np.sign(q-5)
    cell = np.rint(pos).astype(int)
    bird = cell%15 + row*15
    gap = pos-cell + pulse[bird]*.086*f.knob["flutter"]*(1-tense)
    raised = (row==v["turn"])
    peck = v["gate"]*raised
    occupied = v["fill"][bird]<v["full"]
    size = (.14+.056*e.rumble+.065*wing+.066*peck)*f.knob["squeeze"]
    roundness = np.clip((size-abs(gap))*18+.5,0,1)*occupied
    heat = .49+.17*go+.27*surge+.18*wing
    put(rgb,i,c["nut"],roundness*heat)
    put(rgb,i,c["breast"],roundness*(gap<.014)*(.26+.55*peck+.26*surge+.2*wing))
    put(rgb,i,c["wing"],(abs(gap-size-.077)<.038)*occupied*(.32+.56*e.crack))
    # Wings hinge at the corners. Their tips open down the depth beams
    # like fingers, one diagonal at a time after the first eruption.
    i = v["depth"]
    d = 1-abs(v["z"][i])
    pair = (v["x"][i]*v["y"][i]*v["side"]>0)
    clap = max(0.,1-r/1.15)
    reach = np.maximum(wing*(.64+.24*np.cos(4*t+v["y"][i])),pair*clap*.95)
    feather = np.sin(21*d-6*reach)>.01
    put(rgb,i,c["wing"],(d<reach)*feather*(.54+.44*go))
    put(rgb,i,c["frost"],(abs(d-reach)<.075)*(reach>.07)*(.35+.34*wing))
    # At the rupture the leading bones wrap over the front. Four
    # different lengths make a fan across each post instead of a band.
    if wing>.01:
        end = 1-abs(q%2-1)
        i = v["i"]
        fan = .24+.12*row+.19*np.cos(3.14*age+row*.42+v["x"][i]*.9)
        length = fan*wing-end
        rgb[i[length>-.06]] *= .14
        put(rgb,i,c["wing"],(length>0)*(.92-.34*end))
        put(rgb,i,c["frost"],(abs(length)<.067)*wing*.93)
    i = v["corner"]
    hinge = (v["x"][i]*v["y"][i]*v["side"]>0)
    front = v["z"][i]>0
    put(rgb,i,c["ice"],v["diag"][i]*front*(.29+.38*e.thump))
    put(rgb,i,c["wing"],(~v["diag"][i])*np.maximum(wing,hinge*clap*go*front*(r<.48))*.86)
    rgb *= s.light*(1-.75*tense)
    # A round visitor on the lintel and a square hole punched in the frost.
    i = v["hole"]
    d = abs(v["z"][i]+1-2.15*v["arriving"])
    put(rgb,i,c["breast"],np.clip((.32-d)*8,0,1)*s.hero_light)
    i = v["port"]
    square = (v["z"][i]>1.27)&~v["diag"][i]
    rgb[i] *= .21
    put(rgb,i,c["frost"],square*(.55+.5*h.level)*s.hero_light)
    put(rgb,i,c["breast"],v["diag"][i]*max(v["gate"],max(0.,1-abs(v["arriving"]-1)*4))*s.hero_light)
    rgb *= alive
