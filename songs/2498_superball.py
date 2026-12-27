"""A marbled superball and its dent in the floorboards. Every pluck cuts a
fresh lime crescent into the spinning ball. The low end stretches its plum
shadow, and the clap knocks plaster from the ceiling. Left alone the hops
shrink to a tremor. A palm drives it into six faces in a bar, leaving six
round dents. On the return it takes the opposite route with a phantom twin."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Didschn", "artist": "Super Flu", "bpm": 126.37, "seconds": 595}
SWATCHES = {"plum": "#9311b9", "rind": "#b8ff16", "pith": "#f6ffca", "dent": "#67078b"}
KNOBS = {"spring": Knob(1.,.36,1.4), "spin": Knob(1.,-.8,2.4)}
PADS = {"smack": Pad("fire","rind"), "twin": Pad("toggle","plum")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Distance in edges round a six-sided path. Corners belong to
    # the bend, not to both of the adjoining straight runs.
    path = (1,5,7,6,2,3,1)
    track = np.full(cube.n,20.,np.float32)
    for j,(a,b) in enumerate(zip(path,path[1:])):
        i,u = cube.route(a,b)
        track[i] = j+np.where(cube.corners[i],np.rint(u),np.clip((u-.105)/.79,0,1))
    route = np.flatnonzero(track<10)
    rails = []
    for sign in (-1,1):
        i = np.flatnonzero((~cube.posts)&(sign*y>0))
        u = np.where(abs(x[i])<abs(z[i]),x[i],np.sign(x[i])*(1.78-z[i]))
        rails.append((i,u,z[i],cube.diagonals[i]))
    return dict(score=Score(),hero=Hero("lead",300,920),route=route,u=track[route],
                front=z[route]>0,rails=rails,grain=cube.rng.random(len(route)).astype(np.float32),
                t=0.,start=0,k=9.,a=9.,smack=99.,hop=0.,height=.82,sign=1,slap=1,spin=0.,
                pitch=.5,hit=9.,low=0.,crossing=False,rings=[],step=-1)


def add(rgb,i,colour,amount):
    j = np.flatnonzero(amount>.01)
    idx = i[j]
    w = amount[j].astype(np.float32,copy=False)
    for channel in range(3):
        rgb[idx,channel] += colour[channel]*w


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",300,920),start=0,k=9.,a=9.,smack=99.,hop=0.,
                 height=.82,hit=9.,low=0.,rings=[],step=-1)
    h = v["hero"]
    s = v["score"].follow(f,h)
    b,e = f.dt/s.span,s.ear
    if s.drop:
        v["start"] = e.beats
    if s.drop or f.pad["smack"].pressed:
        v.update(smack=0.,step=-1,height=1.,rings=[])
    else:
        v["smack"] += b
    age = v["smack"]
    fan = min(1.,max(0.,9-age))
    go = max(s.drive,fan)
    n = e.beats-v["start"]
    swap = n//8%2
    pair = n//16%2
    act = (s.scene+s.drops)%4
    v["t"] += b
    v["hit"] += b
    v["k"] += b
    v["a"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.115))
    low = v["low"]
    if e.snap:
        v["a"],v["slap"] = 0.,-v["slap"]
    if e.kick or s.drop:
        v["k"] = 0.
        v["height"] = min(1.1,.4+.39*low+.28*go)
    else:
        v["height"] *= np.exp(-b/(18 if go>.45 else 6))
    k,a = v["k"],v["a"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else k%1
    # Time of flight shortens with the square root of the height.
    high = min(1.12,.055+v["height"]*f.knob["spring"])
    v["hop"] += b/((2. if act in (0,3) else 1.)*np.sqrt(high))
    locked = go>.55 and getattr(f.audio,"beat_confidence",0)>.4
    if (not locked and v["hop"]>=1.) or (e.beat and locked and (act in (1,2) or n%2==0)):
        old = v["sign"]
        v["hop"] = 0.
        if swap or act==2:
            v["sign"] *= -1
        else:
            v["sign"] = 1 if pair else -1
        v["crossing"] = old!=v["sign"]
    p = min(1.,v["hop"])
    if v["crossing"]:
        p = max(0.,(p-.19)/.81)
    y = 4*p*(1-p)*high
    i,u = v["route"],v["u"]
    if age<8:
        leg = age*1.5
        # Strike the floor, right wall, roof, back, left wall and front.
        pos = .5+leg+.072*np.sin(leg*2*np.pi)
        if (s.drops%2==0) ^ (age>=4 and s.drops>=3):
            pos = 1-pos
        if int(leg)!=v["step"]:
            v["rings"].append([pos,0.,1.])
            v["step"] = int(leg)
    else:
        pos = 1+y if v["sign"]>0 else -y
        if act==3 and go>.45:
            pos += v["sign"]*.26*np.sin(np.pi*p)
        if v["crossing"] and v["hop"]<.19:
            pos = .5+v["sign"]*(v["hop"]/.19-.5)
    # On each lead attack a dent is left exactly where the ball was.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.21 and v["hit"]>.24):
        v.update(hit=0.,pitch=h.pitch)
        v["spin"] += .41
        v["rings"].append([pos,0.,.75])
    v["spin"] += b*f.knob["spin"]*(.48+.9*low)*v["sign"]
    voice = max(np.exp(-v["hit"]/.38),h.level)
    # The reflected footprint flattens into two long sprung floorboards.
    j,x,z,cross = v["rails"][0]
    bias = v["sign"]*(.69-.43*y)
    radius = abs(x-bias)
    width = .40+.77*low+.22*(1-y)
    weight = np.where(z>.55,1.,.48*(z>-.48))
    shadow = (radius<width)*(radius>.18*low)*(~cross)
    add(rgb,j,c["plum"],shadow*weight*(.50+.47*go))
    shock = np.clip((.33-abs(radius-2.72*k))*14,0,1)*max(0.,1.-.78*k)
    add(rgb,j,c["rind"],shock*weight*(.42+.61*go))
    # A clap dents the ceiling. Closed hats answer between the cracks.
    j,x,z,cross = v["rails"][1]
    r = abs(x-.54*v["slap"]*(1-pair))
    depth = np.where(z>.56,1.,.55*(z>-.42))
    clap = np.clip((.31-abs(r-2.35*a))*16,0,1)*max(0.,1-a)
    add(rgb,j,c["rind"],clap*depth*(.35+.50*go))
    hat = max(0.,1-abs(phase-.5)*4.7)*min(1.,e.air*3)
    add(rgb,j,c["pith"],(np.cos((12+swap*7)*x)>.43)*depth*hat*.68)
    add(rgb,j,c["dent"],cross*(z>0)*(.35+.65*go))
    if fan:
        # The back leg casts a moving, inverted image on the front lintel.
        r = pos%6
        echo = abs(x+.84*(r-3.5)) if 2.18<r<4.82 else abs(x)
        add(rgb,j,c["plum"],(echo<.63)*depth*fan*.8)
        if 2.18<r<4.82:
            add(rgb,j,c["rind"],(echo<.28)*(z>.66)*.91)
    # Expanding rings travel through the corners, then dissolve.
    v["rings"] = [r for r in v["rings"][-4:] if r[1]<1.68]
    ripples = np.zeros_like(u)
    for ring in v["rings"]:
        ring[1] += b
        d = abs(u-(ring[0]%6))
        d = np.minimum(d,6-d)
        w = .129+.065*low
        rim = np.clip((w-abs(d-.13-ring[1]*(1.08+.31*pair)))*24,0,1)
        ripples += rim*(ring[2]*(1-ring[1]/1.8)*(.45+.6*go))
    # A second beat of the ball is visible as a reflection in the other
    # wall. Its size follows the bass independently of the real ball.
    twin = f.pad["twin"].active or (s.drops>=2 and fan) or pair or act==2
    gap = abs(u-((1-pos)%6))
    gap = np.minimum(gap,6-gap)
    outline = np.clip((.18+.20*low-abs(gap-.30))*19,0,1)
    add(rgb,i,c["plum"],ripples+outline*(.85 if twin else .39)*(.26+.74*go)*v["front"])
    if fan:
        marks = abs(u-np.floor(u)-.5)
        add(rgb,i,c["rind"],(marks<.134)*fan*(.41+.26*low))
    rgb *= s.light*min(1.,.19+.81*s.togo/8)
    # Spin the seam inside the ball. Squash it against the wood on impact.
    d = u-(pos%6)
    d -= 6*np.rint(d/6)
    rad = .185+.088*voice+.128*(1-y)+.09*fan
    ball = np.clip((rad-abs(d))*32,0,1)
    vein = np.sin(10*d+6.28*v["spin"]+.7*np.sin(d*16)+.44*v["grain"])
    cut = (vein>-.24)
    moat = np.clip((rad+.099-abs(d))*34,0,1)
    near = np.flatnonzero(moat>0)
    rgb[i[near]] *= 1-moat[near,None]
    add(rgb,i,c["plum"],ball*(~cut)*s.hero_light*1.15)
    add(rgb,i,c["rind"],ball*cut*s.hero_light)
    add(rgb,i,c["pith"],(abs(d)<.088+.067*v["pitch"])*voice*s.hero_light)
    rgb *= min(1.,.21+3.6*f.energy)
