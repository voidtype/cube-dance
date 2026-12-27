"""Capture the flag. A kick sends a blue paintball skimming under a pink
one fired on the snare. Where they burst the paint runs down in slow rivulets.
The bass blows torn banks of smoke between the teams. In the long lull they
close over the pearl flag. It breaks out at the wrong end on the drop, with
a whole fort dripping enemy paint. The teams swap ends for the return match."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Smokescreen - Original Mix", "artist": "Dr Fish", "bpm": 129.0, "seconds": 379}
SWATCHES = {"blue": "#00c8ff", "pink": "#ff0065", "fog": "#4163c8", "flag": "#e1faff"}
KNOBS = {"wind": Knob(1.,.25,2.25), "splash": Knob(1.,.55,1.65)}
PADS = {"volley": Pad("fire","pink"), "steal": Pad("toggle","blue")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    front = z>.79
    # Distance in half edges from the bottom left, going right, then up.
    horizontal = abs(x)<abs(y)
    arc = np.where(horizontal,np.where(y<0,1+x,5-x),np.where(x>0,3+y,7-y))%8
    i = np.flatnonzero(front)
    j = np.flatnonzero(~front)
    run = np.empty(cube.n,np.float32)
    for k in cube.runs:
        run[k] = cube.rng.random()
    mist = np.flatnonzero(z>.02)
    X,Y,Z = x[mist],y[mist],z[mist]
    return dict(score=Score(),hero=Hero("lead",360,1110), time=0., wind=0., 
                flag=5., target=5., note=9., low=0., shot=[], splash=[], start=0,
                last=1, kick=9.,  front=i, arc=arc[i], lane=run[i],
                rest=j, along=z[j], upper=y[j]>0, right=x[j]>0, rear=z[j]<-.79,
                track=arc[j], seed=cube.rng.random(len(i)).astype(np.float32), mist=mist,
                wave=3.7*X+2.4*Y-3.25*Z, curl=5.1*Y-2.6*X+4.1*Z,
                fold=6.8*(X+Y+Z)+2.2*run[mist], depth=np.where(Z>.65,1.,.62).astype(np.float32))


def put(rgb,i,col,amount):
    a = np.flatnonzero(amount>.014)
    rgb[i[a]] += col*amount[a,None].astype(np.float32)


def distance(a,b):
    d = abs(a-b)
    return np.minimum(d,8-d)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",360,1110),time=0.,wind=0.,shot=[],splash=[],start=0,
                 flag=5.,target=5.,note=9.,kick=9.,low=0.,pitch=.5)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,flag=4.,target=6.,shot=[],splash=[],last=-1)
    n = e.beats-v["start"]
    switch = bool(n//16%2) ^ f.pad["steal"].active
    angle = (n//8)%2
    act = (s.scene+s.drops)%4
    taken = min(1.,max(0.,(11-s.since)/3))
    go = max(s.drive,taken)
    v["time"] += b
    t = v["time"]
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.13))
    low = v["low"]
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["note"] += b
    if h.note or (h.on and v["note"]>.23 and abs(h.pitch-v.get("pitch",.5))>.17):
        v["last"] *= -1
        v.update(note=0.,pitch=h.pitch,target=5+v["last"]*(.23+.83*h.pitch))
    if f.pad["steal"].pressed:
        v["target"] = 10-v["target"]
    if taken and s.since<1.25:
        v["target"] = 6.42
    v["flag"] += (v["target"]-v["flag"])*(1-np.exp(-b/.15))
    flutter = max(h.level,np.exp(-v["note"]/.36))
    # The smoke follows the bass in rolling folds. Leave negative space
    # between the crests, cutting each one into a dark body and a silver lip.
    v["wind"] += b*(.19+.78*low+.32*go)*f.knob["wind"]*(-1 if angle else 1)
    w = np.float32(v["wind"])
    curl = np.sin(v["curl"]+.71*w)
    field = np.sin(v["wave"]-w+1.15*curl)+.48*np.sin(v["fold"]+w*1.3)+.23*curl
    field += .13*np.sin(2.5*v["fold"]-w*2.1)
    bank = field-(.73+.27*go-.26*low)
    smoke = np.clip(bank*4,0,1)*(1-taken)
    light = v["depth"]
    fog = (.37+.24*low+.21*(1-go))*light
    rim = np.clip(1-abs(bank-.09)*9,0,1)*(1-taken)
    put(rgb,v["mist"],c["fog"],smoke*fog)
    put(rgb,v["mist"],c["flag"],rim*fog*.47)
    # Each shot has its own destination and distance. Paint stays where
    # the projectile actually hit, even after the teams change ends.
    i,u = v["front"],v["arc"]
    manual = f.pad["volley"].pressed
    for team,fire in enumerate((e.kick,e.snap)):
        if fire or manual or s.drop:
            origin = (4*team+2*switch)%8
            way = -1 if switch else 1
            if act in (2,3) and angle:
                way *= -1
            length = (2.05 if act in (0,2) else 3.05)+.69*low+.44*team+.31*angle
            if manual or s.drop:
                length = 4.
            v["shot"].append([team,origin,way,length,0.])
            v["shot"] = v["shot"][-4:]
    tones = (c["blue"],c["pink"])
    for shot in v["shot"]:
        team,origin,way,length,pos = shot
        new = min(length,pos+b*(4.3+1.6*go))
        shot[4] = new
        if new>=length:
            v["splash"].append([team,(origin+way*length)%8,0.])
            v["splash"] = v["splash"][-4:]
        tail = (origin+way*new-u)*way
        tail = np.where(tail<-1,tail+8,np.where(tail>7,tail-8,tail))
        trail = np.clip(1-tail/(.5+.44*go),0,1)*(tail>-.11)
        put(rgb,i,tones[team],trail*(.72+.35*go))
        put(rgb,i,c["flag"],(abs(tail)<.074)*.87)
    v["shot"] = [a for a in v["shot"] if a[4]<a[3]]
    for stain in v["splash"]:
        team,spot,age = stain
        stain[2] += b
        radius = (.26+.27*min(1.,age*6))*f.knob["splash"]
        drip = np.sign(spot-4)*age**2*(.09+.27*v["lane"])
        d = distance(u,(spot+drip)%8)
        blob = d<radius*(1-.34*age)
        spatter = (d<radius*1.7)&(v["seed"]>.79)&(age<.64)
        put(rgb,i,tones[team],(blob|spatter)*max(0.,1-age/1.85)*(.47+.53*go))
    v["splash"] = [a for a in v["splash"] if a[2]<1.85]
    # Both sets of firing slits look out of the smoke. The bass shifts
    # the shutters and hats punch pinholes in them from behind.
    j,z,back = v["rest"],v["along"],v["rear"]
    high,right = v["upper"],v["right"]
    a = np.where(back,v["track"],z)
    slot = (a*(1.3+.56*angle)+.24*low+.36*high+(.5*switch))%1
    width = .125+.20*low+.045*taken
    defend = (slot<width)&(((high==right) ^ switch) | ((taken>.4) & ~back))
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else v["kick"]%1
    air = min(1.,e.air*3)*max(0.,1-abs(phase-.52)*5)
    for team,tone in enumerate(tones):
        team_side = (right==bool(team)) ^ switch
        put(rgb,j,tone,team_side*defend*go*np.where(back,.52,.74))
    put(rgb,j,c["flag"],(slot>.88)*air*(~back)*.72)
    # From the captured corner the wrong colour spills along both
    # adjacent edges. It forks into separate streaks on each rod.
    if taken:
        wet = distance(u,6.)
        reach = 1.21+.77*np.sin(2.1*t+v["lane"]*3)+.85*low
        paint = (wet<reach)&(wet>.23)
        put(rgb,i,c["pink"],paint*taken)
        put(rgb,i,c["flag"],(abs(wet-reach)<.083)*taken*.93)
        put(rgb,j,c["blue"],(~back)*high*(z>.34)*taken*.81)
    dim = .19+.81*max(0.,min(1.,s.togo/8))
    rgb *= s.light*dim
    # A dark border, a bright pole and a pennant with a forked tail.
    d = (u-v["flag"])*v["last"]
    cloth = (d>-.09)&(d<.38+.29*flutter)
    notch = (d>.25)&(d<.34)&(v["lane"]>.33)
    rgb[i[cloth]] *= .09
    put(rgb,i,c["flag"],cloth*(~notch)*(.58+.45*flutter)*s.hero_light)
    put(rgb,i,tones[int(switch)],(abs(d+.15)<.065)*s.hero_light)
    rgb *= min(1.,.14+f.energy*3.3)
