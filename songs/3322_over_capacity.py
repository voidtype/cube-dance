"""Everybody wants to go up. A red overload lamp, a queue of champagne
pinheads and an absurdly heavy lift. Every lead note lights a floor request.
A passenger steps off, three squeeze in. In the break the car hangs by one
thread. The drop cuts the lamp and catapults an empty car to heaven, leaving
everyone bouncing below. Next time two cars pass, then the roof comes down."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Everybody Wants To Go To Heaven (Victor Ruiz Remix)", "artist": "Boris Brejcha", "bpm": 125.0, "seconds": 383}
SWATCHES = {"lamp":"#ff1005", "cable":"#98000b", "hot":"#ff4120", "pearl":"#fff0d4"}
KNOBS = {"Suspension": Knob(1.,.25,2.), "Load": Knob(1.,.45,1.4)}
PADS = {"Express": Pad("fire","pearl"), "Overload": Pad("hold","lamp")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.30).T
    front = z>0
    outer = (abs(x)+abs(z))>1.88
    post = np.flatnonzero(cube.posts)
    floor = np.flatnonzero(cube.rails & (y<0))
    roof = np.flatnonzero(cube.rails & (y>0))
    ends = np.flatnonzero(cube.corners)
    return dict(score=Score(), riff=Hero("lead",305,740), post=post, floor=floor,
                roof=roof, ends=ends, x=x, z=z, y=y, u=(y[post]+1)*.5,
                across=np.where(abs(x)<abs(z),x,z), depth=abs(x)>abs(z),
                front=front, outer=outer[post], bright=np.where(front,1.,.48).astype(np.float32),
                diag=cube.diagonals, clock=0., count=0, clap=9., kick=9., launch=99.,
                level=.16, cable=0., ratchet=0., slot=-1, low=0., request=0.,
                floor_no=2, note=9., calls=np.zeros(5,np.float32), start=0, drop=0, hand=1)


def light(rgb,i,col,w):
    j = np.flatnonzero(w>.015)
    rgb[i[j]] += col*w[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(riff=Hero("lead",305,740), clap=9., kick=9., launch=99., level=.16,
                 cable=0., ratchet=0., slot=-1, low=0., note=9., start=0, drop=0)
        v["calls"].fill(0)
    h = v["riff"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats, launch=0., level=.09, drop=s.drops)
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.15)
    if f.pad["Express"].pressed:
        v["launch"]=0.
    v["clock"]+=b
    v["launch"]+=b
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["clap"]=0. if e.snap else v["clap"]+b
    if e.snap:
        v["hand"] *= -1
    t, k, clap, fly = v["clock"],v["kick"],v["clap"],v["launch"]
    n = e.beats-v["start"]
    aisle, pair = n//8%2, n//16%2
    act = (s.scene+v["drop"])%4
    sky = min(1.,max(0.,(10-fly)*.5))
    go = max(s.drive,sky)
    high = s.storm>.62 and s.drops>0
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else k%1
    bass = min(1.,max(f.audio.bass,e.rumble))
    v["low"] += (bass-v["low"])*(1-np.exp(-b/.14))
    low = v["low"]
    slot = int(phase*4)
    if slot != v["slot"]:
        v["slot"] = slot
        if slot and bass>.22:
            v["ratchet"] += (.24+.55*bass)*go*(-1 if pair else 1)
    v["cable"] += (v["ratchet"]-v["cable"])*(1-np.exp(-b/.065))
    # A latched call panel: high notes ask for high floors. Repeated
    # requests swap door jambs, even if they are the very same pitch.
    v["note"] += b
    v["calls"] *= np.exp(-b/.72)
    if h.note or (h.on and abs(h.pitch-v["request"])>.17 and v["note"]>.25):
        j = min(4,int(h.pitch*5))
        v.update(note=0., floor_no=j, request=h.pitch, count=v["count"]+1)
        v["calls"][j]=1.
    voice = max(.67*h.level, np.exp(-v["note"]/.42))
    # Each step wins a little ground, lost when the doors open again.
    load = f.pad["Overload"].held
    level = .115+.082*((n//8)%4)
    if high:
        level = (.75,.35,.56,.20)[(n//(2 if act==2 else 4)+act)%4]
    if s.calm>4:
        level = .44+.14*np.sin(.34*t)
    if load:
        level = .105
    if fly<8:
        level = .11+.81*min(1.,(fly/1.6)**2) if fly<1.6 else .914-.07*max(0,fly-4)
    v["level"] += (level-v["level"])*(1-np.exp(-b/(.10 if sky else .38)))
    jump = np.exp(-k*3.3)*np.sin(10*k)*f.knob["Suspension"]
    car = v["level"]+.105*jump+.018*np.sin(t*3.14)*low
    i = v["post"]
    u, outside, front = v["u"],v["outer"],v["front"][i]
    side = np.sign(v["x"][i])
    shaft = v["bright"][i]*(front | (high & (side>0)))
    d = u-car
    twin = (v["drop"]==2 and high) or (pair and high and act==3)
    if twin:
        d = np.where((side<0)^~front,u-(1.-car),d)
    if v["drop"]>=3 and sky:
        d = np.where(outside,d,u-(1.-car))
    # The crosshead and its runner travel as one, separated by black.
    base = (abs(d)<.062+.027*go) | (abs(d+.118)<.017)
    light(rgb,i,c["lamp"],base*shaft*(.68+.29*go))
    light(rgb,i,c["pearl"],(abs(d-.052)<.024)*shaft*(.68+.32*sky))
    slots = u*6.5-v["cable"]
    teeth = abs(slots-np.rint(slots))<.17+.085*low
    cable = (d>.125) & ((outside & teeth) | (~outside & (side>0) & (s.calm>4)))
    light(rgb,i,c["cable"],cable*shaft*(.73+.41*low))
    # Bass counterweights travel the opposite way in the adjacent lane.
    weight = ~outside & (abs(u-(1-car*.72-.23*low))<.055+.118*low)
    light(rgb,i,c["hot"],weight*go*shaft*(.38+.59*low))
    if sky:
        plume = (d<-.08) & (d>-.66) & front & (outside | (side>0) | teeth)
        light(rgb,i,c["pearl"],plume*shaft*(.88+.42*d)*sky)
    # The people stay behind. A single row jumps with the kick, then the
    # odd and even passengers land at different times.
    i=v["floor"]
    a=v["across"][i]
    spread = .19*min(1.,(n%8+phase)*1.8)
    walk = (1-spread)*a + (.19 if aisle else -.19)*np.exp(-2.8*(n%8+phase))
    cells = walk*(4.1 if act!=3 else 5.5)
    leap = max(0.,1.-(2.65*k-1.)**2)
    people = abs(cells-np.rint(cells))<(.105+.064*go+.045*leap)*f.knob["Load"]
    queue = np.where(v["depth"][i], .45+.42*go, v["bright"][i])
    queue *= v["front"][i] | (v["depth"][i] & (aisle==1))
    light(rgb,i,c["pearl"],people*queue*(.42+.31*go+.22*sky+.17*leap))
    bumper = abs(abs(a)-.85*leap)<.15+.12*low
    light(rgb,i,c["lamp"],bumper*queue*go*max(0.,1.-k))
    # The clap parts the doors. Hat strikes pick out the guide holes.
    i=v["roof"]
    a=v["across"][i]
    door = abs(abs(a)-min(1.,clap*1.9))<.24
    light(rgb,i,c["hot"],door*v["front"][i]*go*max(0.,1-clap*1.32))
    hat = max(0.,1-abs(phase-.51)*5)*min(1.,e.air*3.3)
    holes = abs(a*4-np.rint(a*4))<.115
    light(rgb,i,c["pearl"],holes*v["depth"][i]*hat*.86)
    if sky:
        light(rgb,i,c["pearl"],(abs(a)<.82)*v["front"][i]*~v["depth"][i]*sky*.76*(fly>1.45))
    warning = (abs(a)<.17+.12*voice) & ~v["depth"][i] & v["front"][i]
    light(rgb,i,c["lamp"],warning*(1-sky)*(.74+.4*low))
    i=v["ends"]
    upper=v["y"][i]>0
    jam = (v["x"][i]*v["hand"]>0) ^ upper
    light(rgb,i,c["lamp"],jam*v["diag"][i]*v["front"][i]*(.32+.64*low)*go)
    light(rgb,i,c["hot"],(~upper & ~v["diag"][i])*v["front"][i]*(.32+.59*leap)*go)
    if sky:
        light(rgb,i,c["pearl"],upper*v["diag"][i]*v["front"][i]*sky*.85)
    rgb *= s.light*min(1.,.14+.105*s.togo)*(1-.21*voice)
    i=v["post"]
    buttons = u*5-.5
    row = np.clip(np.rint(buttons).astype(int),0,4)
    glow = np.maximum(v["calls"][row],(row==v["floor_no"])*voice)
    select = (side>0)==bool(v["count"]%2)
    light(rgb,i,c["pearl"],front*(abs(buttons-row)<.295)*glow*s.hero_light*np.where(select,1.24,.46))
    rgb *= min(1.,.13+f.energy*3.6)
