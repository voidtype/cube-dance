"""Two copies of the same record. Amber timing dots coast under one magenta cue lamp.
Each syllable catches the rim and scratches the dots back under a bright fingernail.
At the drop a second disc punches through the first, replaying the scratch half a beat late.
The next drop cuts the pair into opposing half moons and the DJ swaps them every bar."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Push The Tempo - D.O.D Remix", "artist": "Sub Focus, Katy B, D.O.D", "bpm": 130.0, "seconds": 161}
SWATCHES = {"brass":"#ff9107", "lamp":"#ff097d", "nail":"#ffebbb", "dub":"#8320ff"}
KNOBS = {"rpm":Knob(1.,.25,1.85), "scratch":Knob(1.,.1,2.)}
PADS = {"rewind":Pad("fire","nail"), "double":Pad("hold","dub")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    radius = np.maximum(abs(x), abs(y))
    # A unit is a side, starting at twelve o'clock, clockwise.
    a, b = x/radius, y/radius
    phase = np.where(abs(a)>abs(b),np.where(a>0,1-b*.5,3+b*.5),
                     np.where(b>0,a*.5,2-a*.5))%4
    lanes = (radius>.9).astype(np.int32)*2+(abs(z)>.9)
    face = np.flatnonzero(((z>.72)|((z<-.72)&(lanes==1)))&(radius>.73))
    slots = np.flatnonzero(cube.rails & (abs(z)<=.72))
    return dict(score=Score(), hero=Hero("voice",340,1060), face=face, u=phase[face],
                row=lanes[face], near=z[face]>0, sector=(phase[face].astype(int)%2),
                seam=cube.diagonals[face], slots=slots, side=x[slots]>0, high=y[slots]>0,
                depth=z[slots], phase=np.zeros(4,np.float32), touches=[], target=0., pitch=.5,
                tap=9., kick=9., clap=9., age=99., count=0, start=0, record=0, low=0., fader=0.,
                drag=0., echo=0., punch=0.)


def distance(u, point):
    d = abs(u-point)
    return np.minimum(d,4-d)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",340,1060), touches=[], tap=9., kick=9., clap=9., age=99.,
                 count=0, start=0, record=0, low=0., drag=0., echo=0., punch=0.)
        v["phase"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats, record=s.drops, age=0., touches=[])
        if f.track and f.track.phrase:
            ph = f.track.phrases
            v["record"] = max(s.drops,sum(p.kind=="chorus" and (j==0 or ph[j-1].kind!="chorus")
                              for j,p in enumerate(ph) if p.time<=(f.track.elapsed or 0)+.12))
        v["phase"].fill(0)
    n = e.beats-v["start"]
    swap, cut = n//8%2, n//16%2
    second = v["record"]>=2
    v["age"] += b
    blast = np.clip((12-v["age"])/3,0,1)
    go = max(s.drive,blast)
    twin = max(float(f.pad["double"].held),blast,s.storm if v["record"] else .0)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.12))
    low = v["low"]
    k,clap = v["kick"],v["clap"]
    v["tap"] += b
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.16 and v["tap"]>.28):
        v["count"] += 1
        # A high voice grabs the crown, a low one the lower rim.
        v["target"] = ((1 if v["count"]%2 else -1)*(.24+1.45*(1-h.pitch)))%4
        v["touches"] = v["touches"][-4:]+[[0.,v["target"]]]
        v.update(pitch=h.pitch,tap=0.)
    if f.pad["rewind"].pressed:
        v["punch"] = 1.
    v["punch"] *= np.exp(-b/.85)
    pull = max(np.exp(-v["tap"]/.21), .42*h.level)
    echo, reply = 0., 0.
    for touch in v["touches"]:
        touch[0] += b
        if touch[0]>=.5:
            echo, reply = np.exp(-5*(touch[0]-.5)), (4-touch[1])%4
    v["touches"] = [t for t in v["touches"] if t[0]<1.6]
    # The centre row freezes at the pitch stop. The outer ones slip either
    # side of it, briefly travelling backwards as the finger comes down.
    lock = (2+swap+cut+s.scene)%4
    velocity = (np.arange(4)-lock)*.106
    if second:
        velocity[::2] *= -1
    v["drag"] += (pull-v["drag"])*(1-np.exp(-b/.18))
    v["echo"] += (echo-v["echo"])*(1-np.exp(-b/.19))
    tug = np.array([pull-v["drag"],echo-v["echo"]]*2)
    pace = (.29+.71*go+.38*low+.61*blast)*f.knob["rpm"]
    v["phase"] += b*(-1 if f.reverse else 1)*(velocity*pace-tug*2.6*f.knob["scratch"]-2.3*v["punch"])
    v["phase"] %= 4
    i,u,row,front = v["face"],v["u"],v["row"],v["near"]
    phase = v["phase"][row]
    if second and twin>.48:
        phase = np.where((u>2)^bool(n//4%2),phase,-phase)
    # Brass dots and a violet copy slipping in between them. The pitch
    # fader changes the spacing at each phrase.
    beats = (4+s.scene%3)+row
    d = (u-phase)*beats+.21*(row%2)
    dot = abs(d-np.rint(d))
    gold = np.clip((.078+.051*go+.087*(row==lock)-dot)*32+.5,0,1)
    copy = (dot>.42-.096*twin)*(row%2==swap)
    gain = np.where(front,1.,.30*go*(.37+.63*cut))
    crescent = distance(u,(n//4%4 + .5)%4) < (1.12+.55*go)
    gain *= np.where(crescent | (row==lock) | (twin>.5),1.,.10)
    tone = gold*gain*(.51+.16*go+.19*(row==lock))
    violet = copy*twin*gain
    # Bass swings the cue light, the kick throws two arcs out of the
    # start button. A clap chops one of them back across the crown.
    v["fader"] += (low-v["fader"])*(1-np.exp(-b/.35))
    lamp = (.73+v["fader"]*.65+2*swap)%4
    cue = distance(u,lamp)<.093+.105*low
    hit = abs(abs(u-2)-min(1.55,k*1.91))<.147+.05*low
    slap = distance(u,((1 if cut else -1)*(.87-1.7*min(1.,clap)))%4)<.27
    red = np.maximum(cue*(.53+.37*low), hit*max(0.,1-k)*go)
    red = np.maximum(red,slap*max(0.,1-1.3*clap))
    red = np.maximum(red,v["seam"]*(.4+.45*low)*(row%2==swap)*((v["sector"]==n//2%2)|(blast>.1)))*front
    if blast:
        # At the pitch stop one complete band becomes solid.
        tone = np.maximum(tone, (row==lock)*gain*blast*.95)
        violet = np.maximum(violet, v["seam"]*gain*blast)
    paint = np.empty((i.size,3),np.float32)
    for channel in range(3):
        grooves = tone*c["brass"][channel]+violet*c["dub"][channel]
        paint[:,channel] = grooves*(1-.78*red)+red*c["lamp"][channel]
    if second and twin>.5:
        half = np.flatnonzero(((u>2)^bool(n//4%2)) & front)
        paint[half] = tone[half,None]*c["dub"] + violet[half,None]*c["brass"] + red[half,None]*c["nail"]*.73
    build = max(0., 1-s.togo/12)
    paint *= s.light*(1-.9*build)
    # The nail displaces the grooves, leaving a black slot and a pink lip.
    for hand,amount,colour in ((v["target"],pull,c["nail"]),(reply,echo*twin,c["dub"])):
        if amount<.06:
            continue
        gap = distance(u,hand)
        pad = np.flatnonzero((gap<.25+.11*amount)&front)
        paint[pad] *= 1-min(1.,amount*1.5)
        paint[pad[gap[pad]<.09+.085*amount]] += colour*amount*s.hero_light
        paint[pad[gap[pad]>.23]] += c["lamp"]*amount*s.hero_light
    rgb[i] += paint

    j,z = v["slots"],v["depth"]
    slider = np.where(v["side"]^bool(swap),1.,-1.)*(1.15*v["fader"]-.55)
    if blast:
        slider *= 1-2*blast
    notch = abs(z-slider)<.094+.09*blast
    hat = min(1.,3*e.air)*max(0.,1-abs(f.audio.beat-.51)*5)
    rgb[j] += notch[:,None]*c["lamp"]*(.2+.76*go)
    rgb[j] += ((abs(np.sin(z*16))<.33)*v["high"]*hat)[:,None]*c["nail"]
    rgb[j] *= s.light*(1-.82*build)
    rgb *= min(1.,.16+3.1*f.energy)
