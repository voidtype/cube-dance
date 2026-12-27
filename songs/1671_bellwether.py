"""A Judas goat leads a flock of mauve-grey backs up the ramp. Its brass bell
jumps at every bark of the synth. At the summit it slips off up a side passage,
the flock goes on without it, and a scarlet gate clangs shut on the snare.
At the drop the flock turns on its guide and forces it backwards. At the second
drop two mobs come in from opposite sides and trap the bell between them."""
import numpy as np
from cube_dance.songkit import Score, Hero
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Lead Us - Audio Remix", "artist": "Black Sun Empire, Noisia, Audio", "bpm": 172.0, "seconds": 350}
SWATCHES = {"bone": "#fff4cf", "bell": "#ff8500", "wool": "#8273a0",
            "shadow": "#50356c", "gate": "#ed001b", "iron": "#900015"}
KNOBS = {"stride": Knob(1., .45, 1.65), "flock": Knob(1., .62, 1.33)}
PADS = {"peal": Pad("fire","bell"), "turn": Pad("toggle","gate")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # Loop round the front. The gate is at 2, one edge above the foot of the ramp.
    m = np.maximum(abs(x),abs(y))
    a,b = x/m,y/m
    path = .5*np.where(-b>=abs(a),1+a,np.where(a>=abs(b),3+b,np.where(b>=abs(a),5-a,7-b)))
    aisle = cube.rails & (abs(z)<abs(x))
    front = np.flatnonzero((z>0) & ~aisle)
    posts = np.flatnonzero(cube.posts | cube.corners)
    rails = np.flatnonzero(aisle)
    gate = np.where(z[posts]>0,1.,.31*(abs(x[posts])+abs(z[posts])>1.92)).astype(np.float32)
    return dict(hero=Hero("lead",285,550), score=Score(), front=front, path=path[front],
                posts=posts, height=y[posts], side=np.sign(x[posts]), gate=gate,
                bars=cube.diagonals[posts], rails=rails, along=(1-z[rails])*.5,
                up=y[rails]>0, right=x[rails]>0, outside=abs(y[rails])>.96,
                wool=np.sin(12*path[front]+7.5*z[front]+5*m[front]),
                step=0., head=.32, note=9., kick=9., slam=9., latch=9.,
                swing=1., strike=1., pitch=.5, low=0., start=0, chapter=0, time=0.)


def add(rgb,i,colour,level):
    j = np.flatnonzero(level>.008)
    value = level[j].astype(np.float32,copy=False)
    dest = i[j]
    for k in range(3):
        rgb[dest,k] += value*colour[k]


def wrap(d):
    return d-4*np.rint(.25*d)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",285,550),step=0.,head=.32,note=9.,kick=9.,slam=9.,
                 latch=9.,low=0.,start=0,chapter=0,time=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats, chapter=s.drops, head=2., step=0., latch=0.)
        if f.track and f.track.phrase:
            v["chapter"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                               for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))
    n = e.beats-v["start"]
    second = v["chapter"]>=2
    act = (s.scene+int(second))%4
    swap = n//8%2
    mob = s.storm>.58 and s.drops>0
    caught = mob != f.pad["turn"].active
    way = -1 if caught else 1
    crush = min(1.,max(0.,(10-s.since)/2))
    drive = max(s.drive,crush)
    v["time"] += b
    t = v["time"]
    v["note"] += b
    v["latch"] += b
    v["kick"] += b
    v["slam"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.17))
    low = v["low"]
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.18 and v["note"]>.32) or f.pad["peal"].pressed:
        v.update(note=0.,pitch=h.pitch,swing=-v["swing"])
        v["step"] += .05+.06*h.pitch
    if e.kick or s.drop:
        v["kick"] = 0.
        v["step"] += .14*drive
    if e.snap or s.drop:
        v.update(slam=0.,strike=-v["strike"])
    kick, slam = v["kick"],v["slam"]
    ring = np.exp(-v["note"]/.49)
    lurch = v["step"]*(1-np.exp(-b/.18))
    v["step"] -= lurch
    stride = b*(.061+.103*drive+.096*low+.095*mob)+lurch
    if act==3 and mob:
        stride *= .6+1.2*e.thump
    v["head"] += way*stride*f.knob["stride"]*(min(1.,s.since*3) if mob else 1.)
    head = v["head"]%4
    if abs(head-2.)<.09 and v["latch"]>2.:
        v["latch"] = 0.
    # While the gate closes, the goat steps into the top right passage.
    aside = max(0.,1-abs(head-2.)/.32) if not caught else 0.
    i,d = v["rails"],v["along"]
    ramp = v["up"] & v["right"]
    add(rgb,i,c["bone"],ramp*(abs(d-.38*aside)<.085)*aside)
    # The kick pounds the floor boards in pairs. Bass draws the next
    # two ranks up out of the dark in long, uneven strides.
    floor = ~v["up"]
    phase = d if not swap else 1-d
    gap = phase-min(1.,kick*1.32)
    hoof = np.clip(1.15-abs(gap)*4.3,0,1)*max(0.,1-kick)
    add(rgb,i,c["gate"],hoof*floor*drive)
    herd = phase*3.1+way*v["head"]*2+v["right"]*.43
    fleeces = abs(herd-np.rint(herd))<.104+.10*low
    file = (v["right"]==bool(n//16%2)) | (v["outside"] & ((crush>.5) | (low>.44)))
    add(rgb,i,c["wool"],fleeces*file*(.14+.44*drive)*(.49+.51*phase))
    # The two halves of each hoofprint also stamp the front threshold.
    # As the goat turns, the tracks start at the other end of the ramp.
    toe = v["path"] if not swap else 1-v["path"]
    step = abs(toe-(.15+.70*min(1.,kick*1.26)**.64))
    hoofprint = (abs(step-.107)<.072) & (v["path"]<1)
    add(rgb,v["front"],c["gate"],hoofprint*drive*max(0.,1-kick)*1.24)
    # Gates bite down on one post at a time, alternating top and bottom.
    i,y,x = v["posts"],v["height"],v["side"]
    side = x*v["strike"]>0
    reach = .12+.47*low+.29*e.thump
    line = .58*np.sin(.67*t) if act in (0,2) else .49*x*(1-2*swap)
    teeth = abs(y-line)
    front = v["gate"]
    bar = front*(.18+.82*drive)
    add(rgb,i,c["iron"],(teeth<reach)*bar*(.50+.47*low)*(x*(1-2*swap)>0))
    shut = max(0.,1-slam/1.16)
    pinch = max(crush, max(0.,1-v["latch"]/1.45))
    jaw = abs(y) if act in (1,3) else .5+.5*y*x*(1-2*swap)
    edge = jaw-(1-shut)**2
    add(rgb,i,c["gate"],(abs(edge)<.26)*bar*shut*side)
    add(rgb,i,c["gate"],v["bars"]*front*(.08+.63*pinch+.58*e.crack*side))
    if pinch:
        add(rgb,i,c["gate"],(abs(y)>.70+.19*np.sin(t*2))*front*pinch*.75)
    # Sheep pack nose to tail in the build. At the first drop they reverse
    # and the leader backs away. At the second they close in from both sides.
    i,u = v["front"],v["path"]
    packed = min(1.,max(0.,1-s.togo/16))
    behind = 2.+wrap(head-u-2.)
    twin = (second and mob and act in (1,2)) or (mob and act==3 and swap)
    if twin:
        behind = abs(wrap(head-u))
    spacing = (.32-.09*packed+.072*crush)*(1+.061*np.sin(t*1.6))
    count = (3.3+2.45*drive+1.1*mob) * (.65 if twin else 1.)
    sheep = (behind-.22)/spacing
    sheep += .086*np.sin(3*t+np.rint(sheep)*1.45)*(1-crush)
    gap = sheep-np.rint(sheep)
    size = (.193+.063*low+.034*crush)*f.knob["flock"]
    body = (sheep>-.44)&(sheep<count-.54)&(abs(gap)<size+.04*v["wool"])
    fade = .43+.24*drive+.12*crush
    rgb[i[body]] *= .18
    add(rgb,i,c["wool"],body*fade*(.78+.18*v["wool"]))
    add(rgb,i,c["shadow"],body*(gap>.04)*.53)
    nose = (gap<-.13) if not caught else (gap>.13)
    add(rgb,i,c["gate"],body*nose*(.19+.53*drive))
    rgb *= s.light*(.21+.79*min(1.,max(0.,s.togo/8)))
    # A bone white head, one brass bell and two arcs thrown out by every peal.
    diff = wrap(u-head)
    bell = diff+.159*way-.034*v["swing"]*ring
    shine = s.hero_light*(.48+.52*min(1.,max(0.,s.togo/6)))
    rgb[i[abs(diff)<.253]] *= .035
    add(rgb,i,c["bone"],(abs(diff)<.066+.033*h.level)*shine*(1-.81*aside))
    add(rgb,i,c["bell"],(abs(bell)<.048+.017*ring)*shine*(.75+.42*ring))
    if v["note"]<1.3:
        echo = abs(abs(diff)-(.16+v["note"]*(.52+.58*v["pitch"])))
        add(rgb,i,c["bell"],np.clip(1.2-echo*10,0,1)*shine*ring*1.4)
    rgb *= .17+.83*min(1.,3.3*f.energy)
