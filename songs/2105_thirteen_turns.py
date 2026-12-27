"""Four flyers wind themselves up a pole to the flautist on the roof.
His notes open the holes of a turquoise flute. They tip backwards on the drop,
four red heads trailing long yellow sashes, winding down in thirteen turns.
On subsequent flights they dive in pairs and trade heights. On the last one
they touch earth, still spinning, and their feet run along the ground."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "In the Sky", "artist": "Reboot", "bpm": 126.0, "seconds": 752}
SWATCHES = {"silk": "#ffc600", "flyer": "#ff0819", "sky": "#00a8d5",
            "breath": "#cefffa", "knot": "#fa5107"}
KNOBS = {"sash": Knob(1.,.35,1.55), "spin": Knob(1.,.45,1.8)}
PADS = {"let go": Pad("fire","flyer"), "flute": Pad("hold","sky")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    posts, roof, floor, hubs = [np.flatnonzero(m) for m in
        (cube.posts,cube.rails&(y>0),cube.rails&(y<0),cube.corners)]
    rail = np.where(abs(x)<abs(z),x,z)
    # Distance round the roof or ground, in sides. The front is centred at zero.
    lap = np.where(abs(x)<abs(z), np.where(z>0,.5*x,2-.5*x),
                   np.where(x>0,1-.5*z,-1+.5*z))
    return dict(score=Score(), hero=Hero("lead",340,1030), posts=posts,
                high=(y[posts]+.77)/1.54, hand=np.sign(x[posts]),
                outer=(abs(z[posts])>.9), far=z[posts]<0, lane=(abs(x[posts])>.9),
                roof=roof, cross=rail[roof], front=z[roof]>.74, lap=lap[roof],
                floor=floor, base=lap[floor], foot=rail[floor], hubs=hubs,
                top=y[hubs]>0, near=z[hubs]>0, right=x[hubs]>0,
                lace=cube.diagonals[hubs], start=0, beat=0., turns=0., fall=999.,
                low=0., stamp=9., clap=9., left=1, flight=0, final=False,
                hole=3, air=9., pitch=.5, reel=0., flight_length=64.)


def add(rgb,i,tone,a):
    j = np.flatnonzero(a>.007)
    rgb[i[j]] += tone*a[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(start=0, beat=0., turns=0., fall=999., flight=0, final=False,
                 stamp=9., clap=9., low=0., air=9., reel=0., hero=Hero("lead",340,1030))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop or f.pad["let go"].pressed:
        v.update(start=e.beats, fall=0., turns=0., flight=v["flight"]+1, final=False)
        if s.drop and f.track and f.track.phrase:
            starts = [p.time for j,p in enumerate(f.track.phrases)
                      if p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")]
            v["flight"] = sum(t <= (f.track.elapsed or 0)+s.span*.5 for t in starts)
            v["final"] = v["flight"]==len(starts)
        v["flight_length"] = 32. if v["final"] else (64.,48.,80.,64.)[v["flight"]%4]
    v["beat"] += dt
    v["fall"] += dt
    v["stamp"] = 0. if e.kick or s.drop else v["stamp"]+dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    if e.snap:
        v["left"] *= -1
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.12))
    v["air"] += dt
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["air"]>.26):
        hole = round(6*h.pitch)
        if hole==v["hole"]:
            hole = (hole+(1 if v["left"]>0 else -1))%7
        v.update(hole=hole, air=0., pitch=h.pitch)
    n = e.beats-v["start"]
    flight,t = v["flight"],v["beat"]
    act = (s.scene+flight)%4
    fan = np.clip((10-v["fall"])/2,0,1)
    go = max(s.drive,fan)
    flying = v["fall"]<(60 if v["final"] else 10) or (flight and s.storm>.57 and s.togo>12)
    low = v["low"]
    v["turns"] += dt*13/v["flight_length"]*f.knob["spin"] if flying else 0.
    v["reel"] += dt*(.12+.19*low+.15*go)*(-1 if (n//16)%2 else 1)
    phase = v["turns"]
    land = flying and v["final"] and phase>10
    turn = phase*2*np.pi*(-1 if flight%2 else 1)
    # Project the taut cords on the posts. The back pair trails a quarter
    # turn behind the front. Wind bows the nearest sash out on the bass.
    i,u,side,far = v["posts"],v["high"],v["hand"],v["far"]
    depth = np.where(far,.32 if flying else .0,1.)
    if flying:
        drop = min(1.,v["fall"]/.83)**1.8
        down = min(1.,phase/13)
        if phase>13 and not land:
            down = .5+.5*np.cos((phase-13)*np.pi/6.5)
        angle = turn+side*1.57+far*1.57
        if act==2:
            angle = turn+far*np.pi+side*.46
        elif act==3:
            angle = turn*side+far*1.57
        height = .94-drop*(.26+.42*down+(.16+.14*down)*np.sin(angle))
        if land:
            height = .047+height*max(0.,(13-phase)/3)
        if n//8%2:
            height += .06*np.cos(2*angle)
        height += .08*e.thump
    else:
        climb = 1-min(1.,s.togo/12) if s.togo<12 else (.0625*t+.17*(side>0)+.28*far)%1
        height = .07+.86*climb+.055*np.sin(t*1.4+side+far)
    y = u-height
    trail = y if flying else -y
    twist = np.cos(trail*19-3*v["reel"]+2.9*v["lane"]+far)
    length = (.28+.19*low+.10*fan)*f.knob["sash"]
    fabric = (trail>.106)&(trail<length)&(twist>-.17)
    add(rgb,i,c["silk"],fabric*depth*(.45+.4*go+.14*twist))
    add(rgb,i,c["knot"],(trail>.09)*(trail<length)*(twist<-.65)*v["outer"]*depth*.41)
    cord = (y>.12)&(~v["outer"])&v["lane"]
    add(rgb,i,c["sky"],cord*depth*(.37+.27*go))
    head = np.clip((.088+.023*low+.043*fan-abs(y))*48,0,1)
    add(rgb,i,c["flyer"],head*depth*1.28)
    add(rgb,i,c["silk"],(abs(y+.054)<.014)*depth)
    # The roof square turns a quarter at a time in the climb. Hat strokes
    # pick out the little ties ahead of the spool.
    j,b = v["roof"],v["lap"]
    spool = b-(phase if flying else v["reel"])
    mark = abs(spool-np.rint(spool))
    add(rgb,j,c["sky"],(mark<.082+.026*low)*(abs(b)<1.45)*(.48+.36*go))
    add(rgb,j,c["silk"],(abs(mark-.24)<.031)*(abs(b)<1.38)*min(1.,3*e.air)*(.36+.6*go))
    # The clap fans the streamers out along the top rail, end to end.
    age = v["clap"]
    cut = abs(v["cross"]*v["left"]+.81-2.3*age)
    add(rgb,j,c["flyer"],(cut<.20)*(abs(b)<1.4)*max(0.,1-1.1*age)*go)
    # Feet in the dust. The two front prints spring apart on a kick.
    j,b = v["floor"],v["base"]
    k = v["stamp"]
    path = abs(v["foot"])
    if land:
        feet = b+phase
        path = abs(feet-np.rint(feet))*1.6
    impact = abs(path-(.085+.72*min(1.,k*1.65)))
    add(rgb,j,c["flyer"],(impact<.14)*(abs(b)<1.35)*max(0.,1-k)*go)
    add(rgb,j,c["silk"],(impact<.064)*(abs(b)<1.35)*max(0.,1-k)*go)
    add(rgb,j,c["knot"],(abs(path-.48+.31*low)<.066+.047*low)*(abs(b)<1.35)*go*(.36+.58*low))
    if land:
        add(rgb,j,c["silk"],(path<.18)*.91)
        add(rgb,j,c["flyer"],(abs(path-.26)<.07)*.98)
    # Only the cords on the taut side of the wheel light up.
    i = v["hubs"]
    taut = (v["right"] ^ (n//2%2==0)) ^ v["top"]
    show = v["near"] & (v["top"] | (fan>.1) | land)
    add(rgb,i,c["flyer"],show*v["lace"]*taut*(.65*e.crack+.42*fan))
    add(rgb,i,c["silk"],show*v["lace"]*(~taut)*(.55*e.thump+.42*fan))
    rgb *= s.light*(.21+.79*np.clip(s.togo/8,0,1))*(.87+.25*fan-.18*h.shine)
    # Seven flute holes. Breath spreads in opposite directions from the note.
    j,x = v["roof"],v["cross"]
    a = v["air"]
    note = max(h.level,np.exp(-a/.56),float(f.pad["flute"].held))
    hole = abs(x-(v["hole"]-3)*.205)
    add(rgb,j,c["sky"],v["front"]*(np.cos(x*30.65)>.45)*.56*s.hero_light)
    add(rgb,j,c["breath"],v["front"]*(hole<.10)*(.33+.84*note)*s.hero_light)
    add(rgb,j,c["breath"],v["front"]*(abs(hole-.85*a)<.072)*max(0.,1-a)*s.hero_light)
    rgb *= min(1.,.14+3.4*f.energy)
