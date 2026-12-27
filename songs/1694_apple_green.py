"""Lost in a crowd of walking legs. An apple-green dot runs along the front
floor, ducking between navy trousers and heavy purple shoes. On each call
a yellow sleeve appears, first too high, then nearer. At the drop two arms
swoop down and scoop the child up above the crowd. The feet turn into a
moving skyline. The second lift is from the other side, straight into a
game of catch between the two sleeves."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Lost (Pola & Bryson Remix)", "artist": "Culture Shock & Pola & Bryson", "bpm": 174.0, "seconds": 259}
SWATCHES = {"denim":"#3922bb","shoe":"#9955ff","coat":"#ffcf00",
            "hand":"#fff09a","apple":"#3aff00","shine":"#bcff58"}
KNOBS = {"stride":Knob(1,.45,1.55), "bounce":Knob(1,.15,2.)}
PADS = {"pick up":Pad("fire","coat"), "call":Pad("fire","apple")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    posts = np.flatnonzero(cube.posts)
    rails = np.flatnonzero(cube.rails)
    corners = np.flatnonzero(cube.corners)
    front = np.flatnonzero(z>.81)
    # Distance along each half of the front from floor centre, over
    # the shoulder to roof centre. Include the lacing at both bends.
    u = np.where(cube.posts[front],2+y[front],
                 np.where(y[front]>0,4-abs(x[front]),abs(x[front])))
    u[cube.corners[front]] = 2+np.sign(y[front][cube.corners[front]])
    return dict(score=Score(), voice=Hero("voice",290,840), posts=posts, rails=rails,
                x=x[posts], y=y[posts], z=z[posts], high=y[rails]>0, near=z[rails]>.81,
                across=np.where(abs(x[rails])<abs(z[rails]),x[rails],z[rails]),
                rear=z[rails]<-.81, corners=corners, fore=z[corners]>0, up=y[corners]>0,
                crossed=cube.diagonals[corners], left=x[corners]<0,
                front=front,u=u,side=np.sign(x[front]),clock=0.,step=0.,march=0.,
                k=9.,sn=9.,note=9.,pitch=.5,call=1,hold=0.,lift=99.,rides=0,
                sidekick=-1,raised=False,start=0,child=0.,from_x=0.,target=0.,bass=0.)


def light(rgb,i,a,tone):
    j = np.flatnonzero(a>.012)
    if j.size:
        w,ix = a[j].astype(np.float32),i[j]
        for ch in range(3):
            rgb[ix,ch] += tone[ch]*w


def render(f,rgb):
    v,c = f.state,f.colour
    h = v["voice"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if f.discontinuity:
        v.update(k=9.,sn=9.,note=9.,lift=99.,rides=0,raised=False,start=0,child=0.,
                 from_x=0.,target=0.,bass=0.,step=0.,march=0.,hold=0.)
    v["clock"] += b
    t = v["clock"]
    if s.drop or f.pad["pick up"].pressed:
        rides = v["rides"]+1
        if s.drop and f.track and f.track.phrase:
            phrases = f.track.phrases
            rides = max(1,sum(p.kind=="chorus" and (not j or phrases[j-1].kind!="chorus")
                              for j,p in enumerate(phrases) if p.time<=(f.track.elapsed or 0)+.15*s.span))
        v.update(lift=0.,rides=rides,from_x=v["child"],raised=True,start=e.beats)
    else:
        v["lift"] += b
    age = v["lift"]
    if age>16 and (s.calm>8 or s.togo<22):
        v["raised"] = False
    up = v["raised"]
    ride = max(0.,min(1.,(12-age)/3))
    second = v["rides"]%2==0
    go = max(s.drive,ride)
    v["k"] = 0. if e.kick or s.drop else v["k"]+b
    v["sn"] = 0. if e.snap else v["sn"]+b
    if e.kick:
        v["sidekick"] *= -1
        v["step"] += 1
    v["march"] += (v["step"]-v["march"])*(1-np.exp(-b/.22))
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.18))
    v["note"] += b
    if h.note or f.pad["call"].pressed:
        v.update(note=0.,pitch=h.pitch,call=-v["call"])
        v["target"] = v["call"]*(.21+.5*h.pitch)
    v["hold"] = 1. if f.pad["call"].pressed else v["hold"]*np.exp(-b/.7)
    k,sn = v["k"],v["sn"]
    kick = max(0.,1-1.3*k)
    slap = max(0.,1-1.05*sn)
    sing = max(h.level,np.exp(-v["note"]/.64),v["hold"])
    bass = v["bass"]
    n = e.beats-v["start"]
    act = n//32%4
    echo = n//8%2
    dim = .27+.73*min(1.,s.togo/8)
    life = min(1.,.34+2.7*f.energy)
    hand = 1 if (v["rides"]%2 if up else second) else -1

    # One foot planted and one swinging. Every kick swaps them. Tall
    # trousers hide the coat, then shrink to rooftops below the child.
    i = v["posts"]
    x,y,z = v["x"],v["y"],v["z"]
    front = z>0
    weight = np.where(front,1.,.45*(x*v["sidekick"]>0))
    foot = np.sign(x*z)*v["sidekick"]
    stride = f.knob["stride"]*np.maximum(0,np.sin(np.pi*min(1.,k)))
    sole = -.73+.54*stride*(foot>0)+.09*bass
    thigh = .63+.17*np.sin(.57*t+2*x)
    if up:
        roof = np.sin((2+act)*x+1.9*z+.81*t)
        sole = -.84+.18*roof+.24*stride*(foot>0)
        thigh = -.27+.31*roof+.44*bass+.19*kick
        if act==2:
            thigh += .32*np.sign(x)*np.cos(t*.84)
    hem = np.maximum(sole+.16,thigh)
    coat = (y>sole)&(y<hem)
    seam = np.cos(13*x+21*z+y*2.4+t*.52)
    shade = (.25+.39*go+.23*bass)*weight
    light(rgb,i,coat*(seam>.22)*shade,c["denim"])
    light(rgb,i,(abs(y-sole)<.075+.067*kick)*weight*(.44+.53*go),c["shoe"])
    if up:
        # Lit windows in the skyline, scattered by the snare.
        rows = np.sin(24*y+3*x+v["march"]+slap*3)>.46
        light(rgb,i,coat*rows*(seam<0)*weight*(.37+.36*go),c["shoe"])
        light(rgb,i,(abs(y-hem)<.064+.066*slap)*weight*(.48+.43*go),c["coat"])

    # Heel prints on the bottom rails. With each kick a pair of long
    # shoes slides apart. The break doubles back every sixteen beats.
    i = v["rails"]
    u,top = v["across"],v["high"]
    stride = v["march"]*.46*(1 if n//16%2 else -1)
    phase = u*(1.42 if act!=3 else 2.08)-stride
    feet = phase-np.rint(phase)
    ground = (~top)&(v["near"] | (u*v["sidekick"]>0)&(~v["rear"]))
    light(rgb,i,ground*(abs(feet)<.115+.067*bass)*(.41+.41*go),c["denim"])
    light(rgb,i,ground*(abs(feet+.17)<.049+.021*go)*(.41+.51*kick),c["shoe"])
    stomp = abs(abs(u)-.13-min(.65,k*1.23))<.21
    light(rgb,i,ground*stomp*kick*(.39+.58*go),c["shoe"])
    # Snare opens the crowd. Two sleeves rush in from the sides.
    reach = abs(u) if echo else v["sidekick"]*u
    split = abs(reach-.79+sn*(1.04 if echo else 1.94))<.19
    light(rgb,i,top*split*slap*(~v["rear"])*(.29+.72*go),c["coat"])
    if up:
        # The horizon rushes towards us in perspective.
        d = u+.28*np.sin(.6*t)
        road = (1.36+.31*act)*d-.27*t-.22*v["march"]
        light(rgb,i,top*(~v["near"])*(abs(road-np.rint(road))<.094+.043*bass)*go,c["shoe"])
    i = v["corners"]
    focus = v["left"]==(v["sidekick"]<0)
    light(rgb,i,v["fore"]*(~v["up"])*(focus ^ v["crossed"])*(.43+.52*kick),c["shoe"])
    light(rgb,i,v["up"]*v["fore"]*(focus ^ bool(echo))*v["crossed"]*(.2+.58*slap)*go,c["coat"])
    rgb *= s.light*dim

    # Sleeves unfold down both sides then carry the dot over a corner.
    i,u,side = v["front"],v["u"],v["side"]
    lift = np.clip((age-.64)/1.85,0,1)
    lift = lift*lift*(3-2*lift)
    if up and age<3:
        wrist = 2.98-2.02*min(1.,age/.64)+2.28*lift
        length = .85+.37*(1-lift)
        v["child"] = v["from_x"]+(hand*.97-v["from_x"])*min(1.,age/.64)+hand*2.52*lift
    elif up:
        throw = .73*np.sin((age-3)*np.pi/(2 if second else 4))
        goal = throw if second or act==1 else .62*v["target"]+.32*np.sin(.85*t)
        goal = np.clip(goal*f.knob["bounce"],-.91,.91)
        # Arc through the top centre is continuous across the sign change.
        old = v["child"]
        roof_x = np.sign(old)*(4-abs(old))
        roof_x += (goal-roof_x)*(1-np.exp(-b/.24))
        v["child"] = (1 if roof_x>=0 else -1)*(4-abs(roof_x))
        wrist = 2.93+.36*slap+.26*np.cos(1.5*t)
        length = .41+.54*ride+.28*bass
    else:
        if abs(v["child"])>1:
            v["child"] = np.sign(v["child"])*max(.68,abs(v["child"])-b*1.33)
        else:
            seek = v["target"]+.12*np.sin(t*1.73)
            seek += (hand*.89-seek)*max(0.,1-s.togo/7)
            v["child"] += (seek-v["child"])*(1-np.exp(-b/.39))
        wrist = 2.91-.51*sing-.39*v["pitch"]
        length = .38+.48*sing
    arm = u-wrist
    if up and age>=1.61:
        arm = -arm
    present = np.where(side==v["call"],1.,.32 if up else 0.)
    if up and age<3:
        present = np.where(side==hand,1.,max(0.,1-age/2.))
    power = (1. if age<3 else .57+.36*go if up else .16+.79*sing)
    sleeve = (arm>0)&(arm<length)&(abs(arm-.23)>.063)
    light(rgb,i,sleeve*present*power*dim,c["coat"])
    light(rgb,i,(abs(arm)<.122)*present*power*dim,c["hand"])

    # The apple is the only green light. A call leaves a spreading
    # pair of gold parentheses centred on the child, even during the lift.
    d = abs(side*u-v["child"])
    d = np.minimum(d,8-d)
    radius = .13+.046*sing+.036*ride
    rgb[i[d<radius+.139]] *= .05
    light(rgb,i,(d<radius)*s.hero_light,c["apple"])
    light(rgb,i,(d<.032)*sing*s.hero_light,c["shine"])
    ring = abs(d-radius-.16-v["note"]*1.27)<.042+.018*go
    light(rgb,i,ring*max(0.,1-v["note"]*.83)*s.hero_light,c["coat"])
    rgb *= life
